"""Tests for ml/train_ppo.py.   Run:  python -m pytest ml/test_ppo.py -q"""

import copy

import pytest
import torch

from ml.encode import NUM_PLANES
from ml.model import build_model
from ml.packed import unpack_states
from ml.train_ppo import clipped_objective, gae, ppo_update, scale_advantage, train_critic
from ml.train_reinforce import SelfPlay, reinforce_step


def small_network():
    torch.manual_seed(0)
    return build_model("suitgrid", NUM_PLANES, value_head=True, channels=16, blocks=1).eval()


@pytest.fixture(scope="module")
def played():
    """A few real self-play hands: (rows, chips)."""
    play = SelfPlay(workers=2)
    result = play.play(small_network(), range(10_000_000, 10_000_006), 2, 1.0, "cpu")
    play.close()
    return result


def test_gae_by_hand():
    # Game 0: seat 1 discards 3 times (rows 0, 2, 3), seat 2 once (row 1). Rows are mixed on purpose.
    rows = {"game": torch.tensor([0, 0, 0, 0]), "seat": torch.tensor([1, 2, 1, 1])}
    values = torch.tensor([0.0, 0.5, 1.0, 3.0])
    returns = torch.tensor([4.0, -1.0, 4.0, 4.0])
    # Seat 1's changes: 0->1 = 1, 1->3 = 2, 3->4 (real chips) = 1. With lambda 0.5:
    # last: 1.   middle: 2 + 0.5*1 = 2.5.   first: 1 + 0.5*2.5 = 2.25.   Seat 2: -1 - 0.5 = -1.5
    assert gae(rows, values, returns, 0.5).tolist() == [2.25, -1.5, 2.5, 1.0]


def test_gae_lambda_1_is_chips_minus_guess(played):
    rows, chips = played
    returns = chips[rows["game"], rows["seat"]] / 16
    values = torch.randn(len(returns))
    assert torch.allclose(gae(rows, values, returns, 1.0), returns - values, atol=1e-4)


def test_clip_stops_rewarding_big_changes_but_not_corrections():
    old = torch.zeros(4)
    #                    too likely already | too unlikely already | same two, but the wrong way round
    new = torch.log(torch.tensor([1.5, 0.5, 1.5, 0.5])).requires_grad_()
    advantage = torch.tensor([1.0, -1.0, -1.0, 1.0])
    clipped_objective(new, old, advantage, 0.2).sum().backward()
    assert new.grad[:2].tolist() == [0.0, 0.0]                # already far enough: no push
    assert (new.grad[2:] != 0).all()                          # went the wrong way: still corrected


def test_one_full_batch_step_equals_reinforce(played):
    """With one epoch and one mini-batch nothing has moved yet (ratio = 1), so PPO must take exactly
    the same step as REINFORCE. This ties the new code to the code that is already checked."""
    rows, _ = played
    advantage = torch.randn(len(rows["actions"]))
    a, b, clone = small_network(), small_network(), small_network()
    ppo_update(a, clone, torch.optim.SGD(a.parameters(), lr=0.1), rows, advantage, 2.0, epochs=1,
               minibatch=10**9, kl_weight=0.02)
    reinforce_step(b, clone, torch.optim.SGD(b.parameters(), lr=0.1), rows, advantage, advantage, 2.0,
                   0.02, False)
    start = small_network().state_dict()
    for name, weight in a.state_dict().items():
        assert torch.allclose(weight, b.state_dict()[name], atol=1e-6), name
    assert any(not torch.equal(w, start[k]) for k, w in a.state_dict().items())   # and it did move


def test_stops_early_when_it_moved_too_far(played):
    rows, _ = played
    advantage = torch.randn(len(rows["actions"]))
    model = small_network()
    stats = ppo_update(model, small_network(), torch.optim.Adam(model.parameters(), lr=1e-2), rows,
                       advantage, 1.0, epochs=5, minibatch=64, target_kl=1e-6)
    assert stats["epochs"] == 1 and stats["kl_old"] > 1e-6


def test_learns_to_prefer_rewarded_discards(played):
    """Pay +1 for throwing an honour tile and -1 otherwise: it must start throwing honours."""
    rows, _ = played
    both = rows["masks"][:, 27:].any(1) & rows["masks"][:, :27].any(1)    # rows with a real choice
    rows = {k: v[both] for k, v in rows.items()}
    model = small_network()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def probabilities():
        with torch.no_grad():
            return torch.softmax(model(unpack_states(rows["states"]), rows["masks"]), dim=1)

    before = probabilities()[:, 27:].sum(1).mean().item()
    for _ in range(15):
        rows["actions"] = torch.multinomial(probabilities(), 1)[:, 0]
        reward = torch.where(rows["actions"] >= 27, 1.0, -1.0)
        ppo_update(model, small_network(), optimizer, rows, reward - reward.mean(), 1.0,
                   minibatch=64, target_kl=1.0, kl_weight=0.0)
    after = probabilities()[:, 27:].sum(1).mean().item()
    assert after > before + 0.3, (before, after)


def test_critic_training_only_moves_the_value_head(played):
    rows, chips = played
    clone = small_network()
    for name, weight in clone.named_parameters():
        weight.requires_grad_(name.startswith("value_head."))
    before = copy.deepcopy(clone.state_dict())
    train_critic(clone, torch.optim.Adam(clone.value_head.parameters(), lr=1e-2), rows,
                 chips[rows["game"], rows["seat"]] / 16 + 1)
    moved = {k for k, v in clone.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("value_head.") for k in moved)


def test_resume_carries_on_exactly(tmp_path):
    """3 iterations in one go must give the same network as 2 iterations, a 'power cut', and a
    resumed run that does the 3rd. Also: the history file must list each iteration once."""
    import json
    from ml.train_ppo import main
    init = str(tmp_path / "tiny.pt")
    torch.save({"num_planes": NUM_PLANES, "model_type": "suitgrid", "size": {"channels": 16, "blocks": 1},
                "value_head": True, "state_dict": small_network().state_dict()}, init)
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "1", "--resume-every", "1",
              "--baseline", "critic", "--minibatch", "64"]
    main(common + ["--iterations", "3", "--out", str(tmp_path / "straight.pt")])
    main(common + ["--iterations", "2", "--out", str(tmp_path / "cut.pt")])
    main(common + ["--iterations", "3", "--out", str(tmp_path / "cut.pt"), "--resume"])
    straight = torch.load(tmp_path / "straight.pt", map_location="cpu")["state_dict"]
    resumed = torch.load(tmp_path / "cut.pt", map_location="cpu")["state_dict"]
    start = small_network().state_dict()
    # The GPU adds numbers up in a slightly different order from run to run, so allow a tiny
    # difference (1e-5). Training itself moved the weights about 100 times further than that.
    for name in straight:
        assert torch.allclose(straight[name], resumed[name], atol=1e-5), name
    assert max((straight[k] - start[k]).abs().max().item() for k in straight) > 1e-3
    lines = [json.loads(line)["iteration"] for line in open(tmp_path / "cut.jsonl")]
    assert lines == [1, 2, 3]


def test_choose_seats_keeps_two_network_seats():
    import random
    from ml.train_ppo import choose_seats
    seats = choose_seats(1000, ["balanced", "defensive"], 0.5, random.Random(0))
    assert 400 < len(seats) < 600                                          # about half the games
    assert all(names.count("net") == 2 for names in seats.values())
    assert choose_seats(10, [], 0.5, random.Random(0)) == {}               # no opponents: self-play only


def test_scale_advantage():
    raw = torch.tensor([0.0, 1.0, -1.0, 0.5, -0.5] * 20 + [30.0])
    assert torch.equal(scale_advantage(raw), raw)                          # both options off: nothing changes
    scaled = scale_advantage(raw, normalize=True)
    assert abs(scaled.mean()) < 1e-5 and abs(scaled.std() - 1) < 1e-5
    assert torch.equal(scaled.argsort(stable=True), raw.argsort(stable=True))      # same order as before
    capped = scale_advantage(raw, cap=3.0)
    assert torch.equal(capped[:-1], raw[:-1])                              # normal hands are untouched
    assert torch.isclose(capped[-1], raw.mean() + 3 * raw.std())           # the freak hand is pulled in
