"""Tests for ml/train_reinforce.py.   Run:  python -m pytest ml/test_reinforce.py -q"""

import copy

import torch

from ml.encode import NUM_PLANES
from ml.model import build_model
from ml.train_reinforce import SelfPlay, reinforce_step, same_deal_baseline


def small_network():
    torch.manual_seed(0)
    return build_model("suitgrid", NUM_PLANES, value_head=True, channels=16, blocks=1).eval()


def test_same_deal_baseline_leaves_out_its_own_play():
    # One deal played 3 times; seat 0 got 10, 20 and 60 chips.
    chips = torch.zeros(3, 4)
    chips[:, 0] = torch.tensor([10.0, 20.0, 60.0])
    assert same_deal_baseline(chips, 3)[:, 0].tolist() == [40.0, 35.0, 15.0]


def test_self_play_rows_are_legal_and_chips_add_up_to_zero():
    play = SelfPlay(workers=2)
    rows, chips = play.play(small_network(), range(10_000_000, 10_000_003), 2, 3.0, "cpu")
    play.close()
    n = len(rows["actions"])
    assert chips.shape == (6, 4) and (chips.sum(dim=1) == 0).all()        # zero-sum
    assert rows["masks"][torch.arange(n), rows["actions"]].all()          # only legal discards
    assert rows["game"].unique().tolist() == list(range(6))


def test_learns_to_prefer_rewarded_discards():
    """The algorithm itself: pay +1 for throwing an honour tile and -1 otherwise. After some
    REINFORCE steps the network must throw honours far more often."""
    play = SelfPlay(workers=2)
    model, clone = small_network(), small_network()
    rows, _ = play.play(model, range(10_000_000, 10_000_008), 2, 1.0, "cpu")
    play.close()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    both = rows["masks"][:, 27:].any(1) & rows["masks"][:, :27].any(1)    # rows with a real choice
    rows = {k: v[both] for k, v in rows.items()}
    from ml.packed import unpack_states

    def honour_probability():
        with torch.no_grad():
            probs = torch.softmax(model(unpack_states(rows["states"]), rows["masks"]), dim=1)
        return probs, probs[:, 27:].sum(1).mean().item()

    _, before = honour_probability()
    for _ in range(40):
        probs, _ = honour_probability()
        rows["actions"] = torch.multinomial(probs, 1)[:, 0]               # fresh choices every step
        reward = torch.where(rows["actions"] >= 27, 1.0, -1.0)
        reinforce_step(model, clone, optimizer, rows, reward, reward - reward.mean(), 1.0, 0.0, False)
    _, after = honour_probability()
    assert after > before + 0.3, (before, after)


def test_critic_training_only_moves_the_value_head():
    play = SelfPlay(workers=1)
    model, clone = small_network(), small_network()
    rows, chips = play.play(model, range(10_000_000, 10_000_002), 1, 1.0, "cpu")
    play.close()
    for name, weight in clone.named_parameters():
        weight.requires_grad_(name.startswith("value_head."))
    before = copy.deepcopy(clone.state_dict())
    optimizer = torch.optim.Adam(clone.value_head.parameters(), lr=1e-2)
    returns = chips[rows["game"], rows["seat"]] / 16
    reinforce_step(model, clone, optimizer, rows, returns + 1, returns, 1.0, 0.0, True)
    moved = {k for k, v in clone.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("value_head.") for k in moved)


def test_entropy_bonus_without_a_clone_keeps_choices_open():
    """From scratch there is no clone. With no rewards at all, the entropy bonus alone must
    make the probabilities more spread out."""
    play = SelfPlay(workers=1)
    model = small_network()
    rows, _ = play.play(model, range(10_000_000, 10_000_002), 1, 1.0, "cpu")
    play.close()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    nothing = torch.zeros(len(rows["actions"]))
    entropy = [reinforce_step(model, None, optimizer, rows, nothing, nothing, 0.2, 0.0, False,
                              entropy_weight=1.0)["entropy"] for _ in range(20)]
    assert entropy[-1] > entropy[0]


def test_opponent_bots_play_their_own_seats():
    """With opponent bots in seats 1 and 3, rows must only come from seats 0 and 2,
    and the chips must still add up to zero."""
    play = SelfPlay(workers=1)
    seats = {0: ("net", "defensive", "net", "balanced"), 1: ("net", "hightai", "net", "greedy")}
    rows, chips = play.play(small_network(), range(10_000_000, 10_000_002), 1, 3.0, "cpu", seats)
    play.close()
    assert set(rows["seat"].tolist()) <= {0, 2} and len(rows["seat"]) > 0
    assert (chips.sum(dim=1) == 0).all()
