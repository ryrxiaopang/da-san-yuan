"""Tests for ml/train_ppo.py.   Run:  python -m pytest ml/test_ppo.py -q"""

import copy

import pytest
import torch

from bots.random_bot import RandomBot
from engine.game import Game
from engine.scoring import MAX_TAI, payments
from engine.view import view_for
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, PONG_CHOICE
from ml.encode import NUM_PLANES, encode
from ml.model import RESULTS, build_model, load_model
from ml.packed import unpack_states
from ml.train_ppo import (PRICES, SHORT_NUMBERS, advantages, after_values, all_log_probs, chow_questions, clipped_objective, critic_guess,
                          critic_summaries, danger_guess, danger_table, explained, gae, judge_every_answer, main, ppo_update, results_guess, results_target, right_after,
                          scale_advantage, sees_danger, shows_after, take_critic, train_critic, train_value_head, was_hit)
from ml.train_reinforce import SelfPlay, critic_values, reinforce_step


def small_network(claim_head=False, chow_head=False, model_type="suitgrid"):
    torch.manual_seed(0)
    return build_model(model_type, NUM_PLANES, value_head=True, claim_head=claim_head, chow_head=chow_head,
                       channels=16, blocks=1).eval()


def save_small_network(path, claim_head=False, chow_head=False, model_type="suitgrid", **more):
    torch.save({"num_planes": NUM_PLANES, "model_type": model_type, "size": {"channels": 16, "blocks": 1},
                "value_head": True, "claim_head": claim_head, "chow_head": chow_head,
                "state_dict": small_network(claim_head, chow_head, model_type).state_dict(), **more}, path)
    return str(path)


@pytest.fixture(scope="module")
def played():
    """A few real self-play hands: (rows, chips)."""
    play = SelfPlay(workers=0)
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


def apart(one, other, start):
    """How far apart are two networks that were trained from the same `start`? 0 = equal. 0.5 = the gap between them is half
    as big as the way they moved. Measured for each part of the network (its body, each head); returns the largest."""
    gap, way = {}, {}
    for name in one:
        part = name.split(".")[0]
        gap[part] = gap.get(part, 0) + (one[name] - other[name]).pow(2).sum().item()
        way[part] = way.get(part, 0) + (one[name] - start[name]).pow(2).sum().item()
    return max(((gap[part] / way[part]) ** 0.5 for part in gap if gap[part]), default=0.0)       # (parts that are equal don't count)


@pytest.mark.parametrize("claim_head, chow_head, model_type, more", [
    (False, False, "suitgrid", []), (True, False, "suitgrid", []), (True, True, "suitgrid", []),
    (True, True, "suitgrid", ["--short-numbers"]), (True, True, "equalviews", ["--short-numbers"]),
    (True, False, "equalviews", ["--short-numbers", "--train-critic", "0.5"]),
    (True, False, "equalviews", ["--short-numbers", "--train-critic", "0.5", "--critic-after", "0.5", "--critic-lambda", "0.8", "--luck", "0.25",
                                 "--every-answer", "--skip-sure", "0.99", "--kl-weight", "0"]),
    (True, False, "equalviews", ["--train-critic", "0.5", "--critic-results", "--critic-lambda", "0.8", "--calm-critic", "0.5",
                                 "--calm-network", "0.5"]),
    (True, False, "equalviews", ["--train-critic", "0.5", "--danger", "--skip-sure", "0.99", "--kl-weight", "0"]),
    (True, False, "equalviews", ["--train-critic", "0.5", "--danger", "--critic-results", "--calm-critic", "0.5", "--critic-after", "0.5",
                                 "--luck", "0.5", "--every-answer"]),
    (True, False, "careful", ["--short-numbers", "--train-critic", "0.5", "--danger", "--critic-results", "--calm-critic", "0.5",
                              "--calm-network", "0.5"])])
def test_resume_carries_on_exactly(tmp_path, claim_head, chow_head, model_type, more):
    """3 iterations in one go must give the same network as 2 iterations, a 'power cut', and a
    resumed run that does the 3rd. Also: the history file must list each iteration once."""
    import json
    init = save_small_network(tmp_path / "tiny.pt", claim_head, chow_head, model_type)
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--resume-every", "1",
              "--baseline", "critic", "--minibatch", "64"] + more
    main(common + ["--iterations", "3", "--out", str(tmp_path / "straight.pt")])
    main(common + ["--iterations", "2", "--out", str(tmp_path / "cut.pt")])
    main(common + ["--iterations", "3", "--out", str(tmp_path / "cut.pt"), "--resume"])
    straight = torch.load(tmp_path / "straight.pt", map_location="cpu")["state_dict"]
    resumed = torch.load(tmp_path / "cut.pt", map_location="cpu")["state_dict"]
    start = small_network(claim_head, chow_head, model_type).state_dict()
    # On the CPU the two are exactly equal. The GPU adds numbers up in a slightly different order from run to run, so allow
    # a small gap: 1% of the way they moved. Tried out with mistakes made on purpose: rounding-sized noise gives up to 0.6%,
    # forgetting the critic's progress 4% or more, forgetting Adam's memory, the random numbers or the next deals 27% or more.
    assert apart(straight, resumed, start) < 0.01
    assert max((straight[k] - start[k]).abs().max().item() for k in straight) > 1e-3
    assert all(weight.dtype == torch.float32 for weight in resumed.values())       # also after learning with short numbers
    lines = [json.loads(line) for line in open(tmp_path / "cut.jsonl")]
    assert [line["iteration"] for line in lines] == [1, 2, 3]
    assert all(("takes" in line) == claim_head for line in lines)      # pong/kong numbers only if it decides them
    assert all(("chow" in line) == chow_head for line in lines)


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


# ------------------------------------------------------------ pongs and kongs
@pytest.fixture(scope="module")
def played_claims():
    """Self-play hands in which the network also answered the pong/kong questions."""
    play = SelfPlay(workers=0)
    result = play.play(small_network(claim_head=True), range(10_000_000, 10_000_005), 2, 1.0, "cpu", claims="network")
    play.close()
    return result


@pytest.mark.parametrize("wanted", [PASS_CHOICE, PONG_CHOICE])
def test_learns_the_rewarded_answer_to_pong_questions(played_claims, wanted):
    """Pay +1 for one answer and -1 for the others (discards get nothing): it must start giving that
    answer, while the rope holds its discards in place (they share the body with the claims)."""
    rows = dict(played_claims[0])
    ask = rows["masks"][:, PONG_CHOICE]
    model = small_network(claim_head=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = all_log_probs(model, rows, 1.0).exp()
    for _ in range(12):
        probs = all_log_probs(model, rows, 1.0).exp()
        rows["actions"] = torch.multinomial(probs, 1)[:, 0]
        reward = torch.where(rows["actions"] == wanted, 1.0, -1.0) * ask
        stats = ppo_update(model, small_network(claim_head=True), optimizer, rows, reward, 1.0,
                           minibatch=128, target_kl=1.0, kl_weight=0.2)
    after = all_log_probs(model, rows, 1.0).exp()
    assert after[ask, wanted].mean() > max(0.8, before[ask, wanted].mean() + 0.2)
    assert (after - before)[~ask].abs().sum(1).mean() < 0.3                 # 2 = completely different
    assert (stats["takes"] > 0.8) == (wanted == PONG_CHOICE)


@pytest.mark.parametrize("kl_weight", [0.0, 0.02])
def test_measuring_only_a_sample_changes_nothing_about_the_lesson(played_claims, kl_weight):
    rows, _ = played_claims
    advantage = torch.randn(len(rows["actions"]))
    networks, logs = [], []
    for sample in (10**9, 40):                                 # every row, or about 40 of them
        torch.manual_seed(3)                                   # the same order of the rows
        model = small_network(claim_head=True)
        logs.append(ppo_update(model, small_network(claim_head=True), torch.optim.Adam(model.parameters(), lr=1e-3),
                               rows, advantage, 2.0, minibatch=64, target_kl=1.0, kl_weight=kl_weight, sample=sample))
        networks.append(model.state_dict())
    assert all(torch.equal(weight, networks[1][name]) for name, weight in networks[0].items())
    assert logs[0]["steps"] == logs[1]["steps"] and logs[0]["kl"] != logs[1]["kl"]
    assert logs[1]["kl"] == pytest.approx(logs[0]["kl"], rel=0.5)


def test_the_rows_say_how_likely_each_answer_was(played, played_claims, played_chows):
    """The probabilities noted while playing are the ones we would work out afterwards. So the lesson is the same with both."""
    for (rows, _), network in ((played, small_network()), (played_claims, small_network(claim_head=True)),
                               (played_chows, small_network(True, True))):
        worked_out = all_log_probs(network, rows, 1.0).gather(1, rows["actions"][:, None])[:, 0]      # (played at temperature 1)
        assert torch.allclose(rows["log_prob"], worked_out, atol=1e-4) and (rows["log_prob"] < -0.1).any()
        assert torch.allclose(rows["sure"], all_log_probs(network, rows, 1.0).exp().max(1).values, atol=1e-4)
    rows, _ = played_claims
    networks, advantage = [], torch.randn(len(rows["actions"]))
    for old in (None, rows["log_prob"]):
        torch.manual_seed(3)                                   # the same order of the rows
        model = small_network(claim_head=True)
        ppo_update(model, model, torch.optim.SGD(model.parameters(), lr=0.1), rows, advantage, 1.0, minibatch=64,
                   target_kl=1.0, kl_weight=0.0, old=old)
        networks.append(model.state_dict())
    start = small_network(claim_head=True).state_dict()
    for name, weight in networks[0].items():
        assert torch.allclose(weight, networks[1][name], atol=1e-5), name
    assert max((weight - start[name]).abs().max() for name, weight in networks[0].items()) > 1e-3


def test_skipped_answers_teach_nothing(played_claims):
    """However good or bad the skipped answers look, the lesson stays the same. The others still teach as before."""
    rows, _ = played_claims
    useful = rows["sure"] <= rows["sure"].median()
    advantage = torch.randn(len(useful))
    networks = []
    for seen, chosen in ((advantage, useful), (torch.where(useful, advantage, 100.0), useful),       # skipped: +100 chips
                         (torch.where(useful, advantage, 0.0), None)):                               # all rows, the others teach 0
        torch.manual_seed(3)                                   # the same order of the rows
        model = small_network(claim_head=True)
        stats = ppo_update(model, model, torch.optim.SGD(model.parameters(), lr=0.1), rows, seen, 1.0, minibatch=64,
                           target_kl=1.0, kl_weight=0.0, useful=chosen)
        networks.append((model.state_dict(), stats["steps"]))
    for weights, steps in networks[1:]:
        assert steps == networks[0][1]
        for name, weight in networks[0][0].items():
            assert torch.allclose(weight, weights[name], atol=1e-6), name
    start = small_network(claim_head=True).state_dict()
    assert max((weight - start[name]).abs().max() for name, weight in networks[0][0].items()) > 1e-3


def test_skipping_needs_training_without_a_rope(tmp_path):
    init = save_small_network(tmp_path / "tiny.pt", True)
    options = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--iterations", "1",
               "--skip-sure", "0.9", "--out", str(tmp_path / "o.pt")]
    main(options + ["--kl-weight", "0"])
    with pytest.raises(SystemExit):
        main(options + ["--kl-weight", "0.02"])


@pytest.mark.parametrize("model_type", ["suitgrid", "equalviews"])
def test_short_numbers_teach_almost_the_same_lesson(played_claims, model_type):
    """The body may calculate with 16-bit numbers. That gives nearly the same scores, and one step moves every part of the
    network in nearly the same direction."""
    rows, _ = played_claims
    advantage = torch.randn(len(rows["actions"]))
    moves, scores = [], []
    for body_type in (None, SHORT_NUMBERS):
        model = small_network(claim_head=True, model_type=model_type)
        model.body_type = body_type
        scores.append(all_log_probs(model, rows, 1.0))
        ppo_update(model, small_network(claim_head=True, model_type=model_type), torch.optim.SGD(model.parameters(), lr=1.0),
                   rows, advantage, 2.0, epochs=1, minibatch=10**9, kl_weight=0.0)
        start = small_network(claim_head=True, model_type=model_type).state_dict()
        moves.append({name: weight - start[name] for name, weight in model.state_dict().items()})
    allowed = rows["masks"]
    assert scores[1].dtype == torch.float32 and 0 < (scores[0] - scores[1])[allowed].abs().max() < 0.01
    for name, move in moves[0].items():
        if move.norm() > 1e-6:                                 # the value head doesn't learn here
            assert torch.cosine_similarity(move.flatten(), moves[1][name].flatten(), dim=0) > 0.999, name


def test_a_step_with_too_big_numbers_is_left_out(played, monkeypatch):
    """float16 can't hold numbers above 65,504. The scaler leaves out a step that goes beyond that. The numbers for the log must
    stay normal: an infinite one looks like a broken run, and the queue (tools/run_queue.py) would stop it."""
    rows, _ = played
    scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, "GradScaler",
                        lambda device, init_scale, enabled: scaler(device, init_scale=2.0**60, enabled=enabled))
    model, start = small_network(), small_network().state_dict()
    model.body_type = SHORT_NUMBERS
    stats = ppo_update(model, small_network(), torch.optim.SGD(model.parameters(), lr=1.0), rows,
                       torch.randn(len(rows["actions"])), 2.0, epochs=1, minibatch=10**9)
    assert stats["steps"] == stats["left_out"] == 1 and stats["grad"] == 0
    assert all(torch.equal(weight, start[name]) for name, weight in model.state_dict().items())


def test_claim_numbers_in_the_log_only_count_the_questions(played_claims):
    rows, _ = played_claims
    model = small_network(claim_head=True)
    with torch.no_grad():
        for weight in model.claim_head.parameters():
            weight.zero_()
        model.claim_head[-1].bias[KONG_CHOICE - PASS_CHOICE] = 50.0          # kong whenever it can
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    stats = ppo_update(model, model, optimizer, rows, torch.zeros(len(rows["actions"])), 1.0, epochs=1)
    ask = rows["rule"] >= 0
    kong = rows["masks"][ask][:, KONG_CHOICE].float().mean().item()
    assert abs(stats["claims"] - ask.float().mean().item()) < 1e-6
    assert stats["takes"] >= kong > 0 and stats["claims_kl"] == 0
    assert 0 < stats["rule_takes"] < 1


def test_the_log_compares_with_the_rule_where_its_answer_is_known(played_claims):
    """Most hands come without the rule's answers (-1). They count for everything else in the log."""
    rows, _ = played_claims
    model = small_network(claim_head=True)

    def log(rows):
        return ppo_update(model, model, torch.optim.SGD(model.parameters(), lr=0.0), rows,
                          torch.zeros(len(rows["actions"])), 1.0, epochs=1)

    known = rows["game"] % 3 == 0
    everything, some = log(rows), log(dict(rows, rule=torch.where(known, rows["rule"], -1)))
    only_known = log({name: column[known] for name, column in rows.items()})
    assert some["claims"] == everything["claims"] and some["takes"] == everything["takes"]
    assert (some["rule_takes"], some["unlike_rule"]) == (only_known["rule_takes"], only_known["unlike_rule"])
    nothing = log(dict(rows, rule=torch.full_like(rows["rule"], -1)))
    assert nothing["rule_takes"] == nothing["unlike_rule"] == 0         # not "nan": the queue would stop such a run


@pytest.mark.parametrize("chow_head", [False, True])
def test_the_claim_head_can_learn_at_its_own_rate(tmp_path, chow_head):
    init = save_small_network(tmp_path / "tiny.pt", True, chow_head)
    main(["--init", init, "--deals", "4", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--iterations", "1",
          "--lr", "1e-9", "--claim-lr", "1e-3", "--out", str(tmp_path / "o.pt")])
    saved, start = torch.load(tmp_path / "o.pt", map_location="cpu")["state_dict"], small_network(True, chow_head).state_dict()
    moved = {name: (weight - start[name]).abs().max().item() for name, weight in saved.items()}
    heads = ("claim_head.", "chow_head.")
    for head in heads[:1 + chow_head]:
        assert max(m for name, m in moved.items() if name.startswith(head)) > 1e-4
    assert max(m for name, m in moved.items() if not name.startswith(heads)) < 1e-7


@pytest.mark.parametrize("chow_head", [False, True])
def test_only_claims_leaves_the_discards_exactly_as_they_were(tmp_path, chow_head):
    init = save_small_network(tmp_path / "tiny.pt", True, chow_head)
    main(["--init", init, "--deals", "4", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch",
          "64", "--iterations", "2", "--lr", "1e-3", "--only-claims", "--claim-lambda", "1", "--out", str(tmp_path / "o.pt")])
    saved = torch.load(tmp_path / "o.pt", map_location="cpu")
    start = small_network(True, chow_head).state_dict()
    moved = {name.split(".")[0] for name, weight in saved["state_dict"].items() if not torch.equal(weight, start[name])}
    assert moved == ({"claim_head", "chow_head"} if chow_head else {"claim_head"})
    assert saved["claim_head"] and saved["chow_head"] == chow_head
    with pytest.raises(SystemExit):                                         # nothing to train without a claim head
        main(["--init", save_small_network(tmp_path / "old.pt"), "--only-claims", "--out", str(tmp_path / "x.pt")])


# ------------------------------------------------------------ chows
@pytest.fixture(scope="module")
def played_chows():
    """Self-play hands in which the network answered every question, chows included."""
    play = SelfPlay(workers=0)
    result = play.play(small_network(True, True), range(10_000_000, 10_000_005), 2, 1.0, "cpu", claims="network",
                       chows="network", chow_rule="balanced")
    play.close()
    return result


@pytest.mark.parametrize("wanted", ["pass", "chow"])
def test_learns_the_rewarded_answer_to_chow_questions(played_chows, wanted):
    """Pay +1 for chowing and -1 for not chowing, or the other way round (everything else gets nothing)."""
    rows = dict(played_chows[0])
    ask = chow_questions(rows)
    model = small_network(True, True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    before = all_log_probs(model, rows, 1.0).exp()
    for _ in range(12):
        rows["actions"] = torch.multinomial(all_log_probs(model, rows, 1.0).exp(), 1)[:, 0]
        reward = torch.where((rows["actions"] >= FIRST_CHOW) == (wanted == "chow"), 1.0, -1.0) * ask
        stats = ppo_update(model, small_network(True, True), optimizer, rows, reward, 1.0, minibatch=128,
                           target_kl=1.0, kl_weight=0.2)
    after = all_log_probs(model, rows, 1.0).exp()
    chance = after[ask, FIRST_CHOW:].sum(1).mean()                          # how likely it chows now
    assert chance > 0.8 if wanted == "chow" else chance < 0.2
    assert (after - before)[rows["rule"] < 0].abs().sum(1).mean() < 0.3     # the rope holds the discards in place
    assert (stats["chow"]["takes"] > 0.8) == (wanted == "chow")


def test_chow_numbers_in_the_log_are_kept_apart_from_pongs(played_chows):
    rows, _ = played_chows
    model = small_network(True, True)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    stats = ppo_update(model, model, optimizer, rows, torch.zeros(len(rows["actions"])), 1.0, epochs=1)
    ask, chow = rows["rule"] >= 0, chow_questions(rows)
    assert (chow & ~ask).sum() == 0 and 0 < chow.sum() < ask.sum()
    assert abs(stats["chow"]["claims"] - chow.float().mean().item()) < 1e-6
    assert abs(stats["claims"] - (ask & ~chow).float().mean().item()) < 1e-6
    assert stats["chow"]["claims_kl"] == 0 and 0 <= stats["chow"]["rule_takes"] < 0.5     # the rule mostly passes


def test_each_kind_of_question_has_its_own_lambda(played_chows):
    rows, chips = played_chows
    returns = chips[rows["game"], rows["seat"]] / 16
    values = torch.linspace(-1, 1, len(returns))
    result = advantages(rows, values, returns, 0.5, 0.8, 1.0)
    chow, claim = chow_questions(rows), (rows["rule"] >= 0) & ~chow_questions(rows)
    for kind, lam in ((rows["rule"] < 0, 0.5), (claim, 0.8), (chow, 1.0)):
        assert kind.any() and torch.equal(result[kind], gae(rows, values, returns, lam)[kind])
    without_rule = dict(rows, rule=torch.full_like(rows["rule"], -1))       # most hands come without the rule's answers
    assert torch.equal(advantages(without_rule, values, returns, 0.5, 0.8, 1.0), result)


def test_a_network_with_a_fixed_chow_rule_keeps_that_rule(tmp_path, capsys):
    """It chows by the rule in training too, and it learns everything else."""
    init = save_small_network(tmp_path / "ruled.pt", True, chow_rule="balanced")
    main(["--init", init, "--deals", "4", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--iterations", "1",
          "--out", str(tmp_path / "x.pt")])
    log = capsys.readouterr().out
    assert "chows by the fixed rule (balanced)" in log and "pong/kong questions" in log and "chow questions" not in log
    trained = load_model(tmp_path / "x.pt")
    assert trained.chow_rule == "balanced" and trained.chow_head is None and trained.claim_head is not None


def test_training_the_value_head_from_summaries_is_the_same_lesson(played):
    rows, chips = played
    returns = chips[rows["game"], rows["seat"]] / 16
    slow, fast = small_network(), small_network()
    summaries = critic_summaries(fast, rows)
    assert torch.allclose(fast.value_head(summaries)[:, 0], critic_values(slow, rows), atol=1e-6)
    for network, lesson in ((slow, lambda o: train_critic(slow, o, rows, returns, minibatch=32)),
                            (fast, lambda o: train_value_head(fast.value_head, o, summaries, returns, minibatch=32))):
        torch.manual_seed(0)                                               # the same minibatches
        lesson(torch.optim.Adam(network.value_head.parameters(), lr=1e-3))
    for a, b in zip(slow.value_head.parameters(), fast.value_head.parameters()):
        assert torch.allclose(a, b, atol=1e-5)


def test_explained_by_hand():
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert explained(returns, returns) == 1                                # it knew every result
    # The average of the results is 2.5. Guessing 2, 2, 3, 3 is wrong by 1, 0, 0, 1: together 2. Their spread around
    # the average is 2.25 + 0.25 + 0.25 + 2.25 = 5, and var() divides that by 3 instead of 4
    assert explained(torch.tensor([2.0, 2.0, 3.0, 3.0]), returns) == pytest.approx(1 - (2 / 4) / (5 / 3))


@pytest.mark.parametrize("model_type", ["suitgrid", "equalviews"])
def test_the_whole_critic_can_learn(played, model_type):
    """Its guesses get better, its body learns too, and nothing else in the network changes. (This small untrained network
    never wins, so here "the chips" are something it can see: 1 if there is an honour in the hand.)"""
    rows = played[0]
    returns = rows["masks"][:, 27:].any(dim=1).float()
    critic = small_network(claim_head=True, model_type=model_type)
    before, first = copy.deepcopy(critic.state_dict()), explained(critic_values(critic, rows), returns)
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    for _ in range(10):
        train_critic(critic, optimizer, rows, returns, minibatch=64)
    assert explained(critic_values(critic, rows), returns) > first + 0.1
    moved = {name.split(".")[0] for name, weight in critic.state_dict().items() if not torch.equal(weight, before[name])}
    assert {"stem", "blocks", "value_head"} <= moved and not moved & {"tile_head", "global_head", "suit_tile", "hand", "claim_head"}


def test_the_critic_can_learn_from_a_share_of_the_rows(played):
    rows, chips = played
    returns = chips[rows["game"], rows["seat"]] / 16
    critic, seen = small_network(), []
    critic.value_head.register_forward_pre_hook(lambda head, inputs: seen.append(len(inputs[0])))
    train_critic(critic, torch.optim.Adam(critic.parameters()), rows, returns, minibatch=50, share=0.25)
    assert sum(seen) == round(0.25 * len(returns)) and max(seen) <= 50


def test_a_new_critic_gets_ready_before_the_training(tmp_path):
    """--only-critic: the network doesn't change, the critic learns. The next run goes on with that critic, body included."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--train-critic", "1"]
    main(common + ["--init", init, "--only-critic", "--iterations", "2", "--out", str(tmp_path / "ready.pt")])
    start = small_network(claim_head=True, model_type="equalviews").state_dict()
    ready = torch.load(tmp_path / "ready.pt")["state_dict"]
    assert all(torch.equal(weight, start[name]) for name, weight in ready.items())
    saved = torch.load(tmp_path / "ready_resume.pt", map_location="cpu", weights_only=False)
    assert not torch.equal(saved["critic"]["stem.weight"], start["stem.weight"])

    # In the next run the critic's learning rate is 0, so at the end it must still be the one that was made ready
    main(common + ["--init", str(tmp_path / "ready.pt"), "--critic-head", str(tmp_path / "ready_resume.pt"), "--critic-lr", "0",
                   "--iterations", "1", "--out", str(tmp_path / "next.pt")])
    after = torch.load(tmp_path / "next_resume.pt", map_location="cpu", weights_only=False)["critic"]
    assert all(torch.equal(weight, after[name]) for name, weight in saved["critic"].items())
    assert not torch.equal(torch.load(tmp_path / "next.pt")["state_dict"]["stem.weight"], start["stem.weight"])


# ------------------------------------------------------------ the table right after an answer
def test_right_after_is_the_table_of_the_engine():
    """Throwing a tile, passing and ponging: the changed grid is the one that the engine's own next picture gives."""
    seen = {"discard": 0, "pong": 0, "pass": 0}
    for seed in range(12):
        game, bot = Game(dealer=seed % 4, prevailing=seed % 3, seed=seed), RandomBot(seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            grid = encode(view)[0].float()
            action = bot.choose_action(view)
            game.apply(view.seat, action)
            answer = {"discard": action.tile, "pong": PONG_CHOICE, "pass": PASS_CHOICE}.get(action.kind)
            if answer is None or view.phase == "rob" or game.is_over():
                continue
            tile, giver = [torch.tensor([number or 0]) for number in (view.offer_tile, view.offer_from)]
            changed = right_after(grid[None].clone(), torch.tensor([answer]), tile, giver)[0]
            if action.kind == "pass":
                grid[40] = 0                                   # nothing else happens
            else:
                # If nobody can take the tile, the engine has drawn the next one already: the wall and the bonus tiles don't count.
                kept = grid[43:48].clone()
                grid = encode(view_for(game, view.seat))[0].float()
                grid[43:48] = kept
            assert torch.equal(changed, grid), action
            seen[action.kind] += 1
    assert min(seen.values()) > 20


def test_the_luck_after_an_answer_can_count_less():
    """One seat with three answers. With after-values, luck=1 changes nothing. luck=0 leaves only what the answers did."""
    rows = {"game": torch.zeros(3, dtype=torch.long), "seat": torch.zeros(3, dtype=torch.long)}
    values, after, returns = torch.tensor([1.0, 3.0, 2.0]), torch.tensor([1.5, float("nan"), 2.25]), torch.full((3,), 8.0)
    assert torch.allclose(gae(rows, values, returns, 0.5, after), gae(rows, values, returns, 0.5))
    # Without a guess right after the second answer, its whole change counts as its own work.
    assert gae(rows, values, returns, 0.0, after, luck=0.0).tolist() == [0.5, -1.0, 0.25]
    assert gae(rows, values, returns, 0.5, after, luck=0.0).tolist() == [0.5 + 0.5 * (-1 + 0.5 * 0.25), -1 + 0.5 * 0.25, 0.25]


def test_values_right_after_an_answer(played_claims):
    rows, _ = played_claims
    rows = dict(rows, actions=rows["actions"].clone())
    rows["actions"][rows["masks"][:, PASS_CHOICE].nonzero()[0]] = KONG_CHOICE
    critic = small_network(claim_head=True)
    after, known = after_values(critic, rows), shows_after(rows)
    assert torch.equal(after.isfinite(), known) and known.any() and not known.all()
    assert known[rows["actions"] < 34].all()
    one = known.nonzero()[3, 0].item()
    table = right_after(unpack_states(rows["states"][one:one + 1]), rows["actions"][one:one + 1], rows["tile"][one:one + 1],
                        rows["giver"][one:one + 1])
    value = critic.forward_with_value(table, rows["masks"][one:one + 1, :34])[1]
    assert value.item() == pytest.approx(after[one].item(), abs=1e-5)


def test_judging_every_answer(played_claims):
    """The table of advantages: right on average (it adds up to 0 for every row, apart from what came after the answer), and for
    every answer it has the critic's own guess for the table after that answer."""
    rows, _ = played_claims
    critic, model = small_network(claim_head=True), small_network(claim_head=True)
    log_probs = all_log_probs(model, rows, 1.0)
    values, after = critic_values(critic, rows), after_values(critic, rows)
    table = judge_every_answer(critic, rows, values, after, after - values, log_probs, at_least=0.0)
    judged = ~rows["masks"][:, KONG_CHOICE]                    # a kong can't be shown: there only the answer that was played counts
    assert table[judged].sum(dim=1).abs().max() < 1e-5
    one = (judged & (rows["actions"] < 34)).nonzero()[5, 0].item()
    allowed = rows["masks"][one].nonzero()[:, 0]
    guesses = torch.stack([after_values(critic, {**{name: column[one:one + 1] for name, column in rows.items()},
                                                 "actions": tile[None]})[0] for tile in allowed])
    probs = log_probs[one, allowed].exp()
    assert len(allowed) > 5 and torch.allclose(table[one, allowed], probs * (guesses - (probs * guesses).sum()), atol=1e-6)
    # What came after the answer (here: 2 more than the answer itself) goes to the answer that was played.
    more = judge_every_answer(critic, rows, values, after, after - values + 2, log_probs, at_least=0.0) - table
    assert torch.allclose(more.gather(1, rows["actions"][:, None])[:, 0], torch.tensor(2.0), atol=1e-5)
    assert torch.allclose(more.sum(dim=1), torch.tensor(2.0), atol=1e-5)


def test_the_target_of_a_results_critic(played_claims):
    """On average the target is the same as for a normal critic: values + gae. And with lambda 1 it is what really happened."""
    rows, chips = played_claims
    returns = chips[rows["game"], rows["seat"]] / 16
    returns[rows["seat"] == 1] = 24 / 16                       # (these small networks never win a hand)
    worth = torch.tensor(RESULTS) / 16
    guesses = torch.softmax(torch.randn(len(returns), len(RESULTS)), dim=1)
    for lam in (1.0, 0.8, 0.0):
        target = results_target(rows, guesses, returns, lam)
        assert torch.allclose(target.sum(dim=1), torch.ones(len(returns)), atol=1e-5)
        values = guesses @ worth
        assert torch.allclose(target @ worth, values + gae(rows, values, returns, lam), atol=1e-4)
    assert (results_target(rows, guesses, returns, 1.0)[rows["seat"] == 1][:, RESULTS.index(24)] == 1).all()


def test_a_critic_that_guesses_every_result(played_claims):
    """It learns that a seat with a dragon in its hand wins 8 chips here, and everybody else pays 4. Its value is the average of its guesses."""
    rows, _ = played_claims
    dragon = rows["masks"][:, 31:34].any(dim=1)
    returns = torch.where(dragon, 8 / 16, -4 / 16)
    torch.manual_seed(0)
    critic = build_model("suitgrid", NUM_PLANES, value_head="results", claim_head=True, channels=16, blocks=1).eval()
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(40):
        train_critic(critic, optimizer, rows, results_target(rows, results_guess(critic, rows), returns, 1.0), minibatch=128)
    guesses, values = results_guess(critic, rows), critic_values(critic, rows)
    assert torch.allclose(guesses @ critic.value_head.worth, values, atol=1e-5)
    assert guesses[dragon, RESULTS.index(8)].mean() > 0.8 and guesses[~dragon, RESULTS.index(-4)].mean() > 0.8


def test_a_new_kind_of_value_head_takes_over_the_body(tmp_path):
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    old, new = load_model(init, value_head=True), load_model(init, value_head="results")
    body = {name for name in old.state_dict() if not name.startswith("value_head.")}
    with torch.no_grad():
        for weight in old.parameters():
            weight.add_(1)
    take_critic(new, {"value_head": old.value_head.state_dict(), "critic": old.state_dict()})
    assert all(torch.equal(new.state_dict()[name], old.state_dict()[name]) for name in body)
    with pytest.raises(ValueError):
        take_critic(new, {"value_head": old.value_head.state_dict()})


def test_the_saved_bot_is_the_average_over_the_rounds(tmp_path):
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True)
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64",
              "--calm-network", "0.97"]
    for rounds in ("1", "2"):
        main(common + ["--iterations", rounds, "--out", str(tmp_path / f"rounds{rounds}.pt")])
    after_1, after_2, average = [load_model(tmp_path / f"{name}.pt").state_dict() for name in ("rounds1_last", "rounds2_last", "rounds2")]
    middle = {name: (after_1[name] + after_2[name]) / 2 for name in average}
    assert apart(middle, average, after_1) < 0.01 and max((after_1[name] - after_2[name]).abs().max() for name in after_1) > 1e-5

    # The next run goes on with that average: one round later it still has 97% of it
    main(common + ["--iterations", "1", "--out", str(tmp_path / "next.pt"), "--init", str(tmp_path / "rounds2_last.pt"),
                   "--calm-start", str(tmp_path / "rounds2.pt")])
    last, following = [load_model(tmp_path / f"{name}.pt").state_dict() for name in ("next_last", "next")]
    assert apart({name: 0.97 * average[name] + 0.03 * last[name] for name in average}, following, after_1) < 0.01


def test_a_table_with_one_answer_per_row_is_the_usual_lesson(played_claims):
    rows, _ = played_claims
    advantage, clone, results = torch.randn(len(rows["actions"])), small_network(claim_head=True), []
    table = torch.zeros(rows["masks"].shape).scatter_(1, rows["actions"][:, None], advantage[:, None])
    for scores in (advantage, table):
        model = small_network(claim_head=True)
        torch.manual_seed(1)
        log = ppo_update(model, clone, torch.optim.SGD(model.parameters(), lr=0.1), rows, scores, 1.0, epochs=2, minibatch=128, target_kl=10)
        results.append((model.state_dict(), log["clipped"]))
    assert apart(results[0][0], results[1][0], clone.state_dict()) < 0.001 and results[0][1] == results[1][1]


def test_learning_from_the_judge_alone(played_claims):
    """A critic that has seen that thrown honours pay. The network never gets to see the pay itself, only what the critic says about
    every answer, and must start to throw honours."""
    rows, _ = played_claims
    both = rows["masks"][:, 27:34].any(1) & rows["masks"][:, :27].any(1)              # rows with a real choice
    rows = {name: column[both] for name, column in rows.items()}
    critic, model, clone = [small_network(claim_head=True) for _ in range(3)]
    judge_school = torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(60):
        rows["actions"] = torch.multinomial(rows["masks"].float(), 1)[:, 0]
        train_critic(critic, judge_school, rows, (rows["actions"] >= 27).float(), minibatch=128, after=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    share_of_honours = []
    for _ in range(15):
        log_probs = all_log_probs(model, rows, 1.0)
        share_of_honours.append(log_probs.exp()[:, 27:34].sum(1).mean().item())
        values, after = critic_values(critic, rows), after_values(critic, rows)
        table = judge_every_answer(critic, rows, values, after, after - values, log_probs)
        ppo_update(model, clone, optimizer, rows, table, 1.0, minibatch=64, target_kl=1.0, kl_weight=0.0)
    assert share_of_honours[-1] > share_of_honours[0] + 0.3, share_of_honours


def test_the_critic_learns_the_table_after_an_answer(played_claims):
    """Pay 1 for every thrown honour. Before the throw nobody can see that coming, right after it the critic can."""
    rows, _ = played_claims
    honour = ((rows["actions"] >= 27) & (rows["actions"] < 34)).float()
    critic = small_network(claim_head=True)
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(60):
        train_critic(critic, optimizer, rows, honour, minibatch=128, after=0.5)
    after, known = after_values(critic, rows), shows_after(rows)
    before_it, right_after_it = explained(critic_values(critic, rows), honour), explained(after[known], honour[known])
    assert right_after_it > 0.5 and right_after_it > before_it + 0.2, (before_it, right_after_it)


# ------------------------------------------------------------ --danger: which tiles would somebody have won on?
def test_a_dangerous_tile_ends_the_hand_at_its_price():
    """A network that throws tiles at random, at a table with three GreedyBots that win on some of them."""
    play, hands = SelfPlay(workers=0), 40
    rows, chips = play.play(small_network(claim_head=True), range(10_000_000, 10_000_000 + hands), 1, 1.0, "cpu", claims="network",
                            seats={number: ["net", "greedy", "greedy", "greedy"] for number in range(hands)}, dangers=True)
    play.close()
    hits = was_hit(rows).nonzero()[:, 0].tolist()
    last = {game: row for row, game in enumerate(rows["game"].tolist())}                       # the last answer in every hand
    assert len(hits) >= 5 and all(last[rows["game"][row].item()] == row for row in hits)
    assert all(chips[rows["game"][row], 0] / 16 == PRICES[rows["dangers"][row, rows["actions"][row]]] for row in hits)
    assert PRICES == [0] + [payments(tai, winner=1, discarder=0)[0] / 16 for tai in range(1, MAX_TAI + 1)]
    # A tile is only dangerous if the network holds it, and never in a question about a pong or kong.
    assert (rows["masks"][:, :34] | (rows["dangers"] == 0)).all()


def known_dangers(dangers):
    """What danger_guess() returns for a critic that always knows exactly who wins on which tile."""
    return torch.stack([torch.tensor(PRICES)[dangers.long()], (dangers > 0).float()], dim=1)


def test_danger_teaches_the_same_on_average():
    """One seat, two questions. Go through everything that it could have answered, and add it all up, each times how likely it was.
    If the critic guesses the danger right, the lesson with --danger and the usual one must be the same, for both questions. Only the
    randomness is smaller."""
    probs, dangers = torch.zeros(2, 37), torch.zeros(2, 34, dtype=torch.uint8)
    probs[0, [3, 5, 8]], probs[1, [2, 3]] = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.9, 0.1])
    dangers[0, 5], dangers[1, 3] = 2, 4                       # first question: 8 chips for tile 5. Second question: 32 for tile 3
    values = torch.tensor([0.25, -0.5])
    average, spread = {"usual": torch.zeros(2, 37), "danger": torch.zeros(2, 37)}, {"usual": 0.0, "danger": 0.0}
    for first in (3, 5, 8):
        for second in (2, 3):
            n = 1 if first == 5 else 2                         # after tile 5 the hand is over
            end = PRICES[2] if first == 5 else PRICES[4] if second == 3 else 1.5 + first
            rows = {"game": torch.zeros(n, dtype=torch.long), "seat": torch.zeros(n, dtype=torch.long),
                    "actions": torch.tensor([first, second])[:n], "dangers": dangers[:n]}
            returns, chosen, log_probs = torch.full((n,), end), rows["actions"][:, None], probs[:n].log()
            usual = torch.zeros(n, 37).scatter_(1, chosen, gae(rows, values[:n], returns, 0.5)[:, None])
            danger = danger_table(known_dangers(dangers[:n]), values[:n], log_probs)
            other = torch.zeros(n, 37).scatter_(1, chosen, gae(rows, values[:n], returns, 0.5, hit=was_hit(rows), danger=danger.sum(1))[:, None])
            other[:, :34] += danger
            for name, table in (("usual", usual), ("danger", other)):
                pull = table - probs[:n] * table.sum(dim=1, keepdim=True)      # what the lesson does to the scores of the answers
                average[name][:n] += probs[0, first] * probs[1, second] * pull
                spread[name] += (probs[0, first] * probs[1, second] * pull.square().sum()).item()
    assert torch.allclose(average["usual"], average["danger"], atol=1e-6) and average["usual"].abs().max() > 0.1
    assert spread["danger"] < spread["usual"]


def test_after_a_hit_only_the_guesses_count():
    """Three answers, and somebody won on the last one. With after-values, that answer keeps what the critic saw right after it."""
    rows = {"game": torch.zeros(3, dtype=torch.long), "seat": torch.zeros(3, dtype=torch.long)}
    values, after, returns = torch.tensor([1.0, 3.0, 2.0]), torch.tensor([1.5, 2.5, 2.25]), torch.full((3,), -4.0)
    hit, danger = torch.tensor([False, False, True]), torch.tensor([-0.5, 0.0, -0.25])
    assert gae(rows, values, returns, 0.0, hit=hit, danger=danger).tolist() == [2 - 0.5, -1.0, -0.25]
    assert gae(rows, values, returns, 0.0, after, luck=0.5, hit=hit, danger=danger).tolist() == [0.5 + 0.75 - 0.5, -0.5 - 0.25, 0.25 - 0.25]


def rows_with_dangerous_honours(played_claims):
    """Self-play rows, as if somebody would have won 3 tai on every honour."""
    rows, _ = played_claims
    return dict(rows, dangers=3 * rows["masks"][:, :34].to(torch.uint8) * (torch.arange(34) >= 27))


def test_the_critic_learns_which_tiles_are_dangerous(played_claims):
    rows = rows_with_dangerous_honours(played_claims)
    returns = torch.zeros(len(rows["actions"]))
    critic = small_network(claim_head=True, model_type="equalviews").add_danger_head()
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)

    def guess():
        with torch.no_grad():
            critic_guess(critic, rows)
            return danger_guess(critic, rows)
    assert sees_danger(guess(), rows) < 0.1
    for _ in range(25):
        train_critic(critic, optimizer, rows, returns, minibatch=128, after=0.5)
    danger, held = guess(), rows["masks"][:, :34]
    honour = held & (torch.arange(34) >= 27)
    assert sees_danger(danger, rows) > 0.9
    assert danger[:, 0][honour].mean() == pytest.approx(PRICES[3], abs=0.1) and danger[:, 1][honour].mean() > 0.9
    assert danger[:, 1][held & ~honour].mean() < 0.1 and (danger[:, :, :][~held[:, None].expand(-1, 2, -1)] == 0).all()


def test_the_network_learns_about_dangers_that_it_never_met(played_claims):
    """Somebody would have won on every honour, but the network never threw one. With --danger it still learns to keep them."""
    rows = rows_with_dangerous_honours(played_claims)
    never = rows["masks"][:, 27:34].any(1) & rows["masks"][:, :27].any(1) & (rows["actions"] < 27)
    rows = {name: column[never] for name, column in rows.items()}
    danger, nothing = known_dangers(rows["dangers"]), torch.zeros(len(rows["actions"]))        # no chips, and the critic expected none
    model, clone = [small_network(claim_head=True) for _ in range(2)]
    optimizer, share_of_honours = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for _ in range(15):
        log_probs = all_log_probs(model, rows, 1.0)
        share_of_honours.append(log_probs.exp()[:, 27:34].sum(1).mean().item())
        table = torch.zeros_like(log_probs)
        table[:, :34] = danger_table(danger, nothing, log_probs)
        ppo_update(model, clone, optimizer, rows, table, 1.0, minibatch=64, target_kl=1.0, kl_weight=0.0)
    assert share_of_honours[-1] < share_of_honours[0] / 3, share_of_honours


def test_a_critic_can_start_and_stop_looking_at_danger(tmp_path):
    """From a run without --danger to one with it: the new head starts fresh, the rest of the critic goes on. And back: the head is dropped."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64",
              "--train-critic", "0.5", "--calm-critic", "0.5", "--iterations", "1", "--critic-lr", "0"]
    before = None
    for number, more in enumerate(([], ["--danger"], [])):
        start = ["--critic-head", str(tmp_path / f"run{number - 1}_resume.pt")] if number else []
        main(common + start + more + ["--out", str(tmp_path / f"run{number}.pt")])
        saved = torch.load(tmp_path / f"run{number}_resume.pt", map_location="cpu", weights_only=False)
        for name in ("critic", "judge"):
            assert any(weight.startswith("danger_head.") for weight in saved[name]) == bool(more)
            assert before is None or all(torch.equal(saved[name][weight], before[name][weight]) for weight in before[name] if weight in saved[name])
        before = saved


def test_the_reader_of_a_careful_network_is_the_calm_critic(tmp_path):
    """The reader learns from the opened hands, together with the critic. The lessons of the player don't touch it."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="careful")
    common = ["--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--iterations", "2",
              "--train-critic", "0.5", "--danger", "--critic-results", "--calm-critic", "0.5"]
    main(common + ["--init", init, "--out", str(tmp_path / "one.pt")])
    start, bot = small_network(True, model_type="careful").state_dict(), torch.load(tmp_path / "one.pt")["state_dict"]
    saved = torch.load(tmp_path / "one_resume.pt", map_location="cpu", weights_only=False)
    reader = {name.removeprefix("reader."): weight for name, weight in bot.items() if name.startswith("reader.")}
    assert reader and all(torch.equal(weight, saved["judge"][name]) for name, weight in reader.items())
    assert any(not torch.equal(weight, start["reader." + name]) for name, weight in reader.items())
    assert not torch.equal(bot["stem.weight"], start["stem.weight"]) and not torch.equal(bot["care.weight"], start["care.weight"])

    # With a critic that doesn't learn any more, the reader must stay as it is, although the player goes on learning.
    main(common + ["--init", str(tmp_path / "one.pt"), "--critic-head", str(tmp_path / "one_resume.pt"), "--calm-critic", "1.0",
                   "--out", str(tmp_path / "two.pt")])
    after = torch.load(tmp_path / "two.pt")["state_dict"]
    assert all(torch.equal(after["reader." + name], weight) for name, weight in reader.items())
    assert not torch.equal(after["stem.weight"], bot["stem.weight"])


# ------------------------------------------------------------ --play-ahead: learning while the next hands are played
def test_other_work_gets_done_while_the_hands_are_played(played):
    done = []

    def work():
        for number in range(20):
            done.append(number)
            yield

    play = SelfPlay(workers=0)
    rows, chips = play.play(small_network(), range(10_000_000, 10_000_006), 2, 1.0, "cpu", meanwhile=work())
    play.close()
    assert done == list(range(20))                             # all of it, in the right order, and no error when it ran out
    assert torch.equal(chips, played[1]) and all(torch.equal(rows[name], played[0][name]) for name in rows)


def test_a_lesson_in_pieces_is_the_same_lesson(played_claims):
    """The gradients of the pieces are added up before the network moves. And the critic: the same. (With plain steps, SGD. Adam
    turns the smallest rounding differences into visible ones.)"""
    rows, chips = played_claims
    advantage, returns = torch.randn(len(rows["actions"])), rows["masks"][:, 27:34].any(dim=1).float()
    clone, results = small_network(claim_head=True), []
    for piece in (None, 50):
        model = small_network(claim_head=True)
        torch.manual_seed(1)                                   # the same minibatches
        log = ppo_update(model, clone, torch.optim.SGD(model.parameters(), lr=0.1), rows, advantage, 1.0, epochs=2, minibatch=128,
                         target_kl=10, kl_weight=0.1, entropy_weight=0.1, piece=piece)
        critic = small_network(claim_head=True)
        torch.manual_seed(1)
        train_critic(critic, torch.optim.SGD(critic.parameters(), lr=0.1), rows, returns, minibatch=128, piece=piece)
        results.append((model.state_dict(), critic.state_dict(), log))
    (model, critic, log), (other_model, other_critic, other_log) = results
    start = clone.state_dict()
    assert apart(model, other_model, start) < 0.001 and apart(critic, other_critic, start) < 0.001
    assert max((model[name] - start[name]).abs().max().item() for name in model) > 1e-3
    assert log["steps"] == other_log["steps"] and log["kl"] == pytest.approx(other_log["kl"], rel=0.01)


def test_playing_ahead(tmp_path, monkeypatch):
    """The hands of round 2 are played while the network learns from round 1, so by the network from before that lesson. After a
    save nothing is played ahead, and a run that was cut off there goes on exactly like one that wasn't."""
    plays = []

    class Watched(SelfPlay):
        def play(self, model, deals, *args, meanwhile=None, **more):
            plays.append((deals[0], copy.deepcopy(model.state_dict()), meanwhile is not None))
            return super().play(model, deals, *args, meanwhile=meanwhile, **more)

    monkeypatch.setattr("ml.train_ppo.SelfPlay", Watched)
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--resume-every", "2", "--baseline", "critic",
              "--minibatch", "64", "--train-critic", "0.5", "--play-ahead"]
    main(common + ["--iterations", "4", "--out", str(tmp_path / "straight.pt")])
    firsts, networks, ahead = zip(*plays)
    assert [deal - firsts[0] for deal in firsts] == [0, 2, 4, 6]           # every deal once, in order
    assert ahead == (False, True, False, True)
    same = [all(torch.equal(a[name], b[name]) for name in a) for a, b in zip(networks, networks[1:])]
    assert same == [True, False, True]

    main(common + ["--iterations", "2", "--out", str(tmp_path / "cut.pt")])
    main(common + ["--iterations", "4", "--out", str(tmp_path / "cut.pt"), "--resume"])
    straight, resumed = [torch.load(tmp_path / f"{name}.pt", map_location="cpu")["state_dict"] for name in ("straight", "cut")]
    start = small_network(claim_head=True, model_type="equalviews").state_dict()
    assert apart(straight, resumed, start) < 0.01              # see test_resume_carries_on_exactly
    assert max((straight[name] - start[name]).abs().max().item() for name in straight) > 1e-3
