"""Tests for the pong/kong tools: make_claim_clone.py, learn_both_ways.py, analyze_claims.py, compare_baselines.py --claims.

Run:  python -m pytest tools/test_claims.py -q
Everything runs inside the test process with a tiny network, so these tests need little memory."""

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.game import Game                                   # noqa: E402
from engine.view import view_for                               # noqa: E402
from ml import train_ppo                                       # noqa: E402
from ml.decisions import NUM_CHOICES, PASS_CHOICE, PONG_CHOICE  # noqa: E402
from ml.encode import NUM_PLANES                               # noqa: E402
from ml.model import build_model, load_model                   # noqa: E402
from ml.train_reinforce import SelfPlay                        # noqa: E402
from tools import analyze_claims, learn_both_ways, make_claim_clone             # noqa: E402
from tools.compare_baselines import compare                    # noqa: E402
from tools.evaluate import deal_setup, make_bot                # noqa: E402

TINY = {"channels": 16, "blocks": 1}


def save_network(path, **heads):
    torch.manual_seed(0)
    model = build_model("suitgrid", NUM_PLANES, **heads, **TINY)
    torch.save({"num_planes": NUM_PLANES, "model_type": "suitgrid", "size": TINY, **heads,
                "state_dict": model.state_dict()}, path)
    return str(path)


# ------------------------------------------------------------ make_claim_clone.py
def test_best_parent_reads_the_test_logs(tmp_path):
    for name, balanced, mixed in (("a", 0.4, 1.4), ("b", 0.9, 1.5), ("c", 1.2, None)):
        (tmp_path / f"{name}.pt").touch()
        (tmp_path / f"dup_{name}_balanced.log").write_text(
            f"old try\n  chips per hand vs balanced: +9.000   95% CI\n  chips per hand vs balanced: {balanced:+.3f}   95% CI")
        if mixed is not None:                                  # c's last test isn't finished: not comparable
            (tmp_path / f"dup_{name}_mixed.log").write_text(
                f"  chips per hand vs balanced,hightai,defensive: {mixed:+.3f}   95% CI +1.0 to +2.0")
    files = [str(tmp_path / f"{name}.pt") for name in ("a", "b", "c", "missing")]
    assert make_claim_clone.past_score(files[1]) == pytest.approx(1.2)
    assert make_claim_clone.past_score(files[2]) is None
    assert make_claim_clone.best_parent(files) == files[1]
    assert make_claim_clone.best_parent(files[2:]) == files[2]  # nothing to compare: the first one that exists


def test_soft_answers_leave_room_to_try_the_other_answers():
    masks = torch.zeros(2, NUM_CHOICES, dtype=torch.bool)
    masks[0, [34, 35]] = True
    masks[1, [34, 35, 36]] = True
    target = make_claim_clone.soft_answers({"masks": masks, "rule": torch.tensor([35, 34])}, 0.1)
    assert torch.allclose(target[0, 34:], torch.tensor([0.1, 0.9, 0.0]))
    assert torch.allclose(target[1, 34:], torch.tensor([0.9, 0.05, 0.05]))
    assert torch.allclose(target.sum(1), torch.ones(2)) and target[:, :34].sum() == 0


@pytest.mark.parametrize("temperature", [5.0, 2.0])
def test_the_copy_learns_the_rule_and_only_the_claim_head_changes(tmp_path, temperature):
    """A rule that is easy to see: pong honours, pass on everything else."""
    parent = save_network(tmp_path / "parent.pt")
    selfplay = SelfPlay(workers=0)
    rows, _ = selfplay.play(load_model(parent), range(8_000_000, 8_000_040), 1, 1.0, "cpu", claims="rule")
    selfplay.close()
    ask = rows["masks"][:, PONG_CHOICE]
    rows = {name: column[ask] for name, column in rows.items()}
    rows["rule"] = torch.where(rows["tile"] >= 27, PONG_CHOICE, PASS_CHOICE)
    torch.manual_seed(0)
    model = load_model(parent, claim_head=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    make_claim_clone.copy_rule(model, rows, rows, doubt=0.1, epochs=60, minibatch=64, lr=1e-2, temperature=temperature)
    result = make_claim_clone.agreement(model, rows, temperature)
    assert result["all"] > 0.95 and 0.03 < result["tries another answer"] < 0.25
    moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("claim_head.") for k in moved)


def test_make_claim_clone_end_to_end_and_ppo_can_start_from_it(tmp_path):
    parent, critic = save_network(tmp_path / "parent.pt"), save_network(tmp_path / "critic.pt", value_head=True)
    head = {"value_head": load_model(critic).value_head.state_dict()}
    torch.save(head, tmp_path / "parent_resume.pt")
    out = tmp_path / "claims"
    command = ["--parent", parent, "--critic", critic, "--out", str(out), "--workers", "0", "--tiny", "--temperature", "4"]
    make_claim_clone.main(command)
    rule = json.load(open(out / "rule.json"))["rule"]
    clone = load_model(out / "clone.pt")
    assert clone.claim_head is not None and clone.claim_rule == rule
    state, mask = torch.rand(5, NUM_PLANES, 34), torch.rand(5, 34) > 0.5
    assert torch.equal(clone(state, mask), load_model(parent)(state, mask))      # the parent's discards, exactly
    parent_rule = load_model(out / "parent_rule.pt")                             # the parent, playing with that rule
    assert parent_rule.claim_rule == rule and parent_rule.claim_head is None
    assert torch.equal(clone(state, mask), parent_rule(state, mask))
    assert json.load(open(out / "copy.json"))["questions"] > 0
    best = json.load(open(out / "lambda.json"))["claim_lambda"]
    assert best in make_claim_clone.LAMBDAS

    times = {f.name: f.stat().st_mtime_ns for f in out.iterdir()}
    make_claim_clone.main(command)                                               # everything is done already
    assert times == {f.name: f.stat().st_mtime_ns for f in out.iterdir()}

    train_ppo.main(["--init", str(out / "clone.pt"), "--critic", critic, "--critic-head", str(out / "critic_head.pt"),
                    "--baseline", "critic", "--gae-lambda", "0.5", "--iterations", "1", "--deals", "2", "--repeats", "2",
                    "--workers", "0", "--check-every", "1", "--check-deals", "2", "--check-vs", f"net-rule:{out / 'clone.pt'}",
                    "--out", str(tmp_path / "ppo.pt")])
    trained = torch.load(tmp_path / "ppo.pt", map_location="cpu")
    assert trained["claim_head"] and trained["claim_rule"] == rule
    assert trained["ppo"]["claim_lambda"] == best                                # train_ppo.py took it from clone.pt


# ------------------------------------------------------------ learn_both_ways.py
def test_learn_both_ways_end_to_end(tmp_path, monkeypatch):
    old, out = save_network(tmp_path / "old.pt", claim_head=True), tmp_path / "both"
    command = ["--network", old, "--out", str(out), "--workers", "0", "--tiny"]
    chips = {"chips": (0.3, 0.2, 0.4)}                                           # clearly better: 0.3, at least 0.2
    monkeypatch.setattr(learn_both_ways, "evaluate", lambda bot, vs, deals, workers: chips)
    learn_both_ways.main(command)
    first = learn_both_ways.FIRST_DEAL
    for number in (1, 2):                                                        # every round has its own walls
        rows = torch.load(out / f"hands{number}.pt")
        assert set(rows["game"].tolist()) <= set(range(first + 32 * (number - 1), first + 32 * number))
        assert rows["masks"][:, PASS_CHOICE].all()                               # only pong/kong questions
    new = load_model(out / "start.pt")
    state, mask = torch.rand(5, NUM_PLANES, 34), torch.rand(5, 34) > 0.5
    assert torch.equal(new(state, mask), load_model(old)(state, mask))           # exactly the same discards
    same = [torch.equal(a, b) for a, b in zip(new.state_dict().values(), load_model(out / "round2.pt").state_dict().values())]
    assert all(same) and not torch.equal(new.claim_head[0].weight, load_model(old).claim_head[0].weight)

    # Run again: only the step without a result is done. This time the test isn't clear, so the old network stays.
    times = {f.name: f.stat().st_mtime_ns for f in out.iterdir() if f.name not in ("start.pt", "result.json")}
    os.remove(out / "result.json")
    chips["chips"] = (0.3, -0.1, 0.7)
    learn_both_ways.main(command)
    assert times == {name: (out / name).stat().st_mtime_ns for name in times}
    assert (out / "start.pt").read_bytes() == open(old, "rb").read()
    assert json.load(open(out / "result.json"))["start.pt is"] == "old"


# ------------------------------------------------------------ analyze_claims.py
def test_worth_comes_from_real_games(tmp_path):
    """The network's own answer must lead to exactly the hand that was really played, and the report must
    add up the differences."""
    path = save_network(tmp_path / "m.pt", claim_head=True)
    first = analyze_claims.FIRST_DEAL
    records = analyze_claims.study((first, 6, path))
    bot = make_bot("net", path)
    results = {deal: analyze_claims.play_on(Game(**deal_setup(deal)), bot) for deal in range(first, first + 6)}
    assert len(records) > 5
    for r in records:
        assert r["chips"][r["network"]] == results[r["deal"]][r["seat"]]
        assert analyze_claims.worth(r, PASS_CHOICE) == 0
        assert {r["greedy"], r["balanced"]} <= set(r["chips"])
    text = analyze_claims.report(records, 6)
    assert "the network minus greedy" in text


def test_situations():
    from bots.test_bots import make_view, tile
    from engine.game import PASS, Action
    from engine.scoring import Meld
    from ml.decisions import PONG, TABLE_KONG, questions

    def lines(view):
        return analyze_claims.situations(view, questions(view)[0])

    view = make_view("Rd Rd 123m 456p 789s 2s 5s", [PONG, PASS], phase="claim", offer=tile("Rd"))
    assert lines(view)[0] == "pong of a dragon, my wind or the round wind"
    view = make_view("99m 123m 456p 78s 24s", [PONG, PASS], phase="claim", offer=tile("9m"))
    assert lines(view) == ["pong of a 1 or 9", "pong, doesn't bring the hand closer", "pong, hand still closed",
                           "pong, more than 60 tiles left", "pong, gives up a closed ping hu"]
    view = make_view("555p 123m", [PONG, TABLE_KONG, PASS], phase="claim", offer=tile("5p"))
    assert lines(view) == ["I hold three of it"]
    kong = Action("kong", tile("5p"))
    view = make_view("5p 123m", [kong, Action("discard", tile("1m"))], melds=[Meld("pong", tile("5p"))])
    assert lines(view) == ["my own kong: fourth tile of my pong"]


def test_a_pong_that_gives_up_a_closed_ping_hu():
    """A hand from real self-play. A pong of the 7p makes it ready at once, but ready for a hand without any tai,
    which isn't allowed to win. Closed it is close to a ping hu worth 5 tai. GreedyBot's rule falls for it."""
    from bots.greedy_bot import GreedyBot
    from bots.plan_bot import BalancedBot
    from bots.test_bots import make_view, tile
    from engine.game import PASS
    from engine.tiles import parse_tiles
    from ml.decisions import PONG, questions

    def lines(bonus):
        view.bonus[0][:] = parse_tiles(bonus)
        return analyze_claims.situations(view, questions(view)[0])

    view = make_view("4577p 234557789s", [PONG, PASS], phase="claim", offer=tile("7p"))
    assert GreedyBot().choose_action(view) == PONG and BalancedBot().choose_action(view) == PASS
    line = "pong, gives up a closed ping hu"
    assert line in lines("") and "pong, brings the hand closer" in lines("")
    assert line in lines("f3")                                 # a flower that isn't mine (I'm East) changes nothing
    assert line not in lines("f1") and line not in lines("a1")          # my own flower or an animal: no ping hu


# ------------------------------------------------------------ compare_baselines.py
@pytest.mark.parametrize("claims", [False, True])
def test_compare_baselines_for_discards_and_claims(tmp_path, claims):
    model = load_model(save_network(tmp_path / "m.pt", claim_head=claims))
    critic = load_model(save_network(tmp_path / "c.pt", value_head=True))
    match, sure = compare(model, critic, claims, 0, "cpu", reference_batches=2, test_batches=2, deals=2, repeats=2)
    assert "same deal" in match and all(m.shape == (2, 2) and m.abs().max() <= 1.001 for m in match.values())
    assert -1.001 <= sure <= 1.001


def test_every_question_in_the_report_was_really_asked(tmp_path):
    """One record per pong/kong question of the hands that were played, whoever answers it."""
    from ml.decisions import fixed_move, move, questions
    path = save_network(tmp_path / "old.pt")                   # no claim head: GreedyBot's rule answers
    deal, bot, count = analyze_claims.FIRST_DEAL, make_bot("net", path), 0
    records = analyze_claims.study((deal, 1, path))
    game = Game(**deal_setup(deal))
    while not game.is_over():
        view = view_for(game, game.to_act())
        action = fixed_move(view)
        for question in questions(view) if action is None else []:
            count += question.is_claim()
            action = move(view, question, bot.answer(view, question))
            if action is not None:
                break
        game.apply(view.seat, action)
    assert len(records) == count
    assert all(r["network"] == r["greedy"] for r in records)
