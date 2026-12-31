"""Tests for the pong/kong/chow tools: make_claim_clone.py, analyze_claims.py, compare_baselines.py --claims, --chows.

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
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, PONG_CHOICE, WITHOUT_CHOW  # noqa: E402
from ml.encode import NUM_PLANES                               # noqa: E402
from ml.model import build_model, load_model                   # noqa: E402
from ml.train_reinforce import SelfPlay                        # noqa: E402
from tools import analyze_claims, make_claim_clone             # noqa: E402
from tools.compare_baselines import compare                    # noqa: E402
from tools.evaluate import deal_setup, make_bot                # noqa: E402

TINY = {"channels": 16, "blocks": 1}


def save_network(path, model_type="suitgrid", **heads):
    torch.manual_seed(0)
    model = build_model(model_type, NUM_PLANES, **heads, **TINY)
    torch.save({"num_planes": NUM_PLANES, "model_type": model_type, "size": TINY, **heads,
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
    assert make_claim_clone.past_score("another/folder/b.pt", logs=str(tmp_path)) == pytest.approx(1.2)
    assert make_claim_clone.best_parent(files[2:]) == files[2]  # nothing to compare: the first one that exists


def test_soft_answers_leave_room_to_try_the_other_answers():
    masks = torch.zeros(2, WITHOUT_CHOW, dtype=torch.bool)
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
    make_claim_clone.copy_rule(model, rows, rows, doubt=0.1, epochs=120, minibatch=64, lr=1e-2, temperature=temperature)
    result = make_claim_clone.agreement(model, rows, temperature)
    assert result["all"] > 0.95 and 0.03 < result["tries another answer"] < 0.25
    moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("claim_head.") for k in moved)


@pytest.mark.parametrize("lesson", [make_claim_clone.PONGS, make_claim_clone.CHOWS])
def test_extra_batches_keep_only_the_questions_for_the_new_head(tmp_path, lesson):
    parent = load_model(save_network(tmp_path / "parent.pt", claim_head=lesson is make_claim_clone.CHOWS))

    def play(**options):
        torch.manual_seed(0)                                                     # so that both plays are the same
        return make_claim_clone.play_hands(parent, lesson, "balanced", [3], 20, 0, "cpu", surprise=0.1, **options)

    rows, returns, batch = play()
    questions, their_returns, _ = play(only_questions=True)
    ask = make_claim_clone.questions_for(lesson, rows)
    assert 0 < ask.sum() < len(ask) and (batch == 3).all()
    assert all(torch.equal(questions[name], column[ask]) for name, column in rows.items())
    assert torch.equal(their_returns, returns[ask])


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


def test_chow_clone_end_to_end_and_ppo_can_start_from_it(tmp_path):
    """--chow: the same steps, starting from a network that already decides its pongs and kongs."""
    parent, critic = save_network(tmp_path / "parent.pt", claim_head=True), save_network(tmp_path / "critic.pt", value_head=True)
    out = tmp_path / "chow"
    command = ["--chow", "--critic", critic, "--out", str(out), "--workers", "0", "--tiny", "--temperature", "4"]
    with pytest.raises(SystemExit):                                              # pongs and kongs come first
        make_claim_clone.main(command + ["--parent", save_network(tmp_path / "old.pt")])
    with pytest.raises(SystemExit):                                              # not a chow rule
        make_claim_clone.main(command + ["--parent", parent, "--rule", "greedy"])
    make_claim_clone.main(command + ["--parent", parent])
    rule = json.load(open(out / "rule.json"))["rule"]
    assert rule in ("never", "balanced")
    old, clone, ruled = load_model(parent), load_model(out / "clone.pt"), load_model(out / "parent_rule.pt")
    assert clone.chow_head is not None and clone.chow_rule == ruled.chow_rule == rule and ruled.chow_head is None
    for name, weight in old.state_dict().items():                                # discards, pongs and kongs: untouched
        assert torch.equal(weight, clone.state_dict()[name])
    assert json.load(open(out / "copy.json"))["questions"] > 0
    best = json.load(open(out / "lambda.json"))["chow_lambda"]
    assert best in make_claim_clone.LAMBDAS and "clone_vs_rule" in json.load(open(out / "level.json"))

    train_ppo.main(["--init", str(out / "clone.pt"), "--critic", critic, "--critic-head", str(out / "critic_head.pt"),
                    "--baseline", "critic", "--gae-lambda", "0.5", "--iterations", "1", "--deals", "2", "--repeats", "2",
                    "--workers", "0", "--check-every", "1", "--check-deals", "2", "--check-vs", f"net:{out / 'parent_rule.pt'}",
                    "--out", str(tmp_path / "ppo.pt")])
    trained = torch.load(tmp_path / "ppo.pt", map_location="cpu")
    assert trained["claim_head"] and trained["chow_head"] and trained["chow_rule"] == rule
    assert trained["ppo"]["chow_lambda"] == best                                 # train_ppo.py took it from clone.pt

    # The control run: the parent trains on without chows, with the critic it had.
    train_ppo.main(["--init", str(out / "parent.pt"), "--critic", critic, "--critic-head", str(out / "parent_critic_head.pt"),
                    "--baseline", "critic", "--iterations", "1", "--deals", "2", "--repeats", "2", "--workers", "0",
                    "--out", str(tmp_path / "control.pt")])
    control = torch.load(tmp_path / "control.pt", map_location="cpu")
    assert control["claim_head"] and not control.get("chow_head")


def test_chow_clone_for_the_training_with_the_better_judge(tmp_path):
    """--only-head: only the new head. The critic of the parent, all of its weights, goes on with train_ppo.py --only-critic."""
    parent, out = save_network(tmp_path / "small.pt", claim_head=True, model_type="equalviews"), tmp_path / "chow"
    judge = ["--baseline", "critic", "--train-critic", "1", "--critic-results", "--deals", "2", "--repeats", "1", "--iterations", "1",
             "--workers", "0"]
    train_ppo.main(["--init", parent, *judge, "--out", str(tmp_path / "bot.pt")])                 # the parent, and a critic that learned with it
    make_claim_clone.main(["--chow", "--only-head", "--rule", "balanced", "--parent", str(tmp_path / "bot.pt"), "--out", str(out),
                           "--workers", "0", "--tiny"])
    assert sorted(path.name for path in out.iterdir()) == ["clone.pt", "copy.json", "copy.pt", "level.json", "parent.pt", "parent_rule.pt", "rule.json"]
    before, after = [torch.load(path, map_location="cpu")["state_dict"] for path in (tmp_path / "bot.pt", out / "clone.pt")]
    assert all(torch.equal(weight, after[name]) for name, weight in before.items())
    assert {name.split(".")[0] for name in after if name not in before} == {"chow_head"}
    train_ppo.main(["--init", str(out / "clone.pt"), "--critic", parent, "--critic-head", str(tmp_path / "bot_resume.pt"), "--only-critic", *judge,
                    "--out", str(tmp_path / "judge.pt")])
    assert load_model(tmp_path / "judge.pt").chow_head is not None


@pytest.mark.parametrize("likes", ["low tiles", "nothing"])
def test_the_chow_head_learns_a_rule_and_only_the_chow_head_changes(tmp_path, likes):
    """Rules that are easy to see: chow every tile from 1 to 4, or never."""
    parent = save_network(tmp_path / "parent.pt", claim_head=True)
    selfplay = SelfPlay(workers=0)
    rows, _ = selfplay.play(load_model(parent), range(8_000_000, 8_000_040), 1, 1.0, "cpu", claims="network", chows="rule",
                            chow_rule="never")
    selfplay.close()
    chows, pong = rows["masks"][:, FIRST_CHOW:], rows["masks"][:, PONG_CHOICE]
    ask = chows.any(1) & ~pong
    rows = {name: column[ask] for name, column in rows.items()}
    first_chow = FIRST_CHOW + chows[ask].float().argmax(1)
    wanted = rows["tile"] % 9 < 4 if likes == "low tiles" else torch.zeros_like(rows["tile"], dtype=torch.bool)
    rows["rule"] = torch.where(wanted, first_chow, PASS_CHOICE)
    torch.manual_seed(0)
    model = load_model(parent, chow_head=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    make_claim_clone.copy_rule(model, rows, rows, doubt=0.1, epochs=150, minibatch=64, lr=1e-2, head="chow_head")
    result = make_claim_clone.agreement(model, rows)
    assert result["all"] > 0.95 and 0.03 < result["tries another answer"] < 0.25
    moved = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("chow_head.") for k in moved)


def test_the_critic_report_finds_my_chows():
    """Rows with a chow of mine on the table: tiles in my melds that aren't there three times."""
    from bots.test_bots import make_view
    from engine.scoring import Meld
    from ml.encode import encode
    from ml.packed import pack_states
    states = []
    for melds in ([], [Meld("pong", 5)], [Meld("concealed_kong", 30)], [Meld("chow", 3)], [Meld("pong", 5), Meld("chow", 12)]):
        view = make_view("123m", [], melds=melds)
        view.melds[0] = [t for m in melds for t in m.tiles()]
        states.append(encode(view)[0])
    rows = {"states": pack_states(torch.stack(states))}
    assert make_claim_clone.chow_of_mine(rows).tolist() == [False, False, False, True, True]


# ------------------------------------------------------------ analyze_claims.py
@pytest.mark.parametrize("chow_head, chows", [(False, False), (False, True), (True, True)])
def test_worth_comes_from_real_games(tmp_path, chow_head, chows):
    """The network's own answer must lead to exactly the hand that was really played, and the report must
    add up the differences. (Also for the chows a network without a chow head leaves on the table.)"""
    path = save_network(tmp_path / "m.pt", claim_head=True, chow_head=chow_head)
    first = analyze_claims.FIRST_DEAL
    records = analyze_claims.study((first, 3, path, chows))
    bot = make_bot("net", path)
    results = {deal: analyze_claims.play_on(Game(**deal_setup(deal)), bot) for deal in range(first, first + 3)}
    assert len(records) > 5
    for r in records:
        assert r["chips"][r["answers"]["network"]] == results[r["deal"]][r["seat"]]
        assert analyze_claims.worth(r, PASS_CHOICE) == 0
        assert set(r["answers"].values()) <= set(r["chips"])
        assert set(r["situations"]) == set(r["chips"]) - {PASS_CHOICE}
        assert all(name in analyze_claims.LINES for lines in r["situations"].values() for name in lines)
    text = analyze_claims.report(records, 3)
    assert "the network minus greedy" in text
    assert ("the network minus bal.chow" in text) == ("chow, closed hand" in text) == chows


def test_situations():
    from bots.test_bots import make_view, tile
    from engine.game import PASS, Action
    from engine.scoring import Meld
    from ml.decisions import PONG, TABLE_KONG, questions

    def lines(view, choice=PONG_CHOICE):
        return analyze_claims.situations(view, questions(view, chow=True)[0], choice)

    view = make_view("Rd Rd 123m 456p 789s 2s 5s", [PONG, PASS], phase="claim", offer=tile("Rd"))
    assert lines(view)[0] == "pong of a dragon, my wind or the round wind"
    view = make_view("99m 123m 456p 78s 24s", [PONG, PASS], phase="claim", offer=tile("9m"))
    assert lines(view) == ["pong of a 1 or 9", "pong, doesn't bring the hand closer", "pong, hand still closed",
                           "pong, more than 60 tiles left", "pong, gives up a closed ping hu"]
    view = make_view("555p 123m", [PONG, TABLE_KONG, PASS], phase="claim", offer=tile("5p"))
    assert lines(view) == ["I hold three of it: pong"] and lines(view, KONG_CHOICE) == ["I hold three of it: kong"]
    kong = Action("kong", tile("5p"))
    view = make_view("5p 123m", [kong, Action("discard", tile("1m"))], melds=[Meld("pong", tile("5p"))])
    assert lines(view, KONG_CHOICE) == ["my own kong: fourth tile of my pong"]

    # Chows. 45s and a 3s: a 6s would have fitted too.
    view = make_view("123m 456p 99m 45s 7s E", [Action("chow", tile("3s")), PASS], phase="claim", offer=tile("3s"))
    assert lines(view, FIRST_CHOW) == ["chow, closed hand, brings it closer", "closer chow, two tiles would fit",
                                       "closer chow, no such tai yet", "closer chow, more than 60 tiles left"]
    # 46s and a 5s: nothing else fits. The hand is open, with a tai from the Red dragons.
    view = make_view("123m 99m 46s 7p E", [Action("chow", tile("4s")), PASS], phase="claim", offer=tile("5s"),
                     melds=[Meld("pong", tile("Rd"))])
    view.wall_left = 40
    assert lines(view, FIRST_CHOW + 1) == ["chow, open hand, brings it closer", "closer chow, only this tile fits (gap, edge)",
                                           "closer chow, I have a tai besides men qing", "closer chow, 60 tiles or fewer left"]
    # 12s and a 3s, or 89s and a 7s: the edge, only one tile fits.
    for hand, low, offer, choice in (("12s", "1s", "3s", FIRST_CHOW + 2), ("89s", "7s", "7s", FIRST_CHOW)):
        view = make_view("123m 456p 99m E " + hand, [Action("chow", tile(low)), PASS], phase="claim", offer=tile(offer))
        assert lines(view, choice)[1] == "closer chow, only this tile fits (gap, edge)"
    # Nothing gained: 123s is a run already.
    view = make_view("123s 456p 789m 99m E", [Action("chow", tile("1s")), PASS], phase="claim", offer=tile("1s"))
    assert lines(view, FIRST_CHOW) == ["chow, closed hand, doesn't bring it closer"]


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
        return analyze_claims.situations(view, questions(view)[0], PONG_CHOICE)

    view = make_view("4577p 234557789s", [PONG, PASS], phase="claim", offer=tile("7p"))
    assert GreedyBot().choose_action(view) == PONG and BalancedBot().choose_action(view) == PASS
    line = "pong, gives up a closed ping hu"
    assert line in lines("") and "pong, brings the hand closer" in lines("")
    assert line in lines("f3")                                 # a flower that isn't mine (I'm East) changes nothing
    assert line not in lines("f1") and line not in lines("a1")          # my own flower or an animal: no ping hu


# ------------------------------------------------------------ compare_baselines.py
@pytest.mark.parametrize("head", [None, "claim_head", "chow_head"])
def test_compare_baselines_for_discards_claims_and_chows(tmp_path, head):
    model = load_model(save_network(tmp_path / "m.pt", claim_head=head is not None, chow_head=head == "chow_head"))
    critic = load_model(save_network(tmp_path / "c.pt", value_head=True))
    match, sure = compare(model, critic, head, 0, "cpu", reference_batches=2, test_batches=2, deals=2, repeats=2)
    assert "same deal" in match and all(m.shape == (2, 2) and m.abs().max() <= 1.001 for m in match.values())
    assert -1.001 <= sure <= 1.001
    # Only the part that is being judged was looked at.
    assert {name.split(".")[0] for name, w in model.named_parameters() if w.requires_grad} == (
        {head} if head else {"stem", "blocks", "tile_head", "global_head"})


def test_compare_two_critics_on_everything(tmp_path, monkeypatch):
    """All questions and the whole network. A critic gets the same marks whatever it is called, another one gets others."""
    class LuckyHands(SelfPlay):                                # this small untrained network never wins: make up the chips
        def play(self, *args, **more):
            rows, chips = super().play(*args, **more)
            return rows, torch.randn_like(chips)

    monkeypatch.setattr("tools.compare_baselines.SelfPlay", LuckyHands)
    model = load_model(save_network(tmp_path / "m.pt", claim_head=True))
    one = load_model(save_network(tmp_path / "c.pt", value_head=True))
    other = load_model(tmp_path / "c.pt")
    with torch.no_grad():
        other.value_head[2].weight.mul_(-50)
    match, _ = compare(model, {"one": one, "same": one, "other": other}, "everything", 0, "cpu", reference_batches=2, test_batches=2,
                       deals=2, repeats=2, lambdas=(0.5,), skip_sure=0.99)
    assert list(match) == ["raw chips", "same deal", "one, GAE lambda 0.5", "same, GAE lambda 0.5", "other, GAE lambda 0.5"]
    assert torch.equal(match["one, GAE lambda 0.5"], match["same, GAE lambda 0.5"])
    assert not torch.allclose(match["one, GAE lambda 0.5"], match["other, GAE lambda 0.5"])
    assert all(weight.requires_grad for weight in model.parameters())


def test_every_question_in_the_report_was_really_asked(tmp_path):
    """One record per pong/kong question of the hands that were played, whoever answers it."""
    from ml.decisions import fixed_move, move, questions
    path = save_network(tmp_path / "old.pt")                   # no claim head: GreedyBot's rule answers
    deal = analyze_claims.FIRST_DEAL
    for chows in (False, True):
        bot, count = make_bot("net", path), 0
        records = analyze_claims.study((deal, 1, path, chows))
        game = Game(**deal_setup(deal))
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = fixed_move(view, chows)
            for question in questions(view, chows) if action is None else []:
                count += question.is_claim()
                action = move(view, question, bot.answer(view, question))
                if action is not None:
                    break
            game.apply(view.seat, action)
        assert len(records) == count > 0
        assert all(r["answers"]["network"] == r["answers"]["greedy"] for r in records)
        assert any(c >= FIRST_CHOW for r in records for c in r["chips"]) == chows
