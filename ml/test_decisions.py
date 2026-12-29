"""Tests for the pong/kong questions (ml/decisions.py), the claim head and self-play with it.
(Chows have their own file: ml/test_chow.py.)

Run:  python -m pytest ml/test_decisions.py -q

Self-play runs inside the test process here (SelfPlay(workers=0)), so these tests need little memory."""

import pytest
import torch

from bots.greedy_bot import GreedyBot
from bots.network_bot import NetworkBot
from bots.plan_bot import BalancedBot
from bots.test_bots import discards_for, make_view, tile
from engine.game import PASS, WIN, Action, Game
from engine.scoring import Meld
from engine.tiles import RED
from engine.view import view_for
from ml.decisions import (KONG_CHOICE, NUM_CHOICES, PASS_CHOICE, PONG, PONG_CHOICE, TABLE_KONG, WITHOUT_CHOW,
                          fixed_move, move, questions, rule_choice)
from ml.encode import NUM_PLANES, encode
from ml.model import build_model, load_model
from ml.packed import unpack_states
from ml.train_reinforce import SelfPlay, choice_scores
from tools.evaluate import deal_setup, evaluate, make_bot

TINY = {"channels": 16, "blocks": 1}


def choices(question):
    return [c for c in range(NUM_CHOICES) if question.allowed[c]]


# ------------------------------------------------------------ which questions are asked?
def test_fixed_rules_need_no_question():
    chow = Action("chow", tile("3s"))
    assert fixed_move(make_view("Rd Rd 123m", [WIN, PONG, PASS], phase="claim", offer=RED)) == WIN
    assert fixed_move(make_view("123m 45s", [chow, PASS], phase="claim", offer=tile("6s"))) == PASS   # never chow
    assert fixed_move(make_view("123m 45s", [WIN, PASS], phase="rob", offer=tile("6s"))) == WIN
    assert fixed_move(make_view("Rd Rd 123m", [PONG, PASS], phase="claim", offer=RED)) is None
    assert fixed_move(make_view("123m E", discards_for("123m E"))) is None


def test_questions_about_someone_elses_tile():
    view = make_view("Rd Rd 123m", [PONG, PASS], phase="claim", offer=RED)
    view.offer_from = 3
    [question] = questions(view)
    assert question.is_claim() and choices(question) == [PASS_CHOICE, PONG_CHOICE]
    assert (question.tile, question.giver) == (RED, 3)
    assert move(view, question, PASS_CHOICE) == PASS and move(view, question, PONG_CHOICE) == PONG
    # With three of them a kong is possible too.
    view = make_view("Rd Rd Rd 123m", [PONG, TABLE_KONG, PASS], phase="claim", offer=RED)
    [question] = questions(view)
    assert choices(question) == [PASS_CHOICE, PONG_CHOICE, KONG_CHOICE]
    assert move(view, question, KONG_CHOICE) == TABLE_KONG


def test_questions_on_my_own_turn():
    """First each kong I could declare, one by one, then the discard."""
    hand = "5555p 9m 123s"                                   # four 5p in hand, and a pong of 9m on the table
    kongs = [Action("kong", tile("9m")), Action("kong", tile("5p"))]
    view = make_view(hand, kongs + discards_for(hand), melds=[Meld("pong", tile("9m"))])
    first, second, discard = questions(view)
    assert (first.tile, second.tile) == (tile("9m"), tile("5p"))
    assert choices(first) == choices(second) == [PASS_CHOICE, KONG_CHOICE] and first.giver == 0
    assert move(view, first, PASS_CHOICE) is None            # no kong: on to the next question
    assert move(view, second, KONG_CHOICE) == Action("kong", tile("5p"))
    assert not discard.is_claim() and choices(discard) == sorted({tile(t) for t in ("5p", "9m", "1s", "2s", "3s")})
    assert move(view, discard, tile("9m")) == Action("discard", tile("9m"))


@pytest.mark.parametrize("bot_class", [GreedyBot, BalancedBot])
def test_answering_like_a_bot_is_playing_like_that_bot(bot_class):
    """Whole games: ask the questions one by one and let a rule bot answer them. That must give
    exactly the moves the bot makes by itself, for claims, own kongs and passes."""
    bot, asked = bot_class(), {"claim": 0, "own kong": 0}
    for seed in range(40 if bot_class is GreedyBot else 6):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            expected, action = bot.choose_action(view), fixed_move(view)
            for question in questions(view) if action is None else []:
                if question.is_claim():
                    asked["claim" if view.phase == "claim" else "own kong"] += 1
                    action = move(view, question, rule_choice(bot, view, question))
                else:
                    action = move(view, question, bot.choose_discard(view))
                if action is not None:
                    break
            assert action == expected
            game.apply(view.seat, action)
    assert asked["claim"] > 0 and (asked["own kong"] > 0 or bot_class is BalancedBot)


# ------------------------------------------------------------ the claim head
def tiny_network(**heads):
    torch.manual_seed(0)
    return build_model("suitgrid", NUM_PLANES, **heads, **TINY).eval()


def save(path, model, **more):
    heads = {name: getattr(model, name) is not None for name in ("value_head", "claim_head")}
    torch.save({"num_planes": NUM_PLANES, "model_type": "suitgrid", "size": TINY, **heads,
                "state_dict": model.state_dict(), **more}, path)
    return str(path)


def always(model, choice):
    """Set the claim head to one fixed answer, whatever it is shown."""
    with torch.no_grad():
        for weight in model.claim_head.parameters():
            weight.zero_()
        model.claim_head[-1].bias[choice - PASS_CHOICE] = 50.0
    return model


def test_claim_head_keeps_the_discard_scores_and_the_size_limit(tmp_path):
    old = tiny_network(value_head=True)
    path = save(tmp_path / "old.pt", old)
    new = load_model(path, claim_head=True)                  # an older network gets a fresh claim head
    state, mask = torch.rand(4, NUM_PLANES, 34), torch.rand(4, 34) > 0.5
    allowed = torch.cat([mask, torch.ones(4, 3, dtype=torch.bool)], dim=1)
    scores = new.all_scores(state, allowed, torch.tensor([0, 5, 30, 33]), torch.tensor([0, 1, 2, 3]))
    assert scores.shape == (4, WITHOUT_CHOW)
    assert torch.allclose(scores[:, :34], old(state, mask), atol=1e-6)
    assert torch.equal(new(state, mask), old(state, mask))   # and asking only for a discard still works
    assert load_model(path).claim_head is None               # not asked for: exactly as saved
    with pytest.raises(ValueError):
        old.all_scores(state, allowed, torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
    full = build_model("suitgrid", NUM_PLANES, value_head=True, claim_head=True)
    assert sum(p.numel() for p in full.parameters()) < 2_000_000


def test_claim_scores_depend_on_the_tile_and_the_giver_and_illegal_choices_are_masked():
    model = tiny_network(claim_head=True)
    state = torch.rand(1, NUM_PLANES, 34).expand(4, -1, -1)
    allowed = torch.zeros(4, WITHOUT_CHOW, dtype=torch.bool)
    allowed[:, [PASS_CHOICE, PONG_CHOICE]] = True
    scores = model.all_scores(state, allowed, torch.tensor([3, 3, 20, 3]), torch.tensor([1, 2, 1, 1]))
    claims = scores[:, PASS_CHOICE:KONG_CHOICE]
    assert not torch.allclose(claims[0], claims[1])          # another giver
    assert not torch.allclose(claims[0], claims[2])          # another tile
    assert torch.equal(claims[0], claims[3])                 # the same question: the same scores
    assert torch.softmax(scores, dim=1)[~allowed].max() < 1e-6


def test_only_suitgrid_can_have_a_claim_head():
    with pytest.raises(ValueError):
        build_model("mlp", NUM_PLANES, claim_head=True)


# ------------------------------------------------------------ the bot at the table
def test_network_bot_without_claim_head_plays_as_before(tmp_path):
    """Older networks: GreedyBot's rules for everything except the discard."""
    bot, greedy = NetworkBot(save(tmp_path / "old.pt", tiny_network())), GreedyBot()
    assert bot.claims == "greedy"
    for seed in range(6):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            expected = greedy.choose_action(view)
            if expected.kind == "discard":
                state, mask = encode(view)
                with torch.no_grad():
                    expected = Action("discard", int(bot.model(state[None].float(), mask[None]).argmax()))
            action = bot.choose_action(view)
            assert action == expected
            game.apply(view.seat, action)
    assert bot.discards > 100


@pytest.mark.parametrize("choice", [PASS_CHOICE, PONG_CHOICE, KONG_CHOICE])
def test_network_bot_follows_its_claim_head(tmp_path, choice):
    path = save(tmp_path / "m.pt", always(tiny_network(claim_head=True), choice))
    bot, asked = NetworkBot(path), 0
    assert (bot.claims, bot.chows) == ("network", "never")
    assert isinstance(NetworkBot(path, claims="greedy").rules.claims, GreedyBot)
    for seed in range(8):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = bot.choose_action(view)
            assert action in view.legal
            if fixed_move(view) is None and questions(view)[0].is_claim():
                asked += 1
                wanted = {PASS_CHOICE: ("pass", "discard"), PONG_CHOICE: ("pong", "discard", "kong"),
                          KONG_CHOICE: ("kong", "exposed_kong", "pong", "pass")}[choice]
                assert action.kind in wanted
                if choice == PONG_CHOICE and view.phase == "claim":
                    assert action == PONG
                if choice == KONG_CHOICE and TABLE_KONG in view.legal:
                    assert action == TABLE_KONG
            game.apply(view.seat, action)
    assert asked > 0


def test_evaluate_can_swap_the_claim_rule(tmp_path):
    """net:FILE uses the network's own claims, net-greedy:FILE the same discards with the fixed rule."""
    never = save(tmp_path / "never.pt", always(tiny_network(claim_head=True), PASS_CHOICE), claim_rule="balanced")
    same = evaluate("net:" + never, "net:" + never, deals=2)
    assert same["chips"] == (0.0, 0.0, 0.0)
    kinds = [make_bot(f"{name}:{never}", None).claims for name in ("net", "net-greedy", "net-balanced", "net-rule")]
    assert kinds == ["network", "greedy", "balanced", "balanced"]


# ------------------------------------------------------------ self-play
def play(model, deals=4, temperature=1.0, **more):
    selfplay = SelfPlay(workers=0)
    try:
        return selfplay.play(model, range(10_000_000, 10_000_000 + deals), 1, temperature, "cpu", **more)
    finally:
        selfplay.close()


def test_self_play_asks_the_network_about_claims():
    rows, chips = play(tiny_network(claim_head=True), claims="network")
    n = len(rows["actions"])
    assert (chips.sum(dim=1) == 0).all()
    assert rows["masks"].shape == (n, WITHOUT_CHOW)                                # nobody is asked about chows
    assert rows["masks"][torch.arange(n), rows["actions"]].all()                   # only allowed answers
    ask = rows["rule"] >= 0
    assert 0 < ask.sum() < n and torch.equal(ask, rows["masks"][:, PASS_CHOICE])    # both kinds of question
    assert (rows["actions"][ask] >= PASS_CHOICE).all() and (rows["actions"][~ask] < 34).all()
    # In a pong question the tile is really there: thrown by the giver, with 2 or more in my hand.
    states = unpack_states(rows["states"])
    for i in torch.nonzero(ask)[:, 0].tolist():
        if rows["giver"][i] > 0:
            assert states[i, 40, rows["tile"][i]] == 1 and states[i, 1, rows["tile"][i]] == 1
            assert states[i, 4 + 4 * rows["giver"][i], rows["tile"][i]] == 1


def test_self_play_with_the_rule_is_the_same_game_as_before():
    """claims="rule" only adds rows: with almost no randomness (temperature near 0) the hands, the
    discards and the chips are the same as in plain self-play."""
    model = tiny_network(value_head=True)
    plain, chips = play(model, temperature=1e-6)
    ruled, chips2 = play(model, temperature=1e-6, claims="rule")
    ask = ruled["rule"] >= 0
    assert torch.equal(chips, chips2) and ask.any()
    assert torch.equal(ruled["actions"][ask], ruled["rule"][ask])
    for game in range(4):
        a, b = plain["game"] == game, (ruled["game"] == game) & ~ask
        assert plain["actions"][a].tolist() == ruled["actions"][b].tolist()
        assert torch.equal(plain["states"][a], ruled["states"][b])
    assert "tile" not in plain and plain["masks"].shape[1] == 34


def test_surprise_answers_are_played_but_the_rule_is_still_noted():
    rows, _ = play(tiny_network(), deals=8, claims="rule", surprise=1.0)
    ask = rows["rule"] >= 0
    assert (rows["actions"][ask] != rows["rule"][ask]).any()
    assert rows["masks"][ask].gather(1, rows["rule"][ask][:, None]).all()


def test_the_rules_answers_can_be_left_out_in_most_hands():
    """rule_every only changes what the rows say about the fixed rule. The hands, questions and answers stay the same."""
    model, results = tiny_network(claim_head=True), []
    for every in (1, 3):
        torch.manual_seed(0)                                                       # the same dice
        results.append(play(model, claims="network", claim_rule="balanced", rule_every=every))
    (full, chips), (some, same_chips) = results
    assert torch.equal(chips, same_chips)
    assert all(torch.equal(full[name], some[name]) for name in full if name != "rule")
    has_rule = full["game"] % 3 == 0                                               # hands 0 and 3 of the four
    assert torch.equal(some["rule"], torch.where(has_rule, full["rule"], -1))
    assert (some["rule"] >= 0).any() and ((full["rule"] >= 0) & ~has_rule).any()
    with pytest.raises(ValueError):                                                # to copy the rule, all its answers are needed
        play(model, claims="rule", rule_every=3)


@pytest.mark.parametrize("heads", [{}, {"claim_head": True}])
def test_training_games_match_games_at_the_table(tmp_path, heads):
    """Self-play with almost no randomness must play the same hands as 4 NetworkBots at the table:
    the network is asked the same questions and its answers are carried out the same way."""
    model = tiny_network(**heads)
    path = save(tmp_path / "m.pt", model)
    _, chips = play(model, deals=6, temperature=1e-6, claims="network" if heads else None)
    bots = [NetworkBot(path) for _ in range(4)]
    for i in range(6):
        game = Game(**deal_setup(10_000_000 + i))
        while not game.is_over():
            seat = game.to_act()
            game.apply(seat, bots[seat].choose_action(view_for(game, seat)))
        assert chips[i].tolist() == game.result.deltas


def test_rows_never_show_hidden_information():
    """Swapping hidden tiles between two opponents changes neither the question nor the scores."""
    model = tiny_network(claim_head=True)
    compared = 0
    for seed in range(60):
        game = Game(seed=seed)
        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            if fixed_move(view) is None and questions(view)[0].is_claim():
                a, b = [game.players[(seat + k) % 4] for k in (1, 2)]
                give, take = [next(t for t in range(34) if p.hand[t] > 0 and q.hand[t] == 0)
                              for p, q in ((a, b), (b, a))]
                a.hand[give] -= 1; a.hand[take] += 1; b.hand[take] -= 1; b.hand[give] += 1
                other = view_for(game, seat)
                assert questions(other) == questions(view) and torch.equal(encode(other)[0], encode(view)[0])
                compared += 1
                break                                        # the hands were changed: on to the next game
            game.apply(seat, GreedyBot().choose_action(view))
    assert compared > 10
    assert model.claim_head[0].in_features == 16 + 16 + 256 + 4     # what it looks at: see SuitGridResNet


def test_choice_scores_uses_the_right_question():
    """Rows with and without pong/kong columns both give one score per choice in the mask."""
    model = tiny_network(claim_head=True)
    rows, _ = play(model, deals=2, claims="network")
    with torch.no_grad():
        assert choice_scores(model, rows).shape == rows["masks"].shape
        discards = {"states": rows["states"], "masks": rows["masks"][:, :34]}
        assert choice_scores(model, discards).shape == (len(rows["masks"]), 34)
