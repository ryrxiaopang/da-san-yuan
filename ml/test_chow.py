"""Tests for chows: the questions about them (ml/decisions.py), the chow head, and self-play with it.

Run:  python -m pytest ml/test_chow.py -q

Self-play runs inside the test process here (SelfPlay(workers=0)), so these tests need little memory."""

import pytest
import torch

from bots.greedy_bot import GreedyBot
from bots.network_bot import NetworkBot
from bots.plan_bot import BalancedBot, BalancedChowBot
from bots.test_bots import make_view, tile
from engine.game import PASS, WIN, Action, Game
from engine.tiles import NUM_TILE_TYPES
from engine.view import view_for
from ml.decisions import (FIRST_CHOW, KONG_CHOICE, NUM_CHOICES, PASS_CHOICE, PONG, PONG_CHOICE, WITHOUT_CHOW,
                          FixedRules, can_chow, chow_choice, fixed_move, move, questions, rule_choice)
from ml.encode import NUM_PLANES
from ml.model import build_model, load_model
from ml.packed import unpack_states
from ml.test_decisions import TINY, choices, save, tiny_network
from ml.train_reinforce import SelfPlay
from tools.evaluate import deal_setup, evaluate, make_bot

LOW, MIDDLE, HIGH = FIRST_CHOW, FIRST_CHOW + 1, FIRST_CHOW + 2      # what the offered tile is in the run


def network(**heads):
    return tiny_network(claim_head=True, chow_head=True, **heads)


def save_with_chows(path, model, **more):
    return save(path, model, chow_head=model.chow_head is not None, **more)


def likes_chows(model, how_much):
    """Set the chow head to one fixed answer: every chow is `how_much` better (or worse) than passing."""
    with torch.no_grad():
        for weight in model.chow_head.parameters():
            weight.zero_()
        model.chow_head[-1].bias[:] = how_much
    return model


def chow_view(hand, offer, lows, more=()):
    view = make_view(hand, [Action("chow", tile(low)) for low in lows] + [*more, PASS], phase="claim", offer=tile(offer))
    view.offer_from = 3                                                # only the player before me can feed me a chow
    return view


# ------------------------------------------------------------ the questions
def test_a_chow_is_one_question_with_up_to_three_runs():
    view = chow_view("3467s 11m", "5s", ["3s", "4s", "5s"])            # 34-5, 4-5-6 and 5-67
    assert fixed_move(view) == PASS                                    # a player that never chows isn't asked
    assert fixed_move(view, chow=True) is None
    [question] = questions(view, chow=True)
    assert question.is_claim() and question.can_chow() and (question.tile, question.giver) == (tile("5s"), 3)
    assert choices(question) == [PASS_CHOICE, LOW, MIDDLE, HIGH]
    assert move(view, question, PASS_CHOICE) == PASS
    assert move(view, question, LOW) == Action("chow", tile("5s"))     # 5-6-7
    assert move(view, question, MIDDLE) == Action("chow", tile("4s"))  # 4-5-6
    assert move(view, question, HIGH) == Action("chow", tile("3s"))    # 3-4-5
    assert all(chow_choice(move(view, question, c), tile("5s")) == c for c in (LOW, MIDDLE, HIGH))


def test_pong_and_chow_of_one_tile_are_one_question():
    view = chow_view("4556s 11m", "5s", ["4s"], more=[PONG])
    [question] = questions(view, chow=True)
    assert choices(question) == [PASS_CHOICE, PONG_CHOICE, MIDDLE]
    assert move(view, question, PONG_CHOICE) == PONG
    [question] = questions(view)                                       # never chows: the old question
    assert choices(question) == [PASS_CHOICE, PONG_CHOICE] and not question.can_chow()


def test_a_win_is_still_never_a_question():
    assert fixed_move(chow_view("23s", "4s", ["2s"], more=[WIN]), chow=True) == WIN


def test_fixed_rules_ask_the_pong_rule_first():
    class Always:
        def __init__(self, kind):
            self.kind = kind

        def choose_action(self, view):
            return next((a for a in view.legal if a.kind == self.kind), PASS)

    both, only_chow = chow_view("4556s 11m", "5s", ["4s"], more=[PONG]), chow_view("46s 11m", "5s", ["4s"])
    for claims, chows, first, second in ((Always("pong"), Always("chow"), PONG_CHOICE, MIDDLE),
                                         (Always("pong"), None, PONG_CHOICE, PASS_CHOICE),
                                         (None, Always("chow"), MIDDLE, MIDDLE), (None, None, PASS_CHOICE, PASS_CHOICE)):
        rules = FixedRules(claims, chows)
        for view, answer in ((both, first), (only_chow, second)):
            assert rule_choice(rules, view, questions(view, chow=True)[0]) == answer
        # Asked without the chows, it doesn't chow.
        assert rule_choice(rules, both, questions(both)[0]) == (PONG_CHOICE if claims else PASS_CHOICE)


def test_answering_like_the_chow_bot_is_playing_like_it():
    """Whole games: ask the questions one by one and let BalancedChowBot answer them, directly or as pong rule +
    chow rule. Both must give exactly the moves the bot makes by itself."""
    bot, rules, chows = BalancedChowBot(), FixedRules(BalancedBot(), BalancedChowBot()), 0
    for seed in range(8):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            expected, action = bot.choose_action(view), fixed_move(view, chow=True)
            for question in questions(view, chow=True) if action is None else []:
                if question.is_claim():
                    assert rule_choice(rules, view, question) == rule_choice(bot, view, question)
                    action = move(view, question, rule_choice(bot, view, question))
                else:
                    action = move(view, question, bot.choose_discard(view))
                if action is not None:
                    break
            assert action == expected
            chows += action.kind == "chow"
            game.apply(view.seat, action)
    assert chows > 0


# ------------------------------------------------------------ the chow head
def test_adding_a_chow_head_changes_nothing_else(tmp_path):
    path = save(tmp_path / "old.pt", tiny_network(value_head=True, claim_head=True))
    old, new = load_model(path), load_model(path, chow_head=True)      # an older network gets a fresh chow head
    assert old.chow_head is None and old.chow_rule == "never"
    state, tiles, givers = torch.rand(4, NUM_PLANES, 34), torch.tensor([0, 5, 30, 33]), torch.tensor([0, 1, 2, 3])
    allowed = torch.rand(4, NUM_CHOICES) > 0.3
    scores = new.all_scores(state, allowed, tiles, givers)
    before = old.all_scores(state, allowed[:, :WITHOUT_CHOW], tiles, givers)
    assert scores.shape == (4, NUM_CHOICES) and torch.equal(scores[:, :WITHOUT_CHOW], before)
    assert torch.equal(new.all_scores(state, allowed[:, :WITHOUT_CHOW], tiles, givers), before)
    assert torch.softmax(scores, dim=1)[~allowed].max() < 1e-6
    with pytest.raises(ValueError):
        old.all_scores(state, allowed, tiles, givers)                  # no chow head: can't be asked about chows
    with pytest.raises(ValueError):
        build_model("suitgrid", NUM_PLANES, chow_head=True)            # it scores a chow against passing


def test_the_chow_head_says_how_much_better_than_passing():
    model = likes_chows(network(), 2.0)
    everything = torch.ones(3, NUM_CHOICES, dtype=torch.bool)
    scores = model.all_scores(torch.rand(3, NUM_PLANES, 34), everything, torch.tensor([1, 2, 3]), torch.tensor([3, 3, 3]))
    assert torch.allclose(scores[:, FIRST_CHOW:] - scores[:, PASS_CHOICE:PASS_CHOICE + 1], torch.full((3, 3), 2.0))


def test_the_chow_head_looks_at_the_three_tiles_of_each_run():
    """With a body that only copies the first input line, a head that adds up its inputs shows which tiles it got."""
    model = build_model("suitgrid", NUM_PLANES, claim_head=True, chow_head=True, channels=16, blocks=0,
                        table_summary=False).eval()
    with torch.no_grad():
        model.stem.weight.zero_()
        model.stem.bias.zero_()
        model.stem.weight[0, 0, 0, 1] = 1.0
        for weight in model.chow_head.parameters():
            weight.zero_()
        for tile_of_run, factor in enumerate((1.0, 10.0, 100.0)):      # lowest x 1, middle x 10, highest x 100
            model.chow_head[0].weight[0, 16 * tile_of_run] = factor
        model.chow_head[2].weight[0, 0] = model.chow_head[4].weight[0, 0] = 1.0
    state = torch.zeros(1, NUM_PLANES, 34)
    state[0, 0, :9] = torch.arange(1.0, 10.0)                          # 1m = 1, 2m = 2, ... 9m = 9
    everything = torch.ones(1, NUM_CHOICES, dtype=torch.bool)
    scores = model.all_scores(state, everything, torch.tensor([tile("5m")]), torch.tensor([3]))[0]
    better = scores[FIRST_CHOW:] - scores[PASS_CHOICE]
    assert torch.allclose(better, torch.tensor([5 + 60 + 700.0, 4 + 50 + 600.0, 3 + 40 + 500.0]))      # 567, 456, 345


def test_all_heads_together_stay_under_the_size_limit():
    full = build_model("suitgrid", NUM_PLANES, value_head=True, claim_head=True, chow_head=True)
    assert sum(p.numel() for p in full.parameters()) < 2_000_000


# ------------------------------------------------------------ the bot at the table
def play_table(bots, seeds):
    """Whole games. Returns (actions, how often somebody could have chowed)."""
    actions, chances = [], 0
    for seed in seeds:
        game = Game(seed=seed)
        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            chances += can_chow(view)
            actions.append(bots[seat].choose_action(view))
            game.apply(seat, actions[-1])
    return actions, chances


def test_network_bot_follows_its_chow_head(tmp_path):
    keen = save_with_chows(tmp_path / "keen.pt", likes_chows(network(), 1000.0), chow_rule="balanced")
    shy = save_with_chows(tmp_path / "shy.pt", likes_chows(network(), -1000.0))
    bot = NetworkBot(keen)
    assert (bot.claims, bot.chows) == ("network", "network")
    for seed in range(4):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = bot.choose_action(view)
            assert action in view.legal
            if can_chow(view) and WIN not in view.legal:
                assert action.kind == "chow"
            game.apply(view.seat, action)
    never, chances = play_table([NetworkBot(shy)] * 4, range(4))
    assert chances > 10 and all(a.kind != "chow" for a in never)
    # Told never to chow, the keen one plays exactly like the shy one: only their chow heads differ.
    assert play_table([NetworkBot(keen, chows="never")] * 4, range(4))[0] == never


def test_who_decides_the_chows(tmp_path):
    """The names of tools/evaluate.py, for a network with a chow head and for older ones."""
    new = save_with_chows(tmp_path / "new.pt", network(), claim_rule="greedy", chow_rule="balanced")
    ruled = save(tmp_path / "ruled.pt", tiny_network(claim_head=True), chow_rule="balanced")
    old = save(tmp_path / "old.pt", tiny_network(claim_head=True), claim_rule="balanced")

    def who(name, path):
        bot = make_bot(f"{name}:{path}", None)
        return bot.claims, bot.chows

    assert who("net", new) == ("network", "network") and who("net-nochow", new) == ("network", "never")
    assert who("net-chowrule", new) == who("net", ruled) == who("net-balancedchow", old) == ("network", "balanced")
    assert who("net-rule", new) == ("greedy", "balanced") and who("net-balanced", new) == ("balanced", "balanced")
    assert who("net", old) == who("net-chowrule", old) == ("network", "never") and who("net-rule", old) == ("balanced", "never")
    with pytest.raises(ValueError):                                    # one question can't have two deciders
        NetworkBot(new, claims="greedy", chows="network")
    # The same discards, pongs and kongs: a duplicate match shows only what the chows do.
    same = evaluate(f"net-nochow:{old}", f"net:{old}", deals=2)
    assert same["chips"][0] == 0 and same["deals_changed"] == 0
    assert evaluate("balanced_chow", "balanced", deals=2)["deals"] == 2


def test_a_fixed_chow_rule_only_speaks_when_the_network_passes(tmp_path):
    """The network's own pong comes first. If it passes, the rule decides about the chow."""
    path = save(tmp_path / "m.pt", tiny_network(claim_head=True))
    bot, plain, rule = NetworkBot(path, chows="balanced"), NetworkBot(path), BalancedChowBot()
    chows = 0
    for seed in range(8):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            action, without = bot.choose_action(view), plain.choose_action(view)
            if without != PASS or not can_chow(view):
                assert action == without
            else:
                gains = rule.chow_gains(view)
                assert (action.kind == "chow") == (max(gains.values()) > rule.chow_margin)
                chows += action.kind == "chow"
            game.apply(view.seat, action)
    assert chows > 0


# ------------------------------------------------------------ self-play
def play(model, deals=4, temperature=1.0, claims="network", **more):
    selfplay = SelfPlay(workers=0)
    try:
        return selfplay.play(model, range(10_000_000, 10_000_000 + deals), 1, temperature, "cpu", claims=claims, **more)
    finally:
        selfplay.close()


def test_self_play_asks_the_network_about_chows():
    rows, chips = play(likes_chows(network(), 0.0), chows="network", chow_rule="balanced")
    n = len(rows["actions"])
    assert (chips.sum(dim=1) == 0).all() and rows["masks"].shape == (n, NUM_CHOICES)
    assert rows["masks"][torch.arange(n), rows["actions"]].all()       # only allowed answers
    asked = rows["masks"][:, FIRST_CHOW:].any(dim=1)
    assert 0 < asked.sum() < n and (rows["actions"][asked] >= FIRST_CHOW).any() and (rows["actions"][asked] == PASS_CHOICE).any()
    assert (rows["giver"][asked] == 3).all() and (rows["rule"][asked] >= PASS_CHOICE).all()
    # The two tiles for the run are really in my hand, and the player before me threw the third.
    states = unpack_states(rows["states"])
    for i in torch.nonzero(asked)[:, 0].tolist():
        t = rows["tile"][i].item()
        assert states[i, 40, t] == 1 and states[i, 4 + 4 * 3, t] == 1 and t < 27
        for choice in range(FIRST_CHOW, NUM_CHOICES):
            if rows["masks"][i, choice]:
                low = t - (choice - FIRST_CHOW)
                assert low // 9 == (low + 2) // 9
                assert all(states[i, 0, x] == 1 for x in (low, low + 1, low + 2) if x != t)


@pytest.mark.parametrize("claims, chows", [("network", "network"), ("network", "rule"), ("network", None), (None, None)])
def test_training_games_match_games_at_the_table(tmp_path, claims, chows):
    """Self-play with almost no randomness must play the same hands as 4 NetworkBots at the table: with the network's
    own chows, and with the fixed chow rule behind the network's pongs (also when that rule is copied) or behind the
    fixed pong rule."""
    model = network() if chows == "network" else tiny_network(claim_head=True)
    path = save_with_chows(tmp_path / "m.pt", model)
    rows, chips = play(model, deals=6, temperature=1e-6, claims=claims, chows=chows, chow_rule="balanced")
    bots = [NetworkBot(path, claims=claims or "greedy", chows=chows if chows == "network" else "balanced") for _ in range(4)]
    chowed = 0
    for i in range(6):
        game = Game(**deal_setup(10_000_000 + i))
        while not game.is_over():
            seat = game.to_act()
            action = bots[seat].choose_action(view_for(game, seat))
            chowed += action.kind == "chow"
            game.apply(seat, action)
        assert chips[i].tolist() == game.result.deltas
    assert chowed > 0
    if chows is None:                                                  # the network isn't asked about chows
        assert rows["masks"].shape[1] == (WITHOUT_CHOW if claims else NUM_TILE_TYPES)
    if chows == "rule":                                                # the answer to copy is the one that was played
        ask = rows["rule"] >= 0
        assert torch.equal(rows["actions"][ask], rows["rule"][ask]) and (rows["rule"] >= FIRST_CHOW).any()


def test_copying_a_chow_rule_keeps_the_networks_own_pongs_first():
    """A network that always pongs, and random answers at half of the chow questions."""
    model = tiny_network(claim_head=True)
    with torch.no_grad():
        for weight in model.claim_head.parameters():
            weight.zero_()
        model.claim_head[-1].bias[PONG_CHOICE - PASS_CHOICE] = 50.0
    rows, _ = play(model, deals=12, chows="rule", chow_rule="balanced", surprise=0.5)
    ask, chow = rows["rule"] >= 0, rows["masks"][:, FIRST_CHOW:].any(dim=1)
    pong = rows["masks"][:, PONG_CHOICE]
    assert (pong & chow).any() and (rows["rule"][pong] == PONG_CHOICE).all()
    assert torch.isin(rows["rule"][chow & ~pong], torch.tensor([PASS_CHOICE, LOW, MIDDLE, HIGH])).all()
    assert (rows["actions"][chow] != rows["rule"][chow]).any()         # some surprises ...
    assert torch.equal(rows["actions"][ask & ~chow & pong], rows["rule"][ask & ~chow & pong])      # ... only there


def test_self_play_without_chow_questions_is_the_same_as_before():
    """A network with a chow head that isn't asked plays the hands of the same network without that head."""
    model = network()
    with_head, chips = play(model)
    model.chow_head = None
    without, chips2 = play(model)
    assert torch.equal(chips, chips2) and with_head["masks"].shape[1] == WITHOUT_CHOW
    assert set(with_head) == set(without)
    selfplay = SelfPlay(workers=0)
    with pytest.raises(ValueError):                                    # chows only together with its own pongs
        selfplay.play(model, range(1), 1, 1.0, "cpu", chows="network")
    selfplay.close()


def test_chow_questions_never_show_hidden_information():
    """Swapping hidden tiles between two opponents doesn't change the question or the scores."""
    model, compared = network(), 0
    for seed in range(40):
        game = Game(seed=seed)
        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            if can_chow(view) and WIN not in view.legal:
                a, b = [game.players[(seat + k) % 4] for k in (1, 2)]
                give, take = [next(t for t in range(34) if p.hand[t] > 0 and q.hand[t] == 0) for p, q in ((a, b), (b, a))]
                a.hand[give] -= 1; a.hand[take] += 1; b.hand[take] -= 1; b.hand[give] += 1
                assert view_for(game, seat) == view and questions(view, chow=True)[0].can_chow()
                compared += 1
                break                                                  # the hands were changed: on to the next game
            game.apply(seat, GreedyBot().choose_action(view))
    assert compared > 10
    assert model.chow_head[0].in_features == 3 * 16 + 16 + 256         # what it looks at: see SuitGridResNet
