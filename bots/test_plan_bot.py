"""
Tests for HighTaiBot and BalancedBot.

Run:  python -m pytest bots -q
"""

import random

from bots.greedy_bot import GreedyBot
from bots.plan_bot import (
    BalancedBot, BalancedDiscardBot, HighTaiBot, closer_to_plan, flush_distance, pongs_distance, runs_distance,
    win_tai,
)
from bots.test_bots import discards_for, make_view, play, tile
from engine.game import PASS, WIN, Action, Game
from engine.scoring import Meld
from engine.shanten import orphans_shanten, shanten
from engine.tiles import counts_of, parse_tiles, suit
from engine.view import view_for


def counts(text):
    return tuple(counts_of(parse_tiles(text)))


# ------------------------------------------------------------ distance to each plan
def test_flush_distance_only_counts_tiles_that_fit():
    ready = counts("123m 456m 789m 11m E E")                 # ready for a half flush, no other suit
    assert flush_distance(ready, 0, 0, True) == 0
    assert flush_distance(ready, 0, 0, False) == 1           # full flush: the East pair has to go
    mixed = counts("123m 456m 789m 11m 45p")                 # ready in general ...
    assert shanten(mixed, 0) == 0
    assert flush_distance(mixed, 0, 0, True) == 1            # ... but 45p doesn't fit a flush


def test_pongs_distance():
    assert pongs_distance(counts("111m 222p 333s E E Rd Rd"), 0) == 0     # two pairs: ready
    assert pongs_distance(counts("111m 222p 333s E E E Rd"), 0) == 0
    assert pongs_distance(counts("11m 22p 33s E E Rd Rd 123m"), 0) >= 2
    assert pongs_distance(counts("E E Rd Rd"), 3) == 0


def test_runs_distance():
    plain = (31, 32, 33, 27)
    assert runs_distance(counts("123m 456p 789s 23s 99m"), plain) == 0
    assert runs_distance(counts("123m 456p 789s 23s N N"), plain) == 0            # a plain wind pair is fine
    assert runs_distance(counts("123m 456p 789s 23s Rd Rd"), plain) == 1          # a dragon pair isn't
    assert runs_distance(counts("111m 456p 789s 23s 99m"), plain) >= 1            # a pong isn't a run


def test_special_plans_are_never_closer_than_any_hand():
    """A plan only adds conditions, so it can't be nearer than plain shanten."""
    rng = random.Random(0)
    wall = [t for t in range(34) for _ in range(4)]
    for _ in range(300):
        c = tuple(counts_of(rng.sample(wall, 13)))
        base = shanten(c, 0)
        assert pongs_distance(c, 0) >= base
        assert runs_distance(c, (27, 31, 32, 33)) >= base
        for s in range(3):
            assert flush_distance(c, 0, s, False) >= flush_distance(c, 0, s, True) >= base


# ------------------------------------------------------------ which tiles help? (the short cuts must be exact)
def tiles_that_help(counts, helps):
    """The slow way: add every tile in turn (there is no fifth copy) and see whether it helps."""
    counts, found = list(counts), []
    for t in range(34):
        if counts[t] < 4:
            counts[t] += 1
            if helps(tuple(counts)):
                found.append(t)
            counts[t] -= 1
    return found


def test_closer_to_plan_finds_the_same_tiles_as_trying_them_all():
    rng = random.Random(1)
    wall = [t for t in range(34) for _ in range(4)]
    one_suit = [t for t in wall if t < 9 or t >= 27]          # hands that are close to a flush
    valued = (27, 31, 32, 33)
    for i in range(150):
        n = i % 4                                             # melds on the table
        c = tuple(counts_of(rng.sample(one_suit if i % 3 == 0 else wall, 13 - 3 * n)))
        distances = {"any hand": lambda c: shanten(c, n), "all pongs": lambda c: pongs_distance(c, n),
                     "half flush 0": lambda c: flush_distance(c, n, 0, True),
                     "full flush 2": lambda c: flush_distance(c, n, 2, False)}
        if n == 0:                                            # these two need a closed hand
            distances.update({"ping hu": lambda c: runs_distance(c, valued), "thirteen orphans": orphans_shanten})
        for name, distance in distances.items():
            now = distance(c)
            assert sorted(closer_to_plan(name, c, n, valued)) == tiles_that_help(c, lambda c: distance(c) < now)


def test_better_draws_finds_the_same_tiles_as_trying_them_all():
    for bot in (BalancedBot(), HighTaiBot()):
        some = 0
        for seed in range(3):
            game = Game(seed=seed)
            while not game.is_over():
                view = view_for(game, game.to_act())
                if view.phase == "turn":
                    for thrown in {bot.choose_discard(view), min(view.hand)}:
                        c, melds = counts_of(view.hand), view.my_melds
                        c[thrown] -= 1
                        now = bot.best_value(c, melds, view)
                        slow = tiles_that_help(c, lambda c: bot.best_value(c, melds, view) > now)
                        assert sorted(bot._better_draws(c, melds, view)) == slow
                        some += len(slow) > 0
                game.apply(view.seat, bot.choose_action(view))
        assert some > 50


# ------------------------------------------------------------ playstyle: one decision each
def test_high_tai_keeps_the_flush_where_greedy_keeps_the_speed():
    # Eleven characters plus 45p and 8s. GreedyBot breaks up the characters because 45p is
    # faster; HighTaiBot throws a tile that doesn't fit the flush.
    hand = "123m 45m 678m 99m 2m 45p 8s"
    view = make_view(hand, discards_for(hand))
    assert suit(GreedyBot().choose_action(view).tile) == 0
    assert suit(HighTaiBot().choose_action(view).tile) != 0


def test_high_tai_passes_small_wins_early_and_takes_them_late():
    hand = "456p 789s 23s 99m"
    melds = [Meld("pong", 31)]                               # a Red pong: 1 tai
    view = make_view(hand, [WIN, PASS], phase="claim", melds=melds, offer=tile("1s"))
    assert win_tai(view) == 1
    assert HighTaiBot().choose_action(view) == PASS          # 80 tiles left
    assert BalancedBot().choose_action(view) == WIN
    view.wall_left = 30
    assert HighTaiBot().choose_action(view) == WIN


def test_high_tai_takes_big_wins_at_once():
    view = make_view("123m 456m 789m 23m 99m", [WIN, PASS], phase="claim", offer=tile("1m"))
    assert win_tai(view) == 5                                # full flush
    assert HighTaiBot().choose_action(view) == WIN


def test_balanced_discard_bot_mixes_the_two_rule_sets():
    """Its discards are BalancedBot's; every other move is GreedyBot's."""
    bot, balanced, greedy = BalancedDiscardBot(), BalancedBot(), GreedyBot()
    checked = {"discard": 0, "other": 0}
    for seed in range(5):
        game = Game(seed=seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            action, rule = bot.choose_action(view), greedy.choose_action(view)
            if rule.kind == "discard":
                assert action == Action("discard", balanced.choose_discard(view))
                checked["discard"] += 1
            else:
                assert action == rule
                checked["other"] += 1
            game.apply(view.seat, action)
    assert min(checked.values()) > 0


# ------------------------------------------------------------ whole hands
def test_bots_only_play_legal_moves_and_are_predictable():
    for bot in (BalancedBot, HighTaiBot):
        first = play([bot() for _ in range(4)], hands=4)     # play() checks every move is legal
        assert first == play([bot() for _ in range(4)], hands=4)


def test_high_tai_wins_bigger_hands_than_greedy():
    results = play([HighTaiBot(), GreedyBot(), HighTaiBot(), GreedyBot()], hands=60, seed=50)

    def average_tai(seats):
        tai = [r.score.tai for r in results if r.winner in seats]
        return sum(tai) / len(tai)

    assert average_tai((0, 2)) > average_tai((1, 3)) + 0.5
