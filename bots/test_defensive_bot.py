"""
Tests for DefensiveBot.

Run:  python -m pytest bots -q
"""

from bots.defensive_bot import DefensiveBot
from bots.greedy_bot import GreedyBot
from bots.test_bots import discards_for, make_view, play, tile
from engine.game import PASS, WIN, Action
from engine.tiles import parse_tiles


def table_view(hand, wall_left, melds="", their_discards=""):
    """My turn, with the opposite player showing these melds and discards."""
    view = make_view(hand, discards_for(hand))
    view.wall_left = wall_left
    view.melds[2] = parse_tiles(melds)
    view.discards[2] = parse_tiles(their_discards)
    return view


FAR = "1479m 258p 369s E S W Rd"            # nowhere near winning


def test_plays_like_greedy_when_nobody_looks_close():
    view = table_view(FAR, wall_left=80, melds="222p")
    assert DefensiveBot().dangerous_opponents(view) == []
    assert DefensiveBot().choose_action(view) == GreedyBot().choose_action(view)


def test_spots_a_dangerous_opponent():
    bot = DefensiveBot()
    assert bot.dangerous_opponents(table_view(FAR, 80, "222p 333s 444m")) == [2]       # three sets
    assert bot.dangerous_opponents(table_view(FAR, 80, "222p 333s")) == []             # two sets, early
    assert bot.dangerous_opponents(table_view(FAR, 60, "222p 333s")) == [2]            # two sets, later
    assert bot.dangerous_opponents(table_view(FAR, 15)) == [1, 2, 3]                   # nearly out of tiles


def test_counts_sets_with_kongs():
    count = DefensiveBot._sets_on_table
    assert count(parse_tiles("2222p 333s")) == 2
    assert count(parse_tiles("2222p 3333s 444m")) == 3
    assert count(parse_tiles("234p 345p")) == 2                                        # overlapping runs
    assert count([]) == 0


def test_gives_up_a_bad_hand_and_throws_what_they_threw():
    view = table_view(FAR, 60, "222p 333s 444m", their_discards="5p")
    assert DefensiveBot().choose_action(view) == Action("discard", tile("5p"))


def test_keeps_going_when_ready():
    hand = "123m 456p 789s 23s 99m 5p"
    view = table_view(hand, 60, "222p 333s 444m", their_discards="9m")
    assert DefensiveBot().choose_action(view) == GreedyBot().choose_action(view) == Action("discard", tile("5p"))


def test_always_wins_but_does_not_claim_when_giving_up():
    view = make_view("E E 147m 258p 369s Rd", [Action("pong"), PASS], phase="claim", offer=tile("E"))
    assert DefensiveBot().choose_action(view) == Action("pong")          # calm table: like GreedyBot
    view.melds[2] = parse_tiles("222p 333s 444m")
    assert DefensiveBot().choose_action(view) == PASS
    view.legal = [WIN, PASS]
    assert DefensiveBot().choose_action(view) == WIN


def test_throws_the_winning_tile_less_often_than_greedy():
    results = play([DefensiveBot(), GreedyBot(), DefensiveBot(), GreedyBot()], hands=200, seed=900)
    defensive = sum(r.discarder in (0, 2) for r in results)
    greedy = sum(r.discarder in (1, 3) for r in results)
    assert defensive < greedy
