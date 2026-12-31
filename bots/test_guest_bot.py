"""
Tests for the guests: made-up players with their own styles.

Run:  python -m pytest bots -q
"""

from bots.guest_bot import GUESTS, STRANGERS, GuestBot, three_strangers
from bots.plan_bot import BalancedBot
from bots.test_bots import discards_for, make_view, play, tile
from bots.test_defensive_bot import table_view
from engine.game import PASS, WIN, Action
from engine.tiles import parse_tiles


def guest(**style):
    """A guest without any habits, so just like BalancedBot, except for the ones that a test asks for."""
    bot = GuestBot(0)
    plain = dict(step_cost=BalancedBot.step_cost, favourite=None, chows=False, careful=None, mistakes=0, pass_wins_below=0)
    for name, value in {**plain, **style}.items():
        setattr(bot, name, value)
    return bot


def test_the_number_decides_the_style():
    styles = [(g.step_cost, g.favourite, g.love, g.chows, g.chow_margin, g.careful is None, g.mistakes, g.pass_wins_below)
              for g in (GuestBot(n) for n in (3, 3, 4))]
    assert styles[0] == styles[1] != styles[2]


def test_guests_differ_a_lot():
    guests = [GuestBot(n) for n in GUESTS]
    assert {g.favourite for g in guests} == {None, "half flush", "full flush", "all pongs", "ping hu"}
    for habit in ([g.chows for g in guests], [g.careful is None for g in guests], [g.pass_wins_below > 0 for g in guests]):
        assert set(habit) == {True, False}


def test_three_strangers_never_sat_at_the_training_table():
    for deal in range(5_000_000, 5_000_100):
        names = three_strangers(deal)
        assert names == three_strangers(deal) and len(set(names)) == 3
        assert all(int(name.removeprefix("guest_")) in STRANGERS for name in names)
    assert not set(GUESTS) & set(STRANGERS)


def test_without_habits_a_guest_plays_like_the_balanced_bot():
    views = [make_view(hand, discards_for(hand)) for hand in ("1479m 258p 369s E S W Rd", "1123m 456p 789s 23s E E")]
    for view in views:
        assert guest().choose_action(view) == BalancedBot().choose_action(view)


def test_a_flush_lover_goes_for_the_flush():
    hand = "12336789m 8p 4557s E"                          # eight tiles in characters, and six others
    view = make_view(hand, discards_for(hand))
    assert guest().choose_action(view) == Action("discard", tile("3m"))
    assert guest(favourite="full flush", love=1.5).choose_action(view) == Action("discard", tile("8p"))


def test_a_careful_guest_throws_a_safe_tile():
    view = table_view("1479m 258p 369s E S W Rd", 60, "222p 333s 444m", their_discards="5p")
    careful = next(g for g in map(GuestBot, GUESTS) if g.careful is not None and g.careful.danger_wall[3] >= 60)
    assert careful.choose_action(view) == Action("discard", tile("5p"))
    assert guest().choose_action(view) != Action("discard", tile("5p"))

    pong = make_view("E E 147m 258p 369s Rd", [Action("pong"), PASS], phase="claim", offer=tile("E"))
    pong.melds[2] = parse_tiles("222p 333s 444m")
    assert guest(careful=careful.careful).choose_action(pong) == PASS          # it gives up on its hand ...
    win = make_view("E E 11s 123m 456p 789s", [WIN, Action("pong"), PASS], phase="claim", offer=tile("E"))
    win.melds[2] = parse_tiles("222p 333s 444m")
    assert guest(careful=careful.careful).choose_action(win) == WIN            # ... but it always takes a win


def test_a_mistake_is_the_second_best_tile():
    hand = "1123m 456p 789s 23s E E"
    view = make_view(hand, discards_for(hand))
    best, slip = [guest(mistakes=share).choose_action(view).tile for share in (0, 1)]
    after = guest()._values_after_discard([view.hand.count(t) for t in range(34)], view.my_melds, view)
    assert slip != best and after[slip] == max(value for t, value in after.items() if t != best)
    lonely = make_view("5p 5p", discards_for("5p 5p"))
    assert guest(mistakes=1).choose_action(lonely) == Action("discard", tile("5p"))         # nothing else to throw


def test_guests_only_play_legal_moves_and_are_predictable():
    names = [0, 5, 11, 17]
    results = play([GuestBot(n) for n in names], hands=20, seed=40)
    assert results == play([GuestBot(n) for n in names], hands=20, seed=40)
    assert any(r.winner is not None for r in results)
