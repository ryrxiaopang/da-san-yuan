"""Tests for tools/explain_discards.py and the two checks, tools/check_discard_values.py and tools/check_zero_sum.py.
Run:  python -m pytest tools/test_explain_discards.py -q"""

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from engine.imagine import hidden_hand_sizes, unseen_tiles
from engine.tiles import parse_tiles
from ml.discard_values import DiscardValue
from ml import playouts
from ml.test_playouts import small_bot
from tools import check_discard_values, check_zero_sum
from tools.check_discard_values import random_position, slope
from tools.explain_discards import as_json, find_position, main_reason, show_position, table_of, why


def value(tile, **changes):
    """A DiscardValue with ordinary numbers; the tests change what they are about."""
    numbers = dict(tile=parse_tiles(tile)[0], chips=2.0, margin=0.8, gap=0.0, gap_margin=0.0, verdict="best", worlds=1000,
                   gap_won=0.0, gap_dealt_in=0.0, gap_paid=0.0, won=8.0, dealt_in=-4.0, paid=-2.0, win_rate=0.3, deal_in_rate=0.15, deal_in_now=0.01, paid_rate=0.2,
                   draw_rate=0.1, pong_rate=0.05, win_tai=2.5, shanten=1, useful=12, favourite=False)
    return DiscardValue(**{**numbers, **changes})


def test_the_reason_names_the_biggest_loss():
    best = value("N")
    fewer_wins = value("5p", gap_won=3.0, gap_dealt_in=0.5, win_rate=0.19)
    smaller_wins = value("Rd", gap_won=3.0, win_tai=1.4)
    risky = value("9m", gap_won=0.4, gap_dealt_in=5.0, deal_in_rate=0.31, deal_in_now=0.12)
    slow = value("1s", gap_paid=2.0, paid_rate=0.35)
    assert main_reason(fewer_wins, best) == "you win less often (19% of the time instead of 30%)"
    assert main_reason(smaller_wins, best) == "your wins are smaller (1.4 tai on average instead of 2.5)"
    assert main_reason(risky, best) == ("you throw someone's winning tile more often (31% of the time instead of 15%), "
                                        "12% of the time with this very tile")
    assert main_reason(slow, best) == "the others win by self-draw more often (35% of the time instead of 20%)"
    # Never "more often (15% instead of 15%)":
    assert main_reason(value("9m", gap_dealt_in=5.0), best) == "it costs more when you throw someone's winning tile"
    assert main_reason(value("1s", gap_paid=2.0), best) == "it costs more when the others win by self-draw"


def test_the_reason_says_what_happens_to_the_hand():
    fewer_wins = dict(gap_won=3.0, win_rate=0.19)
    best, ready = value("N"), value("N", shanten=0)
    assert main_reason(value("5p", shanten=2, useful=30, **fewer_wins), best).endswith(
        "After it, your hand is 2 tiles away from ready instead of 1")
    assert main_reason(value("5p", shanten=1, **fewer_wins), ready).endswith(
        "After it, your hand is 1 tile away from ready instead of ready")
    assert main_reason(value("5p", useful=8, **fewer_wins), best).endswith(
        "After it, only 8 unseen tiles help your hand instead of 12")


def test_close_calls_are_not_called_worse():
    best = value("N")
    close = why(value("E", chips=1.7, gap=0.3, gap_margin=0.6, verdict="too close to call"), best)
    worse = why(value("5p", chips=-1.0, gap=3.0, gap_margin=0.9, verdict="clearly worse", gap_won=3.0, win_rate=0.19), best)
    assert why(best, best).startswith("Best: throw N. It brings +2.0 chips on average (+/- 0.8)")
    assert close == "E is too close to call: 0.3 chips less, but that could be luck (+/- 0.6)."
    assert worse.startswith("5p is clearly worse: 3.0 chips less (+/- 0.9). The main reason: you win less often")
    small = why(value("5p", gap=0.3, gap_margin=0.1, verdict="clearly worse", gap_won=0.3, win_rate=0.28), best)
    assert small.startswith("5p is a little worse: 0.3 chips less (+/- 0.1).")
    # The quick values (worlds=0) come from a network. Its errors have nothing to do with luck.
    quick = why(value("E", chips=1.7, gap=0.3, gap_margin=2.1, verdict="too close to call", worlds=0), best)
    assert quick == "E is too close to call: 0.3 chips less, but that is smaller than the errors of the quick way (+/- 2.1)."
    assert "0.3 chips more, but" in why(value("E", gap=-0.3, gap_margin=2.1, verdict="too close to call", worlds=0), best)


def test_a_position_can_be_shown_and_saved(tmp_path):
    bot = small_bot(tmp_path)
    view = find_position(bot, deal=960, seat=2, turn=3)
    assert view.seat == 2 and view.phase == "turn"
    assert sum(event.kind == "discard" and event.seat == 2 for event in view.history) == 2      # this is the 3rd
    assert find_position(bot, deal=960, seat=2, turn=60) is None
    assert "Your hand:" in show_position(view)[0]
    values = [value("N"), value("5p", gap=1.0, gap_margin=2.0, verdict="too close to call")]
    assert len(table_of(values)) == 2 + 2 + 2                           # two header lines, two discards, two notes
    saved = json.loads(json.dumps(as_json(view, values)))
    assert saved["discards"][0]["tile"] == "N" and saved["discards"][1]["gap"] == 1.0
    assert saved["discards"][1]["why"] == why(values[1], values[0])


def test_slope():
    """Estimated gaps with noise: the slope must still show how big the true gaps really are."""
    rng = np.random.default_rng(0)
    truth = rng.normal(1, 2, size=(5000, 3))                            # 5,000 positions with 3 gaps each
    for size in (1.0, 2.0):                                             # estimates that are right / twice too big
        first, second = (size * truth + rng.normal(0, 3, size=truth.shape) for _ in range(2))
        result, margin = slope(list(zip(first, second, truth)))
        assert result == pytest.approx(1 / size, abs=0.05) and 0 < margin < 0.05


def test_every_discard_has_the_same_chance_of_being_checked(monkeypatch):
    """Every second hand has 20 discards, the others have 60. So 3 of 4 discards are from long hands, and 3 of 4 picks must be too.
    (Playing a hand and picking one of its discards would give 2 of 4: that makes the opponents look too strong.)"""
    lengths = itertools.cycle([20, 60])
    game = SimpleNamespace(players=[SimpleNamespace(hand=[])] * 4)

    def pretend_to_play(games, bot, at_discard):
        length = next(lengths)
        for turn in range(length):
            at_discard(game, SimpleNamespace(seat=0, length=length, turn=turn))

    monkeypatch.setattr(check_discard_values, "play_to_the_end", pretend_to_play)
    picked = [random_position(None, number * check_discard_values.DEALS_EACH)[0] for number in range(4000)]
    long_ones = [view.turn for view in picked if view.length == 60]
    assert len(long_ones) / len(picked) == pytest.approx(0.75, abs=0.03)
    assert np.bincount(np.array(long_ones) // 20) / len(long_ones) == pytest.approx([1 / 3] * 3, abs=0.04)


def test_a_position_to_check_is_a_real_one(tmp_path):
    bot = small_bot(tmp_path)
    view, hands, _ = random_position(bot, 960)
    again, same_hands, _ = random_position(bot, 960)
    assert view.phase == "turn" and view == again and hands == same_hands            # the same number, the same position
    # The real hands of the other three: nobody holds tiles we can see, and with 0 to 4 sets on the table they have 13 to 1 tiles.
    assert [sum(hand) for hand in hands] == hidden_hand_sizes(view)
    unseen = unseen_tiles(view)[0]
    assert all(sum(hand[tile] for hand in hands) <= unseen[tile] for tile in range(34))


def test_zero_sum_check_adds_up(tmp_path, monkeypatch):
    """Let the tool "imagine" exactly the REAL hidden tiles. Every playout then goes just like the real hand went, so every value is what
    that player really got, and the four of them add up to exactly 0 in every hand."""
    bot, real = small_bot(tmp_path, claims="network", seed=1), {}

    def play_and_peek(games, bot, at_discard=None):
        def peek(game, view):
            hands = [list(game.players[(view.seat + k) % 4].hand) for k in (1, 2, 3)]
            real[id(view)] = view, hands, game.wall[game.front:game.back]
            at_discard(game, view)

        playouts.play_to_the_end(games, bot, at_discard=at_discard and peek)

    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: False)
    monkeypatch.setattr(torch, "set_num_threads", lambda number: None)
    monkeypatch.setattr(check_zero_sum, "BLOCK", 16)
    monkeypatch.setattr(check_zero_sum, "load_bot", lambda name: bot)
    monkeypatch.setattr(check_zero_sum, "load_reader", lambda name: None)
    monkeypatch.setattr(check_zero_sum, "play_to_the_end", play_and_peek)
    monkeypatch.setattr(check_zero_sum, "imagine_worlds", lambda view, reader, worlds, rng: [real[id(view)][1:]] * worlds)
    lines = check_zero_sum.check_block((0, 2, "bot", "reader"))
    assert len(lines) > 3 and {players for _, players, _ in lines} <= {1, 2, 3, 4}
    assert [total for *_, total in lines] == [0] * len(lines)


def test_zero_sum_check_finds_values_that_are_too_high():
    rng = np.random.default_rng(0)
    players = rng.integers(1, 5, size=4000)                             # how many of the four numbers are estimates
    totals = 0.5 * players + rng.normal(0, 10 * np.sqrt(players))       # each of them half a chip too high, and a lot of luck
    off, margin = check_zero_sum.too_high([(7, *line) for line in zip(players, totals)])
    assert margin == pytest.approx(1.96 * 10 / np.sqrt(players.sum()), rel=0.1)
    assert off == pytest.approx(0.5, abs=1.5 * margin)
