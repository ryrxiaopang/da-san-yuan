"""Tests for tools/explain_discards.py and tools/check_discard_values.py.
Run:  python -m pytest tools/test_explain_discards.py -q"""

import json

import numpy as np
import pytest

from engine.tiles import parse_tiles
from ml.discard_values import DiscardValue
from ml.test_playouts import small_bot
from tools.check_discard_values import slope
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
