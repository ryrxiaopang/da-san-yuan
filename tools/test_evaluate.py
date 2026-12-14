"""Tests for the duplicate evaluation.   Run:  python -m pytest tools -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.evaluate import evaluate  # noqa: E402


def test_greedy_against_itself_scores_exactly_zero():
    """With the same bot in every seat, the 4 rotations are the same game, and the
    4 seats' chips add up to 0, so the duplicate score must be exactly 0 with no spread."""
    s = evaluate("greedy", "greedy", deals=8)
    assert s["chips"] == (0.0, 0.0, 0.0)
    assert s["deals_changed"] == 0.0


def test_random_bot_loses_to_greedy():
    s = evaluate("random", "greedy", deals=12)
    assert s["chips"][2] < 0            # even the top of the CI is below 0


def test_same_deals_give_same_result():
    assert evaluate("random", "greedy", deals=4) == evaluate("random", "greedy", deals=4)
