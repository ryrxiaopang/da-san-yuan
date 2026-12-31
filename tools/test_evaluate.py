"""Tests for the duplicate evaluation.   Run:  python -m pytest tools -q"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.evaluate import baseline_names, evaluate  # noqa: E402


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


def test_mixed_table_plays_three_different_bots():
    assert baseline_names("greedy") == ["greedy"] * 3
    assert baseline_names("greedy,hightai,defensive") == ["greedy", "hightai", "defensive"]
    with pytest.raises(ValueError):
        baseline_names("greedy,hightai")
    s = evaluate("balanced", "greedy,hightai,defensive", deals=2)
    assert s == evaluate("balanced", "greedy,hightai,defensive", deals=2)


def test_strangers_are_other_players_in_every_deal():
    assert baseline_names("strangers", deal=1) != baseline_names("strangers", deal=2)
    s = evaluate("balanced", "strangers", deals=3)
    assert s == evaluate("balanced", "strangers", deals=3)
    assert evaluate("guest_100", "guest_100", deals=3)["chips"] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        evaluate("balanced", "strange", deals=1)


def test_net_file_as_baseline_loads_that_file(tmp_path):
    """"net:FILE" must load FILE, not --model. The same network everywhere must score exactly 0."""
    import torch
    from ml.model import build_model
    path = str(tmp_path / "tiny.pt")
    torch.save({"num_planes": 49, "model_type": "mlp", "state_dict": build_model("mlp", 49).state_dict()}, path)
    s = evaluate("net:" + path, "net:" + path, deals=2, model_path="no_such_file.pt")
    assert s["chips"] == (0.0, 0.0, 0.0)
