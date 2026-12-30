"""Tests for playing many hands side by side (ml/tables.py) and for the matches that use it (tools/evaluate.py).

Run:  python -m pytest ml/test_tables.py -q

The main question: do we get exactly the same hands as when they are played one after another?"""

import subprocess
import sys
from collections import Counter

import pytest
import torch

import ml.tables
from bots.random_bot import RandomBot
from engine.game import Game
from engine.view import view_for
from ml.encode import NUM_PLANES
from ml.model import build_model
from ml.tables import NetSeat, Tables
from tools.evaluate import baseline_names, deal_setup, make_bot, play_match

FIRST = 7_000_000                   # practice walls


@pytest.fixture(scope="module")
def networks(tmp_path_factory):
    """Three tiny untrained networks: one that only discards, one that also decides pongs and kongs, and one that
    decides chows too. The numbers are the random seeds. Many untrained networks never take a tile, or never a kong.
    With these seeds the second one takes pongs and all three kinds of kong, and the third one pongs and chows."""
    folder, files = tmp_path_factory.mktemp("networks"), {}
    size = {"channels": 16, "blocks": 1}
    kinds = {"discards": (0, {}), "claims": (6, {"claim_head": True}), "chows": (9, {"claim_head": True, "chow_head": True})}
    for name, (seed, heads) in kinds.items():
        torch.manual_seed(seed)
        model = build_model("suitgrid", NUM_PLANES, **heads, **size)
        files[name] = str(folder / f"{name}.pt")
        torch.save({"num_planes": NUM_PLANES, "model_type": "suitgrid", "size": size, **heads, "claim_rule": "balanced",
                    "chow_rule": "balanced" if name == "chows" else "never", "state_dict": model.state_dict()},
                   files[name])
    return files


def one_by_one(bot, vs, deals):
    """The simple way to play a match: hand after hand, and a network answers one question at a time.
    Returns (results, the tested bot, how often it did what: discard, pong, chow, ...)."""
    tested, baseline = make_bot(bot, None), [make_bot(name, None) for name in baseline_names(vs)]
    results, did = {}, Counter()
    for number in range(4 * deals):
        d, seat = divmod(number, 4)
        others = iter(baseline)
        bots = [tested if s == seat else next(others) for s in range(4)]
        for player in bots:
            if isinstance(player, RandomBot):              # the same random choices in every rotation
                player.rng.seed(FIRST + d)
        game = Game(**deal_setup(FIRST + d))
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = bots[view.seat].choose_action(view)
            if view.seat == seat:
                onto_a_pong = action.kind == "kong" and any(m.kind == "pong" and m.tile == action.tile for m in view.my_melds)
                did["kong onto its own pong" if onto_a_pong else action.kind] += 1
            game.apply(view.seat, action)
        results[number] = game.result
    return results, tested, did


@pytest.mark.parametrize("bot, vs, deals, must_happen", [
    ("net:{discards}", "greedy", 3, []),                   # a network without a claim head: a fixed pong/kong rule
    # Its own pongs and kongs against the fixed rule. ("kong" = four in its hand.)
    ("net:{claims}", "net-rule:{claims}", 5, ["pong", "exposed_kong", "kong", "kong onto its own pong"]),
    ("net-greedy:{claims}", "net:{discards},random,defensive", 3, []),    # two networks at a mixed table
    ("random", "random", 3, []),
    # Its own chows too, against the fixed pong and chow rules.
    ("net:{chows}", "net-rule:{chows}", 3, ["pong", "chow"]),
    # A fixed chow rule behind its own pongs, at a table with three other ways to decide about chows.
    ("net-balancedchow:{claims}", "net-nochow:{chows},balanced_chow,net-balanced:{chows}", 4, ["pong", "chow"]),
])
def test_side_by_side_gives_the_same_hands_as_one_by_one(networks, bot, vs, deals, must_happen):
    bot, vs = bot.format(**networks), vs.format(**networks)
    expected, tested, did = one_by_one(bot, vs, deals)
    results, agreement = play_match(bot, vs, deals, FIRST, device="cpu")
    assert results == expected
    assert not [what for what in must_happen if not did[what]]        # otherwise the comparison above says nothing about it
    if bot != "random":
        assert 0 < agreement[1] < tested.discards          # only compared with GreedyBot in one of the 4 seats


def test_more_workers_or_fewer_tables_change_nothing(networks, monkeypatch):
    match = {"bot": "net:" + networks["claims"], "vs": "net:" + networks["discards"], "deals": 5, "first_deal": FIRST}
    expected = play_match(**match, device="cpu")
    assert play_match(**match, device="cpu", workers=2) == expected
    monkeypatch.setattr(ml.tables, "SIDE_BY_SIDE", 3)      # now a new hand starts whenever one is over
    assert play_match(**match, device="cpu") == expected


def test_a_network_against_itself_scores_zero(networks):
    results, _ = play_match("net:" + networks["claims"], "net:" + networks["claims"], 3, FIRST, device="cpu")
    for d in range(3):                                     # the 4 plays of a deal are the same game
        assert results[4 * d] == results[4 * d + 1] == results[4 * d + 2] == results[4 * d + 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a graphics card")
def test_the_graphics_card_plays_the_same_hands(networks):
    """Not always every hand: the graphics card rounds a little differently, so when two answers score almost
    exactly the same, it can pick the other one."""
    match = {"bot": "net:" + networks["claims"], "vs": "net:" + networks["discards"], "deals": 50, "first_deal": FIRST}
    on_cpu, _ = play_match(**match, device="cpu")
    on_card, _ = play_match(**match, device="cuda", workers=4)
    assert sum(on_cpu[number] == on_card[number] for number in on_cpu) >= 196      # of 200


def test_the_workers_do_not_load_pytorch():
    """It would cost about 0.5 GB of memory per worker."""
    code = "import sys, ml.tables; print('torch' in sys.modules, 'numpy' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.split() == ["False", "False"]


@pytest.mark.parametrize("workers", [0, 1])
def test_a_mistake_in_a_worker_is_reported(workers):
    """Otherwise the main process would wait forever."""
    tables = Tables(workers)
    try:
        with pytest.raises(RuntimeError, match="no such bot"):
            tables.play([(0, deal_setup(FIRST), ["greedy", "greedy", "greedy", "no such bot"])], None)
    finally:
        tables.close()


def test_a_dead_worker_is_noticed():
    tables = Tables(1)
    tables.workers[0][1].terminate()
    with pytest.raises((RuntimeError, EOFError, OSError)):
        tables.play([(0, deal_setup(FIRST), [NetSeat()] * 4)], lambda batch: [0])
    tables.close()
