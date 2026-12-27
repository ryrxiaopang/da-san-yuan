"""Tests for ml/discard_values.py.   Run:  python -m pytest ml/test_discard_values.py -q"""

import copy
import random

import numpy as np
import pytest
import torch

from bots.greedy_bot import GreedyBot
from engine.game import Action, Game
from engine.imagine import deal_unseen, imagined_game
from engine.test_imagine import position
from engine.tiles import full_set, parse_tiles
from engine.view import view_for
from ml.discard_values import (
    CLEAR, DEALT_IN, WON, WORLDS_PER_JOB, average_and_margin, clearly_worse, discard_values, play_to_the_end, rounds,
    try_discards,
)
from ml.encode import NUM_PLANES, encode_many
from ml.model import build_model
from ml.read_hands import READER_PLANES, network_scores
from ml.train_reinforce import advance


def small_network(planes=NUM_PLANES):
    torch.manual_seed(0)
    return build_model("suitgrid", planes, channels=16, blocks=1).eval()


def test_no_peeking():
    """Two games with different hidden tiles that look the same to the player must get exactly the
    same estimates. And the whole game is refused as input."""
    network, reader = small_network(), small_network(READER_PLANES)
    game, view = position(900, 24)
    other_game = imagined_game(view, *deal_unseen(view, np.random.default_rng(5)))
    assert other_game.players[(view.seat + 1) % 4].hand != game.players[(view.seat + 1) % 4].hand
    same_view = view_for(other_game, view.seat)
    assert discard_values(view, network, reader, worlds=20) == discard_values(same_view, network, reader, worlds=20)
    with pytest.raises(TypeError):
        discard_values(game, network, reader)


def test_a_playout_with_the_real_tiles_is_the_real_game():
    """Give try_discards the real hands and wall: it must end exactly like the real game does."""
    network = small_network()
    for seed, number in ((910, 5), (911, 20), (912, 33), (913, 40)):
        game, view = position(seed, number)
        hands = [list(game.players[(view.seat + k) % 4].hand) for k in (1, 2, 3)]
        world = (hands, game.wall[game.front:game.back])
        tiles = sorted(set(view.hand))
        results = try_discards(view, tiles, [world, world], network)
        assert np.array_equal(results[0], results[1])                       # nothing random in a playout
        for i, tile in enumerate(tiles):
            real, rules = copy.deepcopy(game), GreedyBot()
            real.apply(view.seat, Action("discard", tile))
            while (next_view := advance(real, rules)) is not None:
                favourite = network_scores(network, *encode_many([next_view])).argmax().item()
                real.apply(next_view.seat, Action("discard", favourite))
            assert results[0, i, 0] == real.result.deltas[view.seat]
            assert (results[0, i, 1] == WON) == (real.result.winner == view.seat)


def test_throwing_the_winning_tile_right_now():
    """The next player waits for 9m with a full flush in characters (5 tai). If I throw 9m, I pay the
    highest price on the spot. With West nothing happens right away."""
    mine = parse_tiles("9m 124688p 13579s W W")
    ready = parse_tiles("111234567888m 9m")
    others = full_set()
    for tile in mine + ready:
        others.remove(tile)
    random.Random(0).shuffle(others)
    others.sort(key=lambda tile: tile >= 34)                                # bonus tiles last, so nobody is dealt one
    game = Game(dealer=0, wall=mine + ready + others)
    view = view_for(game, 0)
    world = ([list(game.players[seat].hand) for seat in (1, 2, 3)], game.wall[game.front:game.back])
    results = try_discards(view, parse_tiles("9m W"), [world], small_network())
    chips, kind, _, right_away, _ = results[0, 0]
    assert chips == -64 and kind == DEALT_IN and right_away
    assert not results[0, 1, 3]


def test_the_parts_add_up():
    network = small_network()
    _, view = position(930, 30)
    values = discard_values(view, network, worlds=60)
    assert {v.tile for v in values} == set(view.hand)
    assert values[0].verdict == "best" and values[0].gap == 0
    assert [v.gap for v in values] == sorted(v.gap for v in values)
    assert sum(v.favourite for v in values) == 1
    for v in values:
        assert v.chips == pytest.approx(v.won + v.dealt_in + v.paid)         # true if tried in all worlds
        assert v.gap == pytest.approx(v.gap_won + v.gap_dealt_in + v.gap_paid)
        assert v.won >= 0 and v.dealt_in <= 0 and v.paid <= 0
        assert v.deal_in_now <= v.deal_in_rate
        assert 0 <= v.win_rate + v.deal_in_rate + v.paid_rate + v.draw_rate <= 1 + 1e-9
        assert v.gap == pytest.approx(values[0].chips - v.chips)


def test_same_worlds_whatever_else_is_tried():
    """A discard gets the same worlds (and so the same number) alone or together with others, and
    with one core or two."""
    network = small_network()
    _, view = position(940, 30)
    everything = {v.tile: v for v in discard_values(view, network, worlds=60)}
    pair = list(everything)[1:3]
    for workers in (1, 2):
        for v in discard_values(view, network, worlds=60, tiles=pair, workers=workers):
            assert v.chips == pytest.approx(everything[v.tile].chips) and v.margin == everything[v.tile].margin


def test_margins_are_honest():
    """Made-up results where we know the true answer. Chips look like real ones: mostly 0, sometimes
    a big win or loss. The margin must hold the true average about 95% of the time."""
    rng = np.random.default_rng(0)
    ends, chance = np.array([0, 48, 24, -16, -32]), [0.55, 0.05, 0.15, 0.2, 0.05]
    truth = (ends * chance).sum()
    inside = []
    for _ in range(2000):
        average, margin = average_and_margin(rng.choice(ends, size=200, p=chance))
        inside.append(abs(average - truth) <= margin)
    assert 0.93 < np.mean(inside) < 0.97


def test_equal_discards_are_rarely_called_clearly_worse():
    """Six discards that are really equally good: calling any of them clearly worse is a mistake.
    That may only happen now and then (less than 5% of the positions)."""
    rng = np.random.default_rng(1)
    mistakes = 0
    for _ in range(1000):
        luck = rng.normal(0, 15, size=(400, 1))                              # shared by all discards
        results = [np.column_stack([luck + rng.normal(0, 12, size=(400, 1)), np.zeros((400, 4))]) for _ in range(6)]
        best = max(results, key=lambda r: r[:, 0].mean())
        mistakes += any(clearly_worse(r, best) for r in results if r is not best)
    assert mistakes / 1000 < 0.05


def made_up_values(monkeypatch, chips, worlds):
    """discard_values() with made-up results for the first three tiles of a hand: chips(world) says what
    the three bring in this world (numbered 0, 1, 2, ...). Returns the three DiscardValues in that order."""
    _, view = position(950, 30)
    tiles = sorted(set(view.hand))[:3]

    def made_up_job(job):
        _, asked, count, (_, start) = job
        results = np.zeros((count, len(asked), 5))
        for world in range(count):
            for i, tile in enumerate(asked):
                results[world, i, 0] = chips(start + world)[tiles.index(tile)]
        return results

    monkeypatch.setattr("ml.discard_values._job", made_up_job)
    values = discard_values(view, small_network(), worlds=worlds, tiles=tiles)
    for v in values:
        assert v.verdict == "best" or (v.verdict == "clearly worse") == (v.gap > CLEAR * v.gap_margin)
        assert v.worlds == worlds or v.verdict == "clearly worse"
        assert v.chips == pytest.approx(values[0].chips - v.gap)             # also for the ones that sat out some rounds
    return sorted(values, key=lambda v: v.tile)


def luck(world):
    """Bad and good luck in turn, so it cancels out exactly."""
    return 10 if world % 2 else -10


def test_rounds():
    assert list(rounds(4000)) == [1000, 2000, 4000]
    assert list(rounds(1000)) == [250, 500, 1000]
    assert list(rounds(400)) == [200, 400] and list(rounds(60)) == [60]
    for worlds in range(1, 3000, 7):
        *earlier, last = rounds(worlds)
        assert last == worlds and all(total % WORLDS_PER_JOB == 0 for total in earlier)


def test_time_goes_to_the_close_calls(monkeypatch):
    """The third tile really costs 15 chips: that is clear after the first round, so it sits out the rest."""
    first, second, bad = made_up_values(monkeypatch, lambda world: (0, luck(world), luck(world // 2) - 15), worlds=800)
    assert first.worlds == second.worlds == 800
    assert bad.worlds == 200 and bad.verdict == "clearly worse"


def test_a_new_leader_brings_others_back(monkeypatch):
    """The first tile has a lucky start and then falls back. The third one was clearly worse than that lucky
    start, but not than the second one. So when the second one takes the lead, the third is tried again."""
    first, second, third = made_up_values(
        monkeypatch, lambda world: (2.5 if world < 200 else -30, 1 + luck(world), luck(world // 2)), worlds=800)
    assert first.verdict == "clearly worse"
    assert second.verdict == "best" and third.verdict == "too close to call" and third.worlds == 800


def test_play_to_the_end_finishes_every_hand():
    games = [Game(seed=seed, dealer=seed % 4) for seed in range(12)]
    play_to_the_end(games, small_network())
    assert all(game.is_over() and sum(game.result.deltas) == 0 for game in games)
