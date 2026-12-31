"""
Tests for engine/imagine.py: rebuilding a game from what one player can see.

Run:  python -m pytest engine/test_imagine.py -q
"""

import copy
import itertools
import random

import numpy as np

from bots.greedy_bot import GreedyBot
from engine.game import WIN, Game
from engine.imagine import Table, deal_unseen, hidden_hand_sizes, imagined_game, unseen_tiles
from engine.test_game import check_census
from engine.view import view_for


def discard_decisions(seeds, wild=0.0):
    """Play hands and stop at every discard decision: yields (game, view). The players follow
    GreedyBot, but with chance `wild` make a random legal move (so chows and odd kongs happen too)."""
    bot = GreedyBot()
    for seed in seeds:
        rng = random.Random(seed)
        game = Game(dealer=seed % 4, prevailing=(seed // 4) % 4, seed=seed)
        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            action = bot.choose_action(view)
            if action != WIN and rng.random() < wild:
                action = rng.choice(view.legal)
            if action.kind == "discard":
                yield game, view
            game.apply(seat, action)


def position(seed, number):
    """(game, view) right before discard `number` (0 = the first), in the first hand from `seed` on
    that lasts that long. The game is still at that point."""
    for seed in itertools.count(seed):
        found = next(itertools.islice(discard_decisions([seed]), number, None), None)
        if found:
            return found


def finish(game):
    bot = GreedyBot()
    while not game.is_over():
        seat = game.to_act()
        game.apply(seat, bot.choose_action(view_for(game, seat)))
    return game.result


def test_the_log_rebuilds_the_table():
    kinds = set()
    for game, view in discard_decisions(range(60), wild=0.3):
        table = Table(view.history)
        kinds |= {event.kind for event in view.history}
        assert table.wall_left == game.live_tiles() and table.turns == game.turns
        assert table.any_claim == game.any_claim
        for seat, player in enumerate(game.players):
            assert table.bonus[seat] == player.bonus and table.melds[seat] == player.melds
            assert table.draws[seat] == player.draws
            assert [(d.tile, d.claimed, d.turn) for d in table.discards[seat]] == \
                   [(d.tile, d.claimed, d.turn) for d in player.discards]
    assert kinds == {"bonus", "deal", "draw", "discard", "pong", "exposed_kong", "chow",
                     "concealed_kong", "added_kong"}, "this test should see every kind of event"


def test_the_table_knows_what_every_player_sees():
    """Everything in a player's view follows from the log, except their own hand."""
    for i, (game, view) in enumerate(discard_decisions(range(100, 130), wild=0.3)):
        if i % 4:
            continue
        table = Table(view.history)
        for seat in range(4):
            real = view_for(game, seat)
            real.hand, real.drawn, real.legal, real.history = [], None, [], ()
            assert table.seen_by(seat, game.dealer, view.prevailing_wind) == real


def test_with_the_true_tiles_the_rebuilt_game_ends_exactly_like_the_real_one():
    rng = random.Random(0)
    checked = 0
    for game, view in discard_decisions(range(200, 260), wild=0.1):
        if rng.random() > 0.15:
            continue
        hands = [game.players[(view.seat + k) % 4].hand for k in (1, 2, 3)]
        rebuilt = imagined_game(view, hands, game.wall[game.front:game.back])
        # The same discard in both, then the same bots play on.
        action = GreedyBot().choose_action(view)
        real = copy.deepcopy(game)
        real.apply(view.seat, action)
        rebuilt.apply(view.seat, action)
        assert finish(rebuilt) == finish(real)
        checked += 1
    assert checked > 200


def test_imagined_tiles_fit_what_the_player_sees():
    rng = np.random.default_rng(0)
    for i, (game, view) in enumerate(discard_decisions(range(300, 330), wild=0.1)):
        if i % 5:
            continue
        hands, wall = deal_unseen(view, rng)
        imagined = imagined_game(view, hands, wall)
        assert view_for(imagined, view.seat) == view                     # looks the same to me
        check_census(imagined)                                           # no tile added or lost
        for k in (1, 2, 3):                                              # right number of tiles
            seat = (view.seat + k) % 4
            assert imagined.players[seat].hand_size() == game.players[seat].hand_size()


def test_unseen_bonus_tiles_are_in_the_wall():
    for game, view in discard_decisions(range(400, 420)):
        _, bonus = unseen_tiles(view)
        assert sorted(bonus) == sorted(t for t in game.wall[game.front:game.back] if t >= 34)


def test_every_unseen_tile_is_equally_likely_in_every_hidden_place():
    """Deal one position many times: each opponent should hold each tile in proportion to how
    many copies are unseen."""
    _, view = position(500, 20)
    counts, _ = unseen_tiles(view)
    rng = np.random.default_rng(1)
    held = np.zeros((3, 34))
    times = 4000
    for _ in range(times):
        hands, _ = deal_unseen(view, rng)
        held += np.array(hands)
    for k, size in enumerate(hidden_hand_sizes(view)):
        expected = np.array(counts) * size / sum(counts)
        assert np.abs(held[k] / times - expected).max() < 0.05
