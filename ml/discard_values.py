"""
What is each discard worth, in chips? And how sure are we?

    values = discard_values(view, network, reader, worlds=1000)      # a list of DiscardValue, best first

The network gives every tile a score, but a score isn't a number of chips and doesn't explain
anything. So we find out what a discard is worth by trying it many times ("playouts"):

  1. IMAGINE  Make up everything I can't see: the three hidden hands and the wall. One made-up set
              is called a "world". The hand reader (ml/read_hands.py) makes sure the hands look
              like hands that players really have after the discards we saw.
  2. PLAY     In that world, throw tile A. The bot plays the rest of the hand for all 4 players.
              Write down my chips. Go back, throw tile B in the same world, and so on.
  3. REPEAT   Do this in many worlds, for example 1,000.
  4. AVERAGE  The average chips after throwing A is what A is worth.

So the value means: "the chips this hand brings on average if I throw this tile now and then play
on like the bot, against three players who also play like the bot".

No peeking: the only input is a PlayerView, which holds what one player may see. The real hidden
tiles never get here.

Margin of error: a hand of mahjong is mostly luck (one hand can be +96 or -64 chips), so even an
average over 1,000 worlds isn't exact. "95% margin" = if we could try endlessly many worlds, the
answer would be no further away than this in 95 out of 100 cases.

Fair comparison: every discard is tried in the SAME worlds. A lucky wall is then lucky for all of
them, so the gap between two discards is known better than each value on its own.

Saving time: first every discard is tried in a quarter of the worlds. The ones that are clearly worse
than the best one so far then sit out, the others go on to half of the worlds, and then to all of them.
So the time goes to the close calls. (If another discard takes the lead, all are looked at again.)
"""

import math
import multiprocessing
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.greedy_bot import GreedyBot                                # noqa: E402
from engine.game import Action                                       # noqa: E402
from engine.imagine import deal_unseen, imagined_game, unseen_tiles, wall_for  # noqa: E402
from engine.shanten import shanten, useful_tiles                     # noqa: E402
from engine.tiles import counts_of                                   # noqa: E402
from engine.view import PlayerView                                   # noqa: E402
from ml.encode import encode_many                                    # noqa: E402
from ml.read_hands import network_scores, read_hands                 # noqa: E402
from ml.train_reinforce import advance                               # noqa: E402

WORLDS_PER_JOB = 50      # worlds one CPU core tries in one go
FIRST_ROUND = 200        # after fewer worlds than this, no discard is called clearly worse
# "Clearly worse" = the gap is more than 1.5 times its margin. Stricter than 1, because when ten
# discards are compared, one of them easily looks bad by pure luck.
CLEAR = 1.5

# What can happen to me at the end of a hand
WON, DEALT_IN, PAID, OTHERS, NOBODY = range(5)


@dataclass
class DiscardValue:
    tile: int
    chips: float           # average chips at the end of the hand if I throw this tile
    margin: float          # margin of error of `chips` (95%)
    gap: float             # how many chips less than the best discard
    gap_margin: float      # margin of error of `gap` (95%)
    verdict: str           # "best", "too close to call" or "clearly worse"
    worlds: int            # how many worlds it was tried in (a clearly worse one sits out some)
    # Where the gap comes from: gap = gap_won + gap_dealt_in + gap_paid
    gap_won: float         # I win less often, or smaller hands
    gap_dealt_in: float    # I throw more winning tiles, or more expensive ones
    gap_paid: float        # the others win more by self-draw
    # Average chips by ending, in the worlds this discard was tried in
    won: float             # from hands I win
    dealt_in: float        # lost because I threw someone's winning tile (0 or less)
    paid: float            # lost when someone else won by self-draw (0 or less)
    # How often things happen (1.0 = always)
    win_rate: float
    deal_in_rate: float
    deal_in_now: float     # part of deal_in_rate: this very discard is someone's winning tile
    paid_rate: float
    draw_rate: float       # nobody wins the hand
    pong_rate: float       # someone pongs or kongs this discard
    win_tai: float         # average tai of the hands I win (0 if I never win)
    # The hand that is left after the discard
    shanten: int           # tiles away from ready
    useful: int            # unseen tiles that bring it closer
    favourite: bool        # the discard the bot itself would choose


# ---------------------------------------------------------------------------
# Trying the discards
# ---------------------------------------------------------------------------
def play_to_the_end(games, network):
    """Play many hands to the end, side by side, so the network can choose many discards at once.
    The network throws its favourite tile; wins, kongs and pongs follow GreedyBot's rules."""
    rules = GreedyBot()
    waiting = [(game, advance(game, rules)) for game in games]
    while waiting := [(game, view) for game, view in waiting if view is not None]:
        tiles = network_scores(network, *encode_many([view for _, view in waiting])).argmax(dim=1).tolist()
        for (game, view), tile in zip(waiting, tiles):
            game.apply(view.seat, Action("discard", tile))
        waiting = [(game, advance(game, rules)) for game, _ in waiting]


def imagine_worlds(view, reader, worlds, rng):
    """Make up the hidden tiles: a list of (three hands, wall). Without a reader: completely at random."""
    if reader is None:
        return [deal_unseen(view, rng) for _ in range(worlds)]
    return [(hands, wall_for(view, hands, rng)) for hands in read_hands(view, reader, worlds, rng)]


def what_happened(game, view):
    """How a finished hand went for the player who tried a discard in `view`:
    [chips, kind of ending, tai if I won, was that discard a winning tile, was it ponged]"""
    me, result = view.seat, game.result
    after_it = game.log[len(view.history) + 1:]                      # what the table saw after my discard
    ponged = bool(after_it) and after_it[0].kind in ("pong", "exposed_kong")
    if result.winner is None:
        kind = NOBODY
    elif result.winner == me:
        kind = WON
    elif result.discarder == me:
        kind = DEALT_IN
    else:
        kind = PAID if result.self_draw else OTHERS
    right_away = kind == DEALT_IN and not after_it
    return [result.deltas[me], kind, result.score.tai if kind == WON else 0, right_away, ponged]


def try_discards(view, tiles, worlds, network):
    """Throw every tile in every world and play on. Returns [worlds, tiles, 5], see what_happened()."""
    games = []
    for hands, wall in worlds:
        for tile in tiles:
            game = imagined_game(view, hands, wall)
            game.apply(view.seat, Action("discard", tile))
            games.append(game)
    play_to_the_end(games, network)
    return np.array([what_happened(game, view) for game in games], dtype=float).reshape(len(worlds), len(tiles), 5)


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------
_networks = {}                                                       # each worker process keeps its own copy


def _start_worker(network, reader, threads=1):
    if threads:
        torch.set_num_threads(threads)
    _networks["bot"], _networks["reader"] = network, reader


def _job(job):
    view, tiles, worlds, seed = job
    rng = np.random.default_rng(seed)
    return try_discards(view, tiles, imagine_worlds(view, _networks["reader"], worlds, rng), _networks["bot"])


def discard_values(view, network, reader=None, worlds=1000, workers=1, seed=0, tiles=None):
    """
    Estimate every discard for the player who is about to discard. Returns a list of DiscardValue,
    best first. The same input and seed always give the same answer, whatever `workers` is.
      reader   the hand reader. None = deal the hidden tiles at random (much too optimistic)
      worlds   how many sets of hidden tiles to try. 4 times as many = half the margin
      workers  CPU cores to use
      tiles    only compare these discards (default: every tile in the hand)
    """
    if not isinstance(view, PlayerView):
        raise TypeError("discard_values needs a PlayerView (what one player can see), not the whole game")
    results = {tile: np.zeros((0, 5)) for tile in tiles or sorted(set(view.hand))}     # [worlds so far, 5]
    still_in = list(results)
    _start_worker(network, reader, threads=None)
    with multiprocessing.Pool(workers, _start_worker, (network, reader)) if workers > 1 else nullcontext() as pool:
        for total in rounds(worlds):
            while behind := [tile for tile in still_in if len(results[tile]) < total]:
                # Try these discards in the worlds they have missed so far.
                first = min(len(results[tile]) for tile in behind)
                jobs = [(view, [tile for tile in behind if len(results[tile]) <= start],
                         min(WORLDS_PER_JOB, total - start), [seed, start])
                        for start in range(first, total, WORLDS_PER_JOB)]
                for job, new in zip(jobs, pool.map(_job, jobs, chunksize=1) if pool else map(_job, jobs)):
                    for i, tile in enumerate(job[1]):
                        results[tile] = np.concatenate([results[tile], new[:, i]])
                best = results[best_so_far(results)]
                still_in = [tile for tile in results if not clearly_worse(results[tile], best)]
    favourite = network_scores(network, *encode_many([view])).argmax().item()
    return summarize(view, results, favourite)


def rounds(worlds):
    """How many worlds there are in total after each round: a quarter, half, all. (Never fewer than
    FIRST_ROUND, and always whole jobs, so that all discards get exactly the same worlds.)"""
    total = max(FIRST_ROUND, worlds // 4 // WORLDS_PER_JOB * WORLDS_PER_JOB)
    while total < worlds:
        yield total
        total *= 2
    yield worlds


def best_so_far(results):
    """The discard with the highest average, among those that were tried in the most worlds."""
    most = max(len(result) for result in results.values())
    return max((tile for tile in results if len(results[tile]) == most), key=lambda tile: results[tile][:, 0].mean())


def average_and_margin(numbers):
    """The average and its 95% margin of error (1.96 standard errors)."""
    if len(numbers) < 2:
        return float(np.mean(numbers)), math.inf
    return float(numbers.mean()), float(1.96 * numbers.std(ddof=1) / math.sqrt(len(numbers)))


def gap_to_best(result, best):
    """How many chips a discard brings less than the best one, compared world by world. (A discard
    that sat out some rounds has fewer worlds, so only the worlds they share are used.)"""
    shared = len(result)
    return average_and_margin(best[:shared, 0] - result[:, 0])


def chips_by_ending(result):
    """The chips split in three columns: hands I won, winning tiles I threw, others' self-draws."""
    chips, kind = result[:, 0], result[:, 1]
    return np.stack([chips * (kind == ending) for ending in (WON, DEALT_IN, PAID)], axis=1)


def clearly_worse(result, best):
    gap, margin = gap_to_best(result, best)
    return gap > CLEAR * margin


def summarize(view, results, favourite=None):
    """results: {tile: [worlds, 5]}, see what_happened(). Returns a list of DiscardValue, best first."""
    best = best_so_far(results)
    best_chips, best_margin = average_and_margin(results[best][:, 0])
    best_parts = chips_by_ending(results[best])
    unseen, n_melds = unseen_tiles(view)[0], len(view.my_melds)
    values = []
    for tile, result in results.items():
        chips, kind, tai, right_away, ponged = result.T
        parts = chips_by_ending(result)
        gap, gap_margin = gap_to_best(result, results[best])
        gap_won, gap_dealt_in, gap_paid = (best_parts[:len(result)] - parts).mean(axis=0).tolist()
        won, dealt_in, paid = parts.mean(axis=0).tolist()
        after = counts_of(view.hand)
        after[tile] -= 1
        values.append(DiscardValue(
            # A discard that sat out some rounds may have been tried in the luckier worlds. So its own
            # average isn't used: "the best one's average minus the gap" is more exact.
            tile=tile, chips=best_chips - gap,
            margin=average_and_margin(chips)[1] if len(result) == len(best_parts) else math.hypot(best_margin, gap_margin),
            gap=gap, gap_margin=gap_margin,
            verdict=("best" if tile == best else
                     "clearly worse" if clearly_worse(result, results[best]) else "too close to call"),
            worlds=len(result), gap_won=gap_won, gap_dealt_in=gap_dealt_in, gap_paid=gap_paid,
            won=won, dealt_in=dealt_in, paid=paid,
            win_rate=float((kind == WON).mean()), deal_in_rate=float((kind == DEALT_IN).mean()),
            deal_in_now=float(right_away.mean()), paid_rate=float((kind == PAID).mean()),
            draw_rate=float((kind == NOBODY).mean()), pong_rate=float(ponged.mean()),
            win_tai=float(tai.sum() / max((kind == WON).sum(), 1)),
            shanten=shanten(after, n_melds), useful=useful_tiles(after, n_melds, unseen)[0],
            favourite=tile == favourite))
    return sorted(values, key=lambda v: (v.tile != best, v.gap))
