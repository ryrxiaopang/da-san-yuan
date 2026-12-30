"""
Are the discard values honest? Compare them with the truth, on many real positions.

    python tools/check_discard_values.py --bot net:runs/bppo_s0.pt --reader runs/reader.pt --positions 400 --workers 14

The bot plays against itself, and we stop at random discards. There we compare:
  estimate   what ml/discard_values.py does: the player only knows what they can see
  truth      the same playouts, but with the REAL hands of the other three players (and the unseen
             wall shuffled again each time). Only this check may look at them.

For a single position the two may differ: the truth knows who is waiting for which tile, the player
can't. But the player shouldn't be wrong in the same direction every time. So three questions:

  1. Right on average?   Over many positions, estimate minus truth should be 0 (within its margin).
  2. Right about gaps?   When the estimate says "discard B brings 1 chip less than A", it should
                         really be 1 chip less on average. The slope should be about 1: 0 means the
                         estimated gaps are worthless, 0.5 means they are twice too big.
  3. Honest margins?     Estimate everything twice with different luck. In 95% of the cases the
                         two answers should be closer together than their margin says.
"""

import argparse
import itertools
import multiprocessing
import os
import sys
import time
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.game import Game                               # noqa: E402
from engine.imagine import wall_for                        # noqa: E402
from ml.discard_values import DEALT_IN, WON, average_and_margin, imagine_worlds, try_discards  # noqa: E402
from ml.encode import encode_bytes                         # noqa: E402
from ml.model import load_model                            # noqa: E402
from ml.playouts import in_chunks, input_grids, play_to_the_end  # noqa: E402
from tools.evaluate import deal_setup, make_bot            # noqa: E402

FIRST_DEAL = 800_100_000           # walls for this check: never used for training
DEALS_EACH = 100                   # so many walls are kept free for every position (it needs 2 or 3)
LONGEST = 100                      # no hand has this many discards
STAGES = [("early", 76), ("middle", 51), ("late", 0)]       # by tiles left in the wall

load_bot = lru_cache(lambda name: make_bot(name, None))      # every CPU core loads the networks only once
load_reader = lru_cache(load_model)


def random_position(bot, first_deal):
    """
    A random discard from self-play. Returns (view, true hidden hands, random generator for the rest of the check).

    Every discard of every hand must have the same chance. So we draw a turn number BEFORE a hand is played, and if
    the hand is over by then, we try the next deal.

    The obvious way is a trap: play a hand to the end and pick one of its discards. In a hand with 20 discards each
    of them then has a chance of 1 in 20, in a hand with 60 discards only 1 in 60, so discards from short hands are
    picked too often. But a hand is short because somebody was strong. The real opponents then look stronger than
    a player could know at that moment, and honest estimates look too high. (We did this until 2026-12-31. It made
    the estimates look 0.2 to 0.3 chips too high.)
    """
    for deal in itertools.count(first_deal):
        rng = np.random.default_rng(deal)
        turn, positions = rng.integers(LONGEST), []

        def remember(game, view):
            positions.append((view, [list(game.players[(view.seat + k) % 4].hand) for k in (1, 2, 3)]))

        play_to_the_end([Game(**deal_setup(deal))], bot, at_discard=remember)
        if turn < len(positions):
            return *positions[turn], rng


def check_position(job):
    """Returns for one position: {"wall_left": tiles left in the wall, "seen": what the player saw (packed), "tiles": the discards
    that were tried, the bot's favourite first, "results": {method: chips and endings [worlds, discards, 5]}}"""
    first_deal, worlds, bot_name, reader_file, with_random = job
    torch.set_num_threads(1)
    bot, reader = load_bot(bot_name), load_reader(reader_file)
    view, true_hands, rng = random_position(bot, first_deal)
    grid = input_grids([view])
    scores = in_chunks(bot.model, grid, grid[:, 0] > 0)[0].tolist()
    # The bot's three favourite discards and one random other one.
    tiles = sorted(set(view.hand), key=lambda tile: -scores[tile])
    tiles = tiles[:3] + ([int(rng.choice(tiles[3:]))] if len(tiles) > 3 else [])
    truth = [(true_hands, wall_for(view, true_hands, rng)) for _ in range(worlds)]
    results = {"estimate": try_discards(view, tiles, imagine_worlds(view, reader, worlds, rng), bot),
               "truth": try_discards(view, tiles, truth, bot)}
    if with_random:
        results["random"] = try_discards(view, tiles, imagine_worlds(view, None, worlds, rng), bot)
    return {"wall_left": view.wall_left, "seen": encode_bytes(view), "tiles": tiles, "results": results}


def report_values(rows, methods):
    """Question 1: is the value of the bot's own discard right on average?"""
    truth = np.array([r["truth"][:, 0, 0].mean() for r in rows])         # discard 0 = the bot's favourite
    for method in ["truth"] + methods:
        chips = np.array([r[method][:, 0, 0].mean() for r in rows])
        wins = np.mean([(r[method][:, 0, 1] == WON).mean() for r in rows])
        deal_ins = np.mean([(r[method][:, 0, 1] == DEALT_IN).mean() for r in rows])
        line = f"  {method:9s} {chips.mean():+6.2f} chips, wins {wins:5.1%}, throws a winning tile {deal_ins:5.1%}"
        if method != "truth":
            off, margin = average_and_margin(chips - truth)
            line += f"   estimate - truth: {off:+.2f} +/- {margin:.2f}" + ("" if abs(off) <= margin else "  <- off")
        print(line)


def slope(gaps):
    """
    How big the true gap is for every estimated chip of gap, with its 95% margin.
    gaps: for each position (first, second, truth), three arrays with one number per discard. `first`
    and `second` are two separate estimates: one is used to line up the discards and the other to
    measure with. Using the same one twice would make the slope look too small, because part of a
    big estimated gap is luck.
    """
    top = np.array([((first + second) / 2 * truth).sum() for first, second, truth in gaps])
    bottom = np.array([(first * second).sum() for first, second, _ in gaps])
    result = top.sum() / bottom.sum()
    return result, 1.96 * np.sqrt(((top - result * bottom) ** 2).sum()) / abs(bottom.sum())


def report_gaps(rows, methods):
    """Questions 2 and 3: the gaps between the bot's favourite and the other discards."""
    for method in methods:
        gaps, agree = [], []
        for r in rows:
            # In every world: the chips of the favourite minus the chips of the others.
            estimate = r[method][:, :1, 0] - r[method][:, 1:, 0]
            truth = r["truth"][:, :1, 0] - r["truth"][:, 1:, 0]
            # Two separate estimates: the first half of the worlds, and the second half.
            half = len(estimate) // 2
            first = [average_and_margin(gap) for gap in estimate[:half].T]
            second = [average_and_margin(gap) for gap in estimate[half:].T]
            for (gap1, margin1), (gap2, margin2) in zip(first, second):
                agree.append(abs(gap1 - gap2) <= (margin1 ** 2 + margin2 ** 2) ** 0.5)
            gaps.append((np.array([gap for gap, _ in first]), np.array([gap for gap, _ in second]), truth.mean(axis=0)))
        estimated = np.mean([gap for first, second, _ in gaps for gap in (*first, *second)])
        true = np.mean([gap for *_, truth in gaps for gap in truth])
        steepness, margin = slope(gaps)
        steepness = f"{steepness:.2f} +/- {margin:.2f}" if margin < 1 else "unknown (too few positions)"
        print(f"  {method:9s} average gap {estimated:.2f} (truth {true:.2f}), slope {steepness}, "
              f"two estimates agree within their margin {np.mean(agree):.0%} of the time")


def report(positions, methods):
    for stage, wall in STAGES + [("all", 0)]:
        above = min([w for s, w in STAGES if w > wall], default=1000) if stage != "all" else 1000
        rows = [p["results"] for p in positions if wall <= p["wall_left"] < above]
        if len(rows) >= 2:
            print(f"\n{stage}: {len(rows)} positions. What the bot's own discard brings:")
            report_values(rows, methods)
            print("  Gaps between that discard and the others:")
            report_gaps(rows, methods)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="net:runs/bppo_s0.pt", help="the bot in all 4 seats, with the names of tools/evaluate.py")
    ap.add_argument("--reader", default="runs/reader.pt")
    ap.add_argument("--positions", type=int, default=400)
    ap.add_argument("--worlds", type=int, default=64, help="worlds per position (many positions matter more)")
    ap.add_argument("--first-deal", type=int, default=FIRST_DEAL)
    ap.add_argument("--with-random", action="store_true", help="also try hidden tiles dealt at random")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", help="also keep all results in this file (tools/check_hints.py needs it)")
    args = ap.parse_args()

    start, found = time.time(), []
    jobs = [(args.first_deal + number * DEALS_EACH, args.worlds, args.bot, args.reader, args.with_random)
            for number in range(args.positions)]
    with multiprocessing.Pool(args.workers) if args.workers > 1 else nullcontext() as pool:
        for result in (pool.imap if pool else map)(check_position, jobs):
            found.append(result)
            if len(found) % 50 == 0:
                print(f"{len(found)} of {args.positions} positions, {time.time() - start:.0f}s", flush=True)
    print(f"{args.positions} positions, {args.worlds} worlds each, {time.time() - start:.0f}s")
    report(found, ["estimate"] + (["random"] if args.with_random else []))
    if args.out:
        torch.save(found, args.out)


if __name__ == "__main__":
    main()
