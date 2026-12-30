"""
Are the chip values too high or too low? A sharp test that doesn't need the real hidden hands.

    python tools/check_zero_sum.py --bot net:runs/bppo_s0.pt --reader runs/reader.pt --hands 5000 --workers 14

At the table, chips only change hands: what one player wins, the others lose. So the results of the four
players always add up to 0, and honest estimates must do the same. The test:

  1. Draw a turn, for example the 7th, and let the bot play a hand in all 4 seats.
  2. Ask the tool for ALL FOUR players: "what is your 7th discard worth, as far as you can see?"
     If a player never gets to a 7th discard because the hand is over before that, take the chips they
     really got.
  3. Add up the four numbers. In a single hand that isn't 0, because nobody knows what the others hold (all four
     may think they are ahead). But on average over many hands it must be 0. If it is 2, every value is about
     half a chip too high.

Why not only compare with the real hands, like tools/check_discard_values.py? There the luck of the real hidden
tiles is part of the result, so it takes about 4 times as long to get the same margin. That check is still
needed: only the real hands can show whether the GAPS between the discards are right. If all discards of
a hand are wrong by the same amount, only the value is wrong, and the advice stays the same.
"""

import argparse
import multiprocessing
import os
import sys
import time
from collections import Counter
from contextlib import nullcontext

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.game import Action, Game                       # noqa: E402
from engine.imagine import imagined_game                   # noqa: E402
from ml.discard_values import imagine_worlds               # noqa: E402
from ml.playouts import play_to_the_end                    # noqa: E402
from tools.check_discard_values import load_bot, load_reader  # noqa: E402
from tools.evaluate import deal_setup                      # noqa: E402

FIRST_DEAL = 810_000_000           # walls for this check: never used for anything else
BLOCK = 64                         # hands that are played side by side
TURNS = 30                         # nobody gets to throw this many tiles in one hand
STAGES = [("turn 1 to 5", 1, 5), ("turn 6 to 10", 6, 10), ("later", 11, TURNS)]


def check_block(job):
    """
    Test a block of hands. Returns one line for every hand in which somebody got to the turn we drew:
    (the turn, how many players got to it, the sum of the four numbers).
    """
    first_deal, worlds, bot_name, reader_file = job
    torch.set_num_threads(1)
    bot, reader = load_bot(bot_name), load_reader(reader_file)
    rng = np.random.default_rng(first_deal)
    games = [Game(**deal_setup(deal)) for deal in range(first_deal, first_deal + BLOCK)]
    # The turn is drawn before the hand is played. So every discard has the same chance (see random_position()
    # in tools/check_discard_values.py for what goes wrong otherwise).
    turns = {id(game): int(turn) for game, turn in zip(games, rng.integers(1, TURNS + 1, size=BLOCK))}
    thrown, asked = Counter(), {id(game): [] for game in games}

    def look(game, view):
        thrown[id(game), view.seat] += 1
        if thrown[id(game), view.seat] == turns[id(game)]:
            asked[id(game)].append(view)

    play_to_the_end(games, bot, at_discard=look)

    # Try the discard the bot really chose, in a few imagined worlds for each of these players.
    playouts = []
    for game in games:
        for view in asked[id(game)]:
            choice = Action("discard", game.log[len(view.history)].tile)
            for hands, wall in imagine_worlds(view, reader, worlds, rng):
                playout = imagined_game(view, hands, wall)
                playout.apply(view.seat, choice)
                playouts.append((id(game), view.seat, playout))
    play_to_the_end([playout for *_, playout in playouts], bot)
    values = Counter()
    for game, seat, playout in playouts:
        values[game, seat] += playout.result.deltas[seat] / worlds

    lines = []
    for game in games:
        players = [view.seat for view in asked[id(game)]]
        if players:
            total = sum(values[id(game), seat] if seat in players else game.result.deltas[seat] for seat in range(4))
            lines.append((turns[id(game)], len(players), total))
    return lines


def too_high(lines):
    """How many chips too high one value is on average, with its 95% margin. (All sums together, divided by the number of
    values in them. The hands are independent of each other, the players of one hand are not.)"""
    _, players, totals = np.array(lines, dtype=float).T
    off = totals.sum() / players.sum()
    return off, 1.96 * np.sqrt(((totals - off * players) ** 2).sum()) / players.sum()


def report(lines):
    for name, first, last in [("all", 1, TURNS), *STAGES]:
        part = [line for line in lines if first <= line[0] <= last]
        if len(part) > 1:
            off, margin = too_high(part)
            print(f"  {name:12s} {len(part):6,} hands   too high by {off:+.2f} +/- {margin:.2f} chips"
                  + ("" if abs(off) <= margin else "  <- off"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="net:runs/bppo_s0.pt", help="the bot in all 4 seats, with the names of tools/evaluate.py")
    ap.add_argument("--reader", default="runs/reader.pt")
    ap.add_argument("--hands", type=int, default=5000, help="hands to test (5,000 give a margin of about 0.15 chips)")
    ap.add_argument("--worlds", type=int, default=8, help="worlds per player (a few are enough: many hands matter more)")
    ap.add_argument("--first-deal", type=int, default=FIRST_DEAL)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", help="also keep the results in this file")
    args = ap.parse_args()

    start, lines, shown = time.time(), [], 0
    # Most hands are over before the turn we drew, so we don't know how many blocks it takes: just go on until it is enough.
    jobs = ((args.first_deal + number * BLOCK, args.worlds, args.bot, args.reader) for number in range(10 ** 6))
    with multiprocessing.Pool(args.workers) if args.workers > 1 else nullcontext() as pool:
        for block in (pool.imap if pool else map)(check_block, jobs):
            lines += block
            if len(lines) >= args.hands:
                break
            if len(lines) >= shown + 500:
                shown = len(lines)
                print(f"after {time.time() - start:.0f}s:")
                report(lines)
    print(f"\n{len(lines):,} hands, {args.worlds} worlds for each player, {time.time() - start:.0f}s. The values of {args.bot} are")
    report(lines)
    if args.out:
        torch.save(lines, args.out)


if __name__ == "__main__":
    main()
