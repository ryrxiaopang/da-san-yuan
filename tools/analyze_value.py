"""
How good is a network's value head (critic)? Checked on held-out hands, split by
how far into the hand the decision was (tiles left in the wall).

    python tools/analyze_value.py datasets/greedy_test5k.pt runs/suitgrid_ac.pt

For each stage it prints the explained variance: 0% = no better than always
guessing the average chips, 100% = it knows the result exactly. Early in a hand
almost everything is still luck, so expect low numbers there and higher ones
near the end, when some players are one tile from winning.

Also prints the average guess for rows whose seat went on to win vs the rest,
as a plain sanity check that the critic points the right way.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import VALUE_SCALE, load_model             # noqa: E402
from ml.packed import load_packed, load_points, unpack_states  # noqa: E402

WALL_LINE = 43


def bootstrap_ci(guess, chips, game_id, rounds=1000, seed=0):
    """95% CI for the explained variance. Rows of one hand share the same result,
    so whole hands are re-drawn (with replacement), not single rows."""
    games, row_game = torch.unique(game_id, return_inverse=True)
    n = len(games)
    sq_err = torch.zeros(n).index_add_(0, row_game, (guess - chips) ** 2)
    sums = torch.zeros(n).index_add_(0, row_game, chips)
    sq_sums = torch.zeros(n).index_add_(0, row_game, chips ** 2)
    rows = torch.zeros(n).index_add_(0, row_game, torch.ones_like(chips))
    gen = torch.Generator().manual_seed(seed)
    results = []
    for _ in range(rounds):
        pick = torch.randint(n, (n,), generator=gen)
        total = rows[pick].sum()
        mean = sums[pick].sum() / total
        var = sq_sums[pick].sum() / total - mean ** 2
        results.append((1 - sq_err[pick].sum() / total / var).item())
    results.sort()
    return results[int(0.025 * rounds)], results[int(0.975 * rounds)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="held-out data file (e.g. datasets/greedy_test5k.pt)")
    ap.add_argument("models", nargs="+", help="checkpoints with a value head")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    states, masks, _, game_id = load_packed(args.data)
    chips = load_points(args.data)
    won = torch.load(args.data, mmap=True)["won"].bool().clone()
    tiles_left = states[:, -1].long()                     # last packed byte = tiles left in the wall
    stages = [("early (80+ tiles left)", tiles_left >= 80),
              ("middle (50-79)", (tiles_left >= 50) & (tiles_left < 80)),
              ("late (under 50)", tiles_left < 50),
              ("all", torch.ones_like(won))]

    for path in args.models:
        model = load_model(path, device)
        guesses = []
        with torch.no_grad():
            for i in range(0, len(states), 8192):
                s = unpack_states(states[i:i + 8192].to(device))
                _, v = model.forward_with_value(s, masks[i:i + 8192].to(device))
                guesses.append(v.cpu() * VALUE_SCALE)       # back to chips
        guess = torch.cat(guesses)
        print(f"\n{path}  ({len(guess):,} decisions)")
        for name, rows in stages:
            g, c = guess[rows], chips[rows]
            explained = 1 - ((g - c) ** 2).mean() / c.var()
            print(f"  {name:<24} {rows.sum().item():>8,} rows   explains {explained.item():6.1%}")
        lo, hi = bootstrap_ci(guess, chips, game_id)
        print(f"  95% CI for 'all' (re-drawing whole hands 1,000 times): {lo:.1%} to {hi:.1%}")
        print(f"  average guess: {guess[won].mean():+.2f} chips when that seat won, "
              f"{guess[~won].mean():+.2f} when it didn't "
              f"(real: {chips[won].mean():+.2f} / {chips[~won].mean():+.2f})")


if __name__ == "__main__":
    main()
