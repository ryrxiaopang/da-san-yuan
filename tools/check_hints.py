"""
How exact are the quick chip values? Compare the hint network (ml/hints.py) with the exact way (ml/discard_values.py).

    python tools/check_discard_values.py --bot net:BOT.pt --reader READER.pt --positions 2000 --worlds 64 --workers 14 --out runs/check.pt
    python tools/check_hints.py runs/hints.pt runs/check.pt

The first command (about 25 minutes) stops at 2,000 positions and plays out some discards of each: in 64 imagined worlds ("exact")
and with the real hidden hands ("truth"). The second one asks the hint network about the same positions. Nearly all of it is about
gaps: how many chips another discard brings less than the bot's own.

  1. How far off is a gap?         The typical error, compared with the exact way.
  2. How much does it know?        The share of the gaps that it explains: 0% = as good as calling all discards equal, 100% = the
                                   same answers as the exact way with endlessly many worlds.
  3. Are the gaps the right size?  The slope of the true gaps should be about 1 (as in check_discard_values.py).
  4. Can I trust "clearly worse"?  Those discards should really be worse.
  5. Is its advice any good?       What the discard with the highest quick value really brings, compared with the bot's own.

The margins of error (95%) that come out are saved in the file of the hint network, so quick_values() can give them along.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.hints import ask, load_hint_net, margins_at        # noqa: E402
from ml.model import VALUE_SCALE                           # noqa: E402
from ml.packed import unpack_states                        # noqa: E402
from ml.train_reader import save_safely                    # noqa: E402
from tools.check_discard_values import STAGES              # noqa: E402


def quick_chips(hint_net, positions, chunk=512):
    """For every position: the chips the hint network says, one number for each discard that was tried."""
    chips = []
    for start in range(0, len(positions), chunk):
        some = positions[start:start + chunk]
        seen = torch.frombuffer(bytearray(b"".join(p["seen"] for p in some)), dtype=torch.uint8).view(len(some), -1)
        said = ask(hint_net, unpack_states(seen))[:, :3].sum(dim=1).double() * VALUE_SCALE                  # [positions, 34]
        chips += [said[i, p["tiles"]].numpy() for i, p in enumerate(some)]
    return chips


def compare(position, quick):
    """
    The numbers about one position that we add up over all of them. quick: the chips the hint network says.

    The exact way is split in two halves with different worlds. Its answers contain luck, which would make every comparison look
    worse than it is. But the two halves have separate luck: in (quick - first half) x (quick - second half) it cancels out on average,
    and what is left is the squared difference between the quick answer and the exact way without luck.
    """
    exact, truth = position["results"]["estimate"][:, :, 0], position["results"]["truth"][:, :, 0].mean(axis=0)
    first, second = exact[::2].mean(axis=0), exact[1::2].mean(axis=0)
    gap_first, gap_second, gap_truth, gap_quick = [chips[0] - chips[1:] for chips in (first, second, truth, quick)]
    size, error = (gap_first * gap_second).sum(), ((gap_quick - gap_first) * (gap_quick - gap_second)).sum()        # both squared
    return {"gaps": len(gap_quick), "gap_size": size, "gap_error": error, "gap_known": size - error,
            "truth_x_quick": (gap_truth * gap_quick).sum(), "quick_x_quick": (gap_quick ** 2).sum(),
            "value_error": (quick[0] - first[0]) * (quick[0] - second[0]), "value_off": quick[0] - truth[0]}


def total(rows, name):
    return sum(row[name] for row in rows)


def share(rows, top, bottom, again=500):
    """sum(top) / sum(bottom) over all positions, with its 95% margin. The margin comes from drawing the positions again and
    again (some twice, some not at all) and looking how much the answer moves."""
    top, bottom = [np.array([row[name] for row in rows], dtype=float) for name in (top, bottom)]
    picks = np.random.default_rng(0).integers(len(rows), size=(again, len(rows)))
    return top.sum() / bottom.sum(), 1.96 * (top[picks].sum(axis=1) / bottom[picks].sum(axis=1)).std()


def average(numbers):
    """Average and its 95% margin."""
    numbers = np.asarray(numbers)
    return numbers.mean(), 1.96 * numbers.std() / len(numbers) ** 0.5


def report(positions, quick):
    """Questions 1 to 3, early, in the middle and late in the hand. Returns the margins of error for each of these stages."""
    margins = []
    for stage, wall in STAGES + [("all", 0)]:
        above = min([w for s, w in STAGES if w > wall], default=1000) if stage != "all" else 1000
        rows = [compare(p, q) for p, q in zip(positions, quick) if wall <= p["wall_left"] < above]
        if not rows:
            continue
        typical = {"value": float(max(total(rows, "value_error") / len(rows), 0) ** 0.5),
                   "gap": float(max(total(rows, "gap_error") / total(rows, "gaps"), 0) ** 0.5)}
        size = max(total(rows, "gap_size") / total(rows, "gaps"), 0) ** 0.5
        known, slope, off = share(rows, "gap_known", "gap_size"), share(rows, "truth_x_quick", "quick_x_quick"), average([r["value_off"] for r in rows])
        print(f"{stage:7s}{len(rows):5d} positions   gaps: typical size {size:.2f} chips, typical error {typical['gap']:.2f}, explained "
              f"{known[0]:.0%} +/- {known[1]:.0%}, slope {slope[0]:.2f} +/- {slope[1]:.2f}   value: typical error {typical['value']:.2f}, "
              f"minus truth {off[0]:+.2f} +/- {off[1]:.2f}")
        if stage != "all":
            margins.append({"wall_left": wall, "value": 1.96 * typical["value"], "gap": 1.96 * typical["gap"]})
    margins[-1]["wall_left"] = 0                    # also if no position late in the hand was checked
    return margins


def trust(positions, quick, margins):
    """Questions 4 and 5."""
    really, gain, clear_gain = [], [], []
    for position, chips in zip(positions, quick):
        margin, truth = margins_at(margins, position["wall_left"])["gap"], position["results"]["truth"][:, :, 0].mean(axis=0)
        gap, top = chips[0] - chips[1:], chips.argmax()                      # discard 0 = the bot's own
        clear = np.abs(gap) > margin
        really += list((truth[0] - truth[1:])[clear] * np.sign(gap[clear]))
        gain.append(truth[top] - truth[0])
        clear_gain.append(gain[-1] if chips[top] - chips[0] > margin else 0.0)
    pairs = sum(len(chips) - 1 for chips in quick)
    print(f"\nIt calls one of two discards clearly worse in {len(really) / pairs:.0%} of the comparisons." +
          (" Really that one brings {:.1f} chips less on average (+/- {:.1f}).".format(*average(really)) if len(really) > 1 else ""))
    print("The discard with its highest value brings {:+.2f} chips compared with the bot's own (+/- {:.2f}). ".format(*average(gain)) +
          "If you only follow it when it is clearly better: {:+.2f} (+/- {:.2f}).".format(*average(clear_gain)))


def main(command=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hints", help="the hint network (ml/train_hints.py)")
    ap.add_argument("check", help="the file that tools/check_discard_values.py saved with --out")
    args = ap.parse_args(command)
    positions = torch.load(args.check, weights_only=False)
    quick = quick_chips(load_hint_net(args.hints), positions)
    margins = report(positions, quick)
    trust(positions, quick, margins)
    save_safely({**torch.load(args.hints), "margins": margins}, args.hints)
    print(f"\nSaved the margins of error in {args.hints}.")


if __name__ == "__main__":
    main()
