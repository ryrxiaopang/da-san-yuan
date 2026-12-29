"""
How exact are the quick chip values? Compare the hint network (ml/hints.py) with the exact way (ml/discard_values.py).

    python tools/check_discard_values.py --bot net:BOT.pt --reader READER.pt --positions 2000 --worlds 64 --workers 14 --out runs/check.pt
    python tools/check_hints.py runs/hints.pt runs/check.pt

The first command (about 25 minutes) stops at 2,000 positions and plays out some discards of each: in 64 imagined worlds ("exact")
and with the real hidden hands ("truth"). The second one asks the hint network about the same positions. All comparisons are about gaps:
how many chips another discard brings less than the bot's own. Four questions:

  1. How far off is a gap?       The typical error, compared with the exact way.
  2. How much does it know?      The share of the gaps that it explains: 0% = as good as calling all discards equal, 100% = the same
                                 answers as the exact way with endlessly many worlds.
  3. Are the gaps the right size?  The slope of the true gaps should be about 1 (as in check_discard_values.py).
  4. Can I trust "clearly worse"?  Those discards should really be worse.

The margins of error (95%) that come out are saved in the file of the hint network, so quick_values() can give them along.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.hints import load_hint_net                         # noqa: E402
from ml.model import VALUE_SCALE                           # noqa: E402
from ml.packed import unpack_states                        # noqa: E402
from ml.playouts import in_chunks                          # noqa: E402
from ml.train_reader import save_safely                    # noqa: E402
from tools.check_discard_values import STAGES              # noqa: E402


def quick_chips(hint_net, positions):
    """For every position: the chips the hint network says, one number for each discard that was tried."""
    seen = torch.frombuffer(bytearray(b"".join(p["seen"] for p in positions)), dtype=torch.uint8).view(len(positions), -1)
    chips = in_chunks(hint_net, unpack_states(seen))[:, :3].float().sum(dim=1) * VALUE_SCALE            # [positions, 34]
    return [chips[i, p["tiles"]].double().numpy() for i, p in enumerate(positions)]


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
    return {"gaps": len(gap_quick),
            "gap_error": ((gap_quick - gap_first) * (gap_quick - gap_second)).sum(),                    # squared
            "gap_size": (gap_first * gap_second).sum(),                                                 # squared
            "truth_x_quick": (gap_truth * gap_quick).sum(), "quick_x_quick": (gap_quick ** 2).sum(),
            "value_error": (quick[0] - first[0]) * (quick[0] - second[0]), "value_off": quick[0] - truth[0]}


def total(rows, name):
    return np.array([row[name] for row in rows], dtype=float).sum()


def share(rows, top, bottom, again=500):
    """sum(top) / sum(bottom) over all positions, with its 95% margin. The margin comes from drawing the positions again and
    again (some twice, some not at all) and looking how much the answer moves."""
    top, bottom = [np.array([row[name] for row in rows], dtype=float) for name in (top, bottom)]
    picks = np.random.default_rng(0).integers(len(rows), size=(again, len(rows)))
    return top.sum() / bottom.sum(), 1.96 * (top[picks].sum(axis=1) / bottom[picks].sum(axis=1)).std()


def margins_of(rows):
    """The 95% margins of error of the quick values: twice (1.96 times) the typical error."""
    return {"value": 1.96 * max(total(rows, "value_error") / len(rows), 0) ** 0.5,
            "gap": 1.96 * max(total(rows, "gap_error") / total(rows, "gaps"), 0) ** 0.5}


def report(positions, quick):
    for stage, wall in STAGES + [("all", 0)]:
        above = min([w for s, w in STAGES if w > wall], default=1000) if stage != "all" else 1000
        rows = [compare(p, q) for p, q in zip(positions, quick) if wall <= p["wall_left"] < above]
        if len(rows) < 2:
            continue
        margins = margins_of(rows)
        for row in rows:
            row["gap_known"] = row["gap_size"] - row["gap_error"]
        known, known_margin = share(rows, "gap_known", "gap_size")
        steep, steep_margin = share(rows, "truth_x_quick", "quick_x_quick")
        off = np.array([row["value_off"] for row in rows])
        print(f"{stage:7s}{len(rows):5d} positions   typical error of a gap {margins['gap'] / 1.96:.2f} chips (typical gap "
              f"{(max(total(rows, 'gap_size'), 0) / total(rows, 'gaps')) ** 0.5:.2f})   knows {known:.0%} +/- {known_margin:.0%} of the gaps   "
              f"slope {steep:.2f} +/- {steep_margin:.2f}   value: typical error {margins['value'] / 1.96:.2f}, minus truth "
              f"{off.mean():+.2f} +/- {1.96 * off.std() / len(off) ** 0.5:.2f}")
    return margins                                                   # of all positions together


def trust(positions, quick, margin):
    """Question 4: when the quick way calls one of two discards clearly worse, how much worse is it really?"""
    really = []
    for position, chips in zip(positions, quick):
        gap, truth = chips[0] - chips[1:], position["results"]["truth"][:, :, 0].mean(axis=0)
        clear = np.abs(gap) > margin
        really += [(truth[0] - truth[1:])[clear] * np.sign(gap[clear])]
    pairs, really = sum(len(chips) - 1 for chips in quick), np.concatenate(really)
    print(f"\nIn {len(really) / pairs:.0%} of the comparisons it calls one discard clearly worse (more than {margin:.1f} chips). "
          f"Really that one brings {really.mean():.1f} chips less on average (+/- {1.96 * really.std() / len(really) ** 0.5:.1f}).")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hints", help="the hint network (ml/train_hints.py)")
    ap.add_argument("check", help="the file that tools/check_discard_values.py saved with --out")
    args = ap.parse_args()
    positions, hint_net = torch.load(args.check, weights_only=False), load_hint_net(args.hints)
    quick = quick_chips(hint_net, positions)
    margins = report(positions, quick)
    trust(positions, quick, margins["gap"])
    saved = torch.load(args.hints, weights_only=False)
    save_safely({**saved, "margins": margins}, args.hints)
    print(f"\nSaved the margins of error in {args.hints}: value +/- {margins['value']:.2f}, gap +/- {margins['gap']:.2f} chips")


if __name__ == "__main__":
    main()
