"""
Quick chip values: what is every discard worth, from one look at the table (for the hint button of the web demo).

    hint_net = load_hint_net("runs/hints.pt")
    values = quick_values(view, hint_net, favourite)   # a list of DiscardValue, best first (favourite: what the bot throws)

ml/discard_values.py is the exact way: it plays hundreds of hands to the end, every time it is asked. The hint network has
learned from very many such hands beforehand (ml/train_hints.py), so it answers at once. Both give the same kind of list, so
the table and the sentences of tools/explain_discards.py work for both.

It is less exact. How much is measured against the exact way (tools/check_hints.py) and saved with the network: the `margin`
and `gap_margin` it gives cover 95% of its errors. They are not about luck.

No peeking: the only input is a PlayerView, which holds what one player may see.
"""

import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.imagine import unseen_tiles                    # noqa: E402
from engine.shanten import shanten, useful_tiles           # noqa: E402
from engine.tiles import counts_of                         # noqa: E402
from engine.view import PlayerView                         # noqa: E402
from ml.discard_values import DiscardValue                 # noqa: E402
from ml.model import HINT_NETS, HINTS, MAX_TAI, VALUE_SCALE  # noqa: E402
from ml.playouts import in_chunks, input_grids             # noqa: E402

TILE_LINES = 43                    # lines 0-42 of the input grid are about tiles, the others about the wall, bonus and dealer


def suit_swaps():
    """
    The 12 ways to turn a hand into another one that is worth just as much: the three suits change places (6 ways), and the numbers
    stay or are turned round (1 becomes 9, 2 becomes 8, ...). The rules treat them all the same, except for the very rare pure green
    hand. Returns [12, 34]: which tile comes in this place? The first way changes nothing.
    """
    return torch.tensor([[suit * 9 + number for suit in suits for number in numbers] + list(range(27, 34))          # honours stay
                         for suits in itertools.permutations(range(3)) for numbers in (range(9), range(8, -1, -1))])


SWAPS = suit_swaps()


def load_hint_net(path, device="cpu"):
    """Load a network saved by ml/train_hints.py, ready to use."""
    saved = torch.load(path, map_location=device)
    hint_net = HINT_NETS[saved.get("model_type", "suitgrid")](saved["num_planes"], **saved["size"])
    hint_net.load_state_dict(saved["state_dict"])
    hint_net.margins = saved.get("margins")                # None until tools/check_hints.py has measured them
    return hint_net.to(device).eval()


def ask(hint_net, states):
    """What the network says about these grids: [n, 49, 34] -> [n, 10, 34]. HintNet is asked about all 12 versions of every hand (see
    suit_swaps). The right answer is the same for all of them, so the average is closer to it than a single answer. EqualHintNet gives
    the same answer for all of them anyway, so there one look is enough."""
    if hint_net.one_look:
        return in_chunks(hint_net, states).float()
    total = 0
    for way in SWAPS:
        version = states.clone()
        version[:, :TILE_LINES] = states[:, :TILE_LINES, way]
        total = total + in_chunks(hint_net, version).float()[:, :, way.argsort()]           # argsort: put the tiles back
    return total / len(SWAPS)


def quick_values(view, hint_net, favourite=None, tiles=None):
    """
    What every discard is worth for the player who is about to discard: a list of DiscardValue, best first.

    favourite: the tile the bot would throw. That one is called the best, unless another tile is clearly better. Small differences
    between quick values are less reliable than the bot: in a match, always throwing the tile with the highest quick value lost
    1.2 chips per hand to the bot itself (PROGRESS.md, 2026-12-29).
    tiles: only compare these.
    """
    if not isinstance(view, PlayerView):
        raise TypeError("quick_values needs a PlayerView (what one player can see), not the whole game")
    if hint_net.margins is None:
        raise ValueError("Nobody knows how exact this hint network is. Run tools/check_hints.py first: it measures that.")
    return values_from(view, ask(hint_net, input_grids([view]))[0].tolist(), hint_net.margins, favourite, tiles)


def margins_at(margins, wall_left):
    """The margins of error for this moment of the hand. margins: a list for different moments, the earliest in the hand first."""
    return next(m for m in margins if wall_left >= m["wall_left"])


def values_from(view, numbers, margins, favourite=None, tiles=None):
    """Turn the numbers of the hint network (10 lists of 34, see HINTS in ml/model.py) into a list of DiscardValue.
    This part doesn't need PyTorch, so the web demo can use it as well."""
    said, margins = {}, margins_at(margins, view.wall_left)
    for tile in tiles or sorted(set(view.hand)):
        about = {name: numbers[i][tile] for i, name in enumerate(HINTS)}
        for name in ("won", "dealt_in", "paid"):
            about[name] *= VALUE_SCALE
        for name in ("win_rate", "deal_in_rate", "paid_rate", "draw_rate", "deal_in_now", "pong_rate"):
            about[name] = min(max(about[name], 0.0), 1.0)                                      # a chance can't be below 0
        about["win_tai"] = min(max(about.pop("tai") * MAX_TAI / max(about["win_rate"], 0.01), 0.0), MAX_TAI)
        said[tile] = about
    chips = {tile: about["won"] + about["dealt_in"] + about["paid"] for tile, about in said.items()}
    best = max(chips, key=chips.get)
    if favourite in chips and chips[best] - chips[favourite] <= margins["gap"]:
        best = favourite                                                                       # see quick_values()
    unseen, n_melds, values = unseen_tiles(view)[0], len(view.my_melds), []
    for tile, about in said.items():
        gap = chips[best] - chips[tile]
        after = counts_of(view.hand)
        after[tile] -= 1
        values.append(DiscardValue(
            tile=tile, chips=chips[tile], margin=margins["value"], gap=gap, gap_margin=margins["gap"] if tile != best else 0.0,
            verdict="best" if tile == best else "clearly worse" if gap > margins["gap"] else "too close to call", worlds=0,
            gap_won=said[best]["won"] - about["won"], gap_dealt_in=said[best]["dealt_in"] - about["dealt_in"],
            gap_paid=said[best]["paid"] - about["paid"], **about,
            shanten=shanten(after, n_melds), useful=useful_tiles(after, n_melds, unseen)[0], favourite=tile == favourite))
    return sorted(values, key=lambda v: (v.tile != best, v.gap))
