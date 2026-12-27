"""
Turn what one player can see (a PlayerView) into the input grid for the network.

The grid has 49 lines, each 34 numbers long (one number per tile type). The line order
is fixed (see CLAUDE.md, "Input grid"); never change it once data has been collected.

    0-3    my hand: have >=1, >=2, >=3, 4 copies
    4-19   discards, 4 lines per player (me, next, opposite, previous)
    20-35  exposed melds, 4 lines per player
    36-39  copies visible anywhere (my hand + all discards + all melds)
    40     last tile discarded by anyone (one-hot)
    41     my seat wind (one-hot)
    42     prevailing wind (one-hot)
    43     tiles left in the wall / 148 (the same number all along the line)
    44-47  bonus tiles shown, one line per player: columns 0-11 = f1-f4, g1-g4, a1-a4
    48     dealer: columns 0-3 = me, next, opposite, previous

"One-hot" means a line of zeros with a single 1 marking one tile.
Everything in the grid is between 0 and 1.
"""

import numpy as np
import torch

from engine.tiles import FIRST_BONUS, NUM_TILE_TYPES, WALL_SIZE

NUM_PLANES = 49


def counts(tiles):
    c = [0] * NUM_TILE_TYPES
    for t in tiles:
        c[t] += 1
    return c


def at_least(c, k):
    """1 for every tile type with at least k copies, else 0."""
    return [1.0 if c[t] >= k else 0.0 for t in range(NUM_TILE_TYPES)]


def one_hot(position):
    line = [0.0] * NUM_TILE_TYPES
    if position is not None:
        line[position] = 1.0
    return line


def encode(view):
    """
    Returns (state, mask):
      state: tensor [49, 34], float16
      mask:  tensor [34], bool, True where discarding that tile is legal
    """
    lines = []

    hand_c = counts(view.hand)
    lines += [at_least(hand_c, k) for k in (1, 2, 3, 4)]                    # 0-3

    for pile in view.discards:                                              # 4-19
        lines += [at_least(counts(pile), k) for k in (1, 2, 3, 4)]

    for meld_tiles in view.melds:                                           # 20-35
        lines += [at_least(counts(meld_tiles), k) for k in (1, 2, 3, 4)]

    seen = list(view.hand)                                                  # 36-39
    for pile in view.discards:
        seen += pile
    for meld_tiles in view.melds:
        seen += meld_tiles
    lines += [at_least(counts(seen), k) for k in (1, 2, 3, 4)]

    lines.append(one_hot(view.last_discard))                                # 40
    lines.append(one_hot(view.seat_wind))                                   # 41
    lines.append(one_hot(view.prevailing_wind))                             # 42
    lines.append([view.wall_left / WALL_SIZE] * NUM_TILE_TYPES)             # 43

    for bonus in view.bonus:                                                # 44-47
        line = [0.0] * NUM_TILE_TYPES
        for b in bonus:
            line[b - FIRST_BONUS] = 1.0                                     # f1 -> column 0 ... a4 -> 11
        lines.append(line)

    lines.append(one_hot(view.dealer))                                      # 48

    assert len(lines) == NUM_PLANES

    # Legal discards: every tile type in my hand (when it's my turn to discard).
    mask = [hand_c[t] > 0 for t in range(NUM_TILE_TYPES)]
    return torch.tensor(lines, dtype=torch.float16), torch.tensor(mask)


def encode_many(views):
    """
    The same grids and masks as encode(), for a list of views at once. About 5 times faster per
    view, because it only writes down where the 1s are instead of building 49 little lists.
    Returns states [views, 49, 34] (float32) and masks [views, 34] (bool).
    """
    grids = np.zeros((len(views), NUM_PLANES, NUM_TILE_TYPES), dtype=np.float32)
    ones = []                                                    # positions of the 1s, all grids in one long row
    for number, view in enumerate(views):
        start = number * NUM_PLANES * NUM_TILE_TYPES
        seen = [0] * NUM_TILE_TYPES
        # Lines 0-35: my hand, 4 discard piles, 4 sets of melds, 4 lines each.
        for block, tiles in enumerate([view.hand, *view.discards, *view.melds]):
            have = [0] * NUM_TILE_TYPES
            for t in tiles:                                      # the k-th copy puts a 1 in the "at least k" line
                ones.append(start + (4 * block + have[t]) * NUM_TILE_TYPES + t)
                ones.append(start + (36 + seen[t]) * NUM_TILE_TYPES + t)          # lines 36-39
                have[t] += 1
                seen[t] += 1
        for line, position in ((40, view.last_discard), (41, view.seat_wind), (42, view.prevailing_wind),
                               (48, view.dealer)):
            if position is not None:
                ones.append(start + line * NUM_TILE_TYPES + position)
        for player, bonus in enumerate(view.bonus):
            for b in bonus:
                ones.append(start + (44 + player) * NUM_TILE_TYPES + b - FIRST_BONUS)
    grids.reshape(-1)[ones] = 1.0
    # Line 43. Rounded like the float16 numbers encode() makes, so the network sees exactly the same.
    grids[:, 43, :] = np.array([v.wall_left / WALL_SIZE for v in views], dtype=np.float16)[:, None]
    states = torch.from_numpy(grids)
    return states, states[:, 0] > 0
