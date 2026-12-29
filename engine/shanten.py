"""
Shanten: how many tiles a hand is away from being ready to win.

    shanten = -1   the hand is already a winning shape
    shanten =  0   "ready": one more tile wins
    shanten =  1   two tiles away, and so on

How it's worked out (the standard method):
  Split the concealed tiles into
    - sets      (pong or chow)                         call the number m
    - partials  (two tiles that need one more: a pair,
                 4-5 waiting on 3/6, 4-6 waiting on 5)   call the number t
    - one pair kept as the hand's pair ("head")          p = 1 if there is one
  If the hand still needs n sets (4 minus melds already on the table):
      shanten = 2*n - 2*m - t - p,   counting at most n - m partials.
  Try every possible split and keep the smallest answer.

Thirteen Orphans is a special hand, so it gets its own small formula.
Seven pairs is not a winning hand in our rules, so it is not counted.

What makes it fast: no set mixes two suits. So every suit, and the honours, is split on its own (a "group"), and
then the groups are combined. The same small patterns come up again and again, so every step remembers its
answers (lru_cache).
"""

from functools import lru_cache

from engine.tiles import ORPHANS

# What a group of tiles can do is written as 10 numbers, its OPTIONS:
#     options[5 * p + m] = the most partial sets it can have next to p heads (0 or 1) and m sets (0 to 4),
#                          or -1 if it can't make that many heads and sets.
NO_TILES = (0,) + (-1,) * 9


# --------------------------------------------------------------------------
# One group of tiles
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def group_options(counts, pongs, runs):
    """All ways to split one suit (9 counts) or the honours (7 counts), as options (see above).
    pongs, runs: which kinds of sets are allowed. Honours have no runs, and a ping hu has no pongs."""
    first = next((i for i, c in enumerate(counts) if c > 0), None)
    if first is None:
        return NO_TILES

    results = [-1] * 10

    def keep(sub_counts, dp, dm, dt):
        """Remove some tiles, split the rest, and add (dp, dm, dt) to every result."""
        for place, t in enumerate(group_options(tuple(sub_counts), pongs, runs)):
            p, m = place // 5 + dp, place % 5 + dm
            if t >= 0 and p <= 1 and m <= 4:
                results[5 * p + m] = max(results[5 * p + m], min(t + dt, 4))

    c = list(counts)
    i = first

    # Leave one copy of this tile unused.
    c[i] -= 1
    keep(c, 0, 0, 0)
    c[i] += 1
    if pongs and c[i] >= 3:                          # pong
        c[i] -= 3
        keep(c, 0, 1, 0)
        c[i] += 3
    if c[i] >= 2:                                    # pair, used as the head ...
        c[i] -= 2
        keep(c, 1, 0, 0)
        if pongs:
            keep(c, 0, 0, 1)                         # ... or as a partial set
        c[i] += 2
    if runs:
        if i <= 6 and c[i + 1] > 0 and c[i + 2] > 0:     # chow
            c[i] -= 1; c[i + 1] -= 1; c[i + 2] -= 1
            keep(c, 0, 1, 0)
            c[i] += 1; c[i + 1] += 1; c[i + 2] += 1
        if i <= 7 and c[i + 1] > 0:                  # two in a row, e.g. 4-5
            c[i] -= 1; c[i + 1] -= 1
            keep(c, 0, 0, 1)
            c[i] += 1; c[i + 1] += 1
        if i <= 6 and c[i + 2] > 0:                  # with a gap, e.g. 4-6
            c[i] -= 1; c[i + 2] -= 1
            keep(c, 0, 0, 1)
            c[i] += 1; c[i + 2] += 1
    return tuple(results)


# --------------------------------------------------------------------------
# Several groups together
# --------------------------------------------------------------------------
@lru_cache(maxsize=50_000)
def _combine(a, b):
    """The options of two groups together (at most one head in total)."""
    results = [-1] * 10
    for p1, p2 in ((0, 0), (0, 1), (1, 0)):
        for m1 in range(5):
            for m2 in range(5 - m1):
                t1, t2, place = a[5 * p1 + m1], b[5 * p2 + m2], 5 * (p1 + p2) + m1 + m2
                if t1 >= 0 and t2 >= 0:
                    results[place] = max(results[place], min(t1 + t2, 4))
    return tuple(results)


@lru_cache(maxsize=50_000)
def _options_shanten(options, sets_needed):
    """Shanten of a hand with these options that still needs this many sets and a pair."""
    best = 8
    for place, t in enumerate(options):
        p, m = place // 5, place % 5
        if t >= 0 and m <= sets_needed:
            partials = min(t, sets_needed - m)
            best = min(best, 2 * sets_needed - 2 * m - partials - p)
    return best


def normal_groups(counts):
    """The 4 groups of a normal hand. A group is (its first tile, how many of each tile, pongs?, runs?)."""
    return [(0, counts[0:9], True, True), (9, counts[9:18], True, True), (18, counts[18:27], True, True),
            (27, counts[27:34], True, False)]


def _options_of(groups):
    options = NO_TILES
    for _, counts, pongs, runs in groups:
        options = _combine(options, group_options(counts, pongs, runs))
    return options


def shape_shanten(groups, sets_needed):
    """Shanten when only the tiles in these groups count, and only the kinds of sets they allow."""
    return _options_shanten(_options_of(groups), sets_needed)


def closer_tiles(groups, sets_needed):
    """The tiles that would lower shape_shanten if drawn. (One tile lowers it by 1 at most.)

    A drawn tile only changes its own group. So for each group: work out what the other groups can do together,
    and then try the tiles of this group."""
    now = shape_shanten(groups, sets_needed)
    closer = []
    for i, (first, counts, pongs, runs) in enumerate(groups):
        others = _options_of(groups[:i] + groups[i + 1:])
        closer += [first + t for t in _closer_in_group(counts, pongs, runs, others, sets_needed, now)]
    return closer


@lru_cache(maxsize=50_000)
def _closer_in_group(counts, pongs, runs, others, sets_needed, now):
    """Which tiles of this group (counted from 0) bring the shanten below `now`?
    others: the options of the rest of the hand."""
    closer = []
    for t, copies in enumerate(counts):
        if copies < 4:                                                  # there is no fifth copy
            one_more = counts[:t] + (copies + 1,) + counts[t + 1:]
            options = _combine(group_options(one_more, pongs, runs), others)
            if _options_shanten(options, sets_needed) < now:
                closer.append(t)
    return tuple(closer)


# --------------------------------------------------------------------------
# Thirteen Orphans, and a whole hand
# --------------------------------------------------------------------------
def orphans_shanten(counts):
    """Thirteen Orphans: one of each terminal and honour, plus a pair of any of them."""
    kinds = sum(1 for t in ORPHANS if counts[t] > 0)
    has_pair = any(counts[t] >= 2 for t in ORPHANS)
    return 13 - kinds - (1 if has_pair else 0)


def closer_to_orphans(counts):
    """The tiles that would lower orphans_shanten if drawn: the missing ones, or any of them while there is no pair."""
    has_pair = any(counts[t] >= 2 for t in ORPHANS)
    return [t for t in ORPHANS if counts[t] == 0 or not has_pair]


# Remembers recent answers. Kept fairly small: most hands are never seen twice, and a
# million entries would use about 1 GB of memory.
@lru_cache(maxsize=100_000)
def _shanten_cached(counts, n_melds):
    s = shape_shanten(normal_groups(counts), 4 - n_melds)
    if n_melds == 0:
        s = min(s, orphans_shanten(counts))
    return s


def shanten(counts, n_melds=0):
    """
    counts:  concealed tiles (34 numbers)
    n_melds: sets already on the table (pongs, chows, kongs)
    """
    return _shanten_cached(tuple(counts), n_melds)


def closer_to_winning(counts, n_melds=0):
    """The tiles that would lower shanten() if drawn, lowest tile number first."""
    counts = tuple(counts)
    now, groups = shanten(counts, n_melds), normal_groups(counts)
    closer = set()
    if shape_shanten(groups, 4 - n_melds) == now:
        closer.update(closer_tiles(groups, 4 - n_melds))
    if n_melds == 0 and orphans_shanten(counts) == now:
        closer.update(closer_to_orphans(counts))
    return sorted(closer)


def useful_tiles(counts, n_melds, available):
    """
    For a hand waiting to draw (13, 10, 7 ... concealed tiles): which tile types would
    lower the shanten if drawn, and how many copies of them could still come.
      available[t]: copies of tile t that might still be drawn (the caller decides
                    what it counts, e.g. 4 minus the copies the player holds itself)
    Returns (total copies, list of useful tile types).
    """
    useful = [t for t in closer_to_winning(counts, n_melds) if available[t] > 0]
    return sum(available[t] for t in useful), useful
