"""
One table, 48 equal ways to look at it.

The three suits are worth the same: if all characters became dots and all dots became characters, nobody's chances
would change. The numbers of a suit can also be read backwards: 1 becomes 9, 2 becomes 8, and so on. A run stays a run,
a pong stays a pong. So there are 6 orders of the suits x 2 x 2 x 2 (each suit forwards or backwards) = 48 equal
views of every position, and the best move is the same in all of them.

A network doesn't know that. It has to learn every lesson again for every suit and for both directions, and it ends up
with habits that make no sense: turn all numbers around, and it throws another tile in a quarter of the cases.
There are two ways to use the equal views:
    playing     ask the network in several views and average its scores. Its random mistakes are different in every view,
                so they partly cancel out (average_scores)
    learning    show it the same position in another view each time (--equal-views in ml/train_ppo.py). What is true for
                one view is true for all of them, so the same hands teach it more

One very rare hand breaks this rule: "pure green" is only possible with the bamboo tiles 2, 3, 4, 6 and 8.

A view is just a number from 0 to 47, and 0 is the table as it is.
"""

import itertools

import torch

from engine.tiles import NUM_TILE_TYPES
from ml.decisions import FIRST_CHOW

NUM_VIEWS = 48
TILE_LINES = 41          # lines 0-40 of the input grid have one column per tile type. The other lines (winds, wall, bonus
#                          tiles, dealer) are not about suits and numbers, so they look the same in every view


def _make_views():
    """Three tables with one line per view:
    shown[view, place]     the real tile that this view shows at this place of the grid
    place[view, tile]      the other way round: where it shows this real tile
    turned[view, tile]     True if the numbers of this tile's suit are turned around"""
    shown, turned = [], []
    for backwards in itertools.product((False, True), repeat=3):               # for each suit: numbers turned around?
        for order in itertools.permutations(range(3)):                         # which real suit is shown as suit 0, 1, 2
            shown.append([9 * order[suit] + (8 - number if backwards[order[suit]] else number)
                          for suit in range(3) for number in range(9)] + list(range(27, NUM_TILE_TYPES)))
            turned.append([backwards[tile // 9] if tile < 27 else False for tile in range(NUM_TILE_TYPES)])
    shown = torch.tensor(shown)
    return shown, shown.argsort(dim=1), torch.tensor(turned)


SHOWN, PLACE, TURNED = _make_views()
# Eight views that together use every way to turn the suits around, each time with another order of the suits.
EIGHT_VIEWS = torch.tensor([6 * i + i % 6 for i in range(8)])


def eight_random_views():
    """Every way to turn the suits around once, each with a random order of the suits."""
    return 6 * torch.arange(8) + torch.randint(6, (8,))


def _choices(tiles, view, tile, count):
    """Extends a line of 34 tiles to all choices of ml/decisions.py (34, 37 or 40 of them).
    Pass, pong and kong stay the same. A chow with the lowest tile of a run (3 for 4-5) becomes one with the highest tile
    (7 for 6-5) if the suit is turned around, and the other way round."""
    if count == NUM_TILE_TYPES:
        return tiles
    others = torch.arange(NUM_TILE_TYPES, count, device=tiles.device).expand(len(tiles), -1)
    if count > FIRST_CHOW:
        turned = TURNED.to(view.device)[view, tile]
        others = torch.where((others >= FIRST_CHOW) & turned[:, None], 2 * FIRST_CHOW + 2 - others, others)
    return torch.cat([tiles, others], dim=1)


def show(states, allowed, tile, view):
    """N questions as they look in these views. states [N, 49, 34], allowed [N, 34, 37 or 40], tile [N] (the tile on
    offer, None if there are only discards), view [N]. Returns states, allowed, tile."""
    shown = SHOWN.to(view.device)[view]                                         # [N, 34]
    lines = states[:, :TILE_LINES].gather(2, shown[:, None].expand(-1, TILE_LINES, -1))
    allowed = allowed.gather(1, _choices(shown, view, tile, allowed.shape[1]))
    if tile is not None:
        tile = PLACE.to(view.device)[view, tile]
    return torch.cat([lines, states[:, TILE_LINES:]], dim=1), allowed, tile


def scores_in_view(network, states, allowed, tile, giver, view):
    """The network looks at every question in its view. Returns its scores for the REAL choices, like
    network.all_scores(states, allowed, tile, giver) (or like network(states, allowed) if tile is None)."""
    seen, may, seen_tile = show(states, allowed, tile, view)
    scores = network(seen, may) if tile is None else network.all_scores(seen, may, seen_tile, giver)
    return scores.gather(1, _choices(PLACE.to(view.device)[view], view, tile, scores.shape[1]))


def average_scores(network, states, allowed, tile, giver, views=EIGHT_VIEWS):
    """The average of the network's scores over these views, for every question."""
    n, k = len(states), len(views)
    def times(x):                                                               # every question k times in a row
        return None if x is None else x.repeat_interleave(k, dim=0)
    scores = scores_in_view(network, times(states), times(allowed), times(tile), times(giver),
                            views.to(states.device).repeat(n))
    return scores.view(n, k, -1).mean(dim=1)
