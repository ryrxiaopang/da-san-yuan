"""
One table, 2,304 equal ways to look at it.

The three suits are worth the same: if all characters became dots and all dots became characters, nobody's chances
would change. The numbers of a suit can also be read backwards: 1 becomes 9, 2 becomes 8, and so on. A run stays a run,
a pong stays a pong. So there are 6 orders of the suits x 2 x 2 x 2 (each suit forwards or backwards) = 48 equal
views of every position, and the best move is the same in all of them.

The honours have equal views too:
    winds       what counts is whose wind a tile is, not its name. Move all four winds on by one (East becomes South, ...),
                together with everybody's seat wind, the round wind and the flower numbers: 4 ways
    dragons     red, green and white are worth the same: 6 orders
    flowers     so are the two sets of four flowers: 2 orders
Together that makes 48 x 4 x 6 x 2 = 2,304 views.

A network doesn't know that. It has to learn every lesson again for every suit and for both directions, and it ends up
with habits that make no sense: turn all numbers around, and it throws another tile in a quarter of the cases.
There are two ways to use the equal views:
    playing     ask the network in several views and average its scores. Its random mistakes are different in every view,
                so they partly cancel out (average_scores)
    learning    teach a network the averaged scores (tools/teach_views.py), or build it so that it can't tell the views
                apart ("equalviews" in ml/model.py). What it learns in one view is then true in all of them

Two very rare hands break these rules: "pure green" is only possible with the bamboo tiles 2, 3, 4, 6 and 8 and the green
dragon, and only the dealer can win with the hand they were dealt.

A view is just a number, and 0 is the table as it is. The first 48 views only change the suits.
"""

import itertools

import torch

from engine.tiles import NUM_TILE_TYPES
from ml.decisions import FIRST_CHOW
from ml.model import ORDER_TILES

SUIT_VIEWS = 48
HONOUR_VIEWS = 4 * 6 * 2
NUM_VIEWS = SUIT_VIEWS * HONOUR_VIEWS
TILE_LINES = 43          # lines 0-42 of the input grid have one column per tile type
BONUS_LINES = slice(44, 48)      # bonus tiles, one line per player: 4 flowers, 4 flowers of the other set, 4 animals
DEALER_LINE = 48         # who deals: me, next, opposite, previous
# (Line 43, the wall, looks the same in every view.)


def _make_suit_views():
    """shown[view, place]: the real suited tile that this view shows at this place. turned[view, tile]: True if the numbers of
    this tile's suit are turned around."""
    shown, turned = [], []
    for backwards in itertools.product((False, True), repeat=3):               # for each suit: numbers turned around?
        for order in itertools.permutations(range(3)):                         # which real suit is shown as suit 0, 1, 2
            shown.append([9 * order[suit] + (8 - number if backwards[order[suit]] else number)
                          for suit in range(3) for number in range(9)])
            turned.append([backwards[tile // 9] if tile < 27 else False for tile in range(NUM_TILE_TYPES)])
    return torch.tensor(shown), torch.tensor(turned)


def _make_honour_views():
    """honours[view, place]: the real tile shown at the places 27-33. bonus[view, column] and dealer[view, column]: the real
    column of the lines with bonus tiles and with the dealer."""
    honours, bonus, dealer = [], [], []
    for swapped in (False, True):                                              # the two sets of flowers
        for order in itertools.permutations(range(3)):                         # which real dragon is shown as 1st, 2nd, 3rd
            for on in range(4):                                                # every wind moves on by this many seats
                winds = [(place - on) % 4 for place in range(4)]
                honours.append([27 + wind for wind in winds] + [31 + dragon for dragon in order])
                first, second = winds, [4 + wind for wind in winds]            # flower 1 belongs to East, flower 2 to South, ...
                bonus.append((second + first if swapped else first + second) + [8, 9, 10, 11])
                dealer.append([(place + on) % 4 for place in range(4)])        # the player whose wind is now called East
    return torch.tensor(honours), torch.tensor(bonus), torch.tensor(dealer)


_SUITS, TURNED = _make_suit_views()                      # one line per suit view
_HONOURS, BONUS_SHOWN, DEALER_SHOWN = _make_honour_views()       # one line per honour view
# For all views together: the real tile at every place, and the other way round: the place of every real tile.
SHOWN = torch.cat([_SUITS.repeat(HONOUR_VIEWS, 1), _HONOURS.repeat_interleave(SUIT_VIEWS, dim=0)], dim=1)
PLACE = SHOWN.argsort(dim=1)
# Eight views that together use every way to turn the suits around, each time with another order of the suits.
EIGHT_VIEWS = torch.tensor([6 * i + i % 6 for i in range(8)])


def random_views(n, device="cpu"):
    return torch.randint(NUM_VIEWS, (n,), device=device)


def eight_random_views():
    """Every way to turn the suits around once. The rest (orders of suits, winds, dragons and flowers) is random."""
    return 6 * torch.arange(8) + torch.randint(6, (8,)) + SUIT_VIEWS * torch.randint(HONOUR_VIEWS, (8,))


def all_suit_views():
    """All 48 views of the suits, each with a random view of the honours."""
    return torch.arange(SUIT_VIEWS) + SUIT_VIEWS * torch.randint(HONOUR_VIEWS, (SUIT_VIEWS,))


def _choices(tiles, view, tile, count):
    """Extends a line of 34 tiles to all choices of ml/decisions.py (34, 37 or 40 of them).
    Pass, pong and kong stay the same. A chow with the lowest tile of a run (3 for 4-5) becomes one with the highest tile
    (7 for 6-5) if the suit is turned around, and the other way round."""
    if count == NUM_TILE_TYPES:
        return tiles
    others = torch.arange(NUM_TILE_TYPES, count, device=tiles.device).expand(len(tiles), -1)
    if count > FIRST_CHOW:
        turned = TURNED.to(view.device)[view % SUIT_VIEWS, tile]
        others = torch.where((others >= FIRST_CHOW) & turned[:, None], 2 * FIRST_CHOW + 2 - others, others)
    return torch.cat([tiles, others], dim=1)


def show(states, allowed, tile, view):
    """N questions as they look in these views. states [N, 49 or 61, 34], allowed [N, 34, 37 or 40], tile [N] (the tile on
    offer, None if there are only discards), view [N]. Returns states, allowed, tile."""
    shown, honours = SHOWN.to(view.device)[view], view // SUIT_VIEWS                              # shown: [N, 34]
    seen = states.clone()
    seen[:, :TILE_LINES] = states[:, :TILE_LINES].gather(2, shown[:, None].expand(-1, TILE_LINES, -1))
    if states.shape[1] > DEALER_LINE + 1:                                                         # the order of the discards
        seen[:, ORDER_TILES] = states[:, ORDER_TILES].gather(2, shown[:, None].expand(-1, len(ORDER_TILES), -1))
    columns = BONUS_SHOWN.to(view.device)[honours]
    seen[:, BONUS_LINES, :12] = states[:, BONUS_LINES].gather(2, columns[:, None].expand(-1, 4, -1))
    seen[:, DEALER_LINE, :4] = states[:, DEALER_LINE].gather(1, DEALER_SHOWN.to(view.device)[honours])
    allowed = allowed.gather(1, _choices(shown, view, tile, allowed.shape[1]))
    if tile is not None:
        tile = PLACE.to(view.device)[view, tile]
    return seen, allowed, tile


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
