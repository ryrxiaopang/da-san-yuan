"""
Read the other players' hands: guess the tiles I can't see from what everybody has done so far.

    hands = read_hands(view, reader, worlds=100, rng=rng)       # [100, 3, 34] tile counts

engine/imagine.py can deal the hidden tiles at random. But opponents don't hold random tiles: for
ten turns they threw away what they didn't need and kept what fits together. Dealt at random, they
look much further from winning than they are, and every discard of mine looks safer than it is.

The HAND READER is a second network that learned from self-play what players really hold in such a
position. (During training the true hands are the answers. Here it only gets a PlayerView.) It
fills in a hidden hand one tile at a time:

    "This player threw N, 9m, 1p, ... and holds 4s 5s and eleven tiles I don't know yet.
     How likely is each tile to be the next one?"  ->  pick one by chance  ->  ask again

Because every tile is picked with the tiles before it in mind, the hand fits together, like real
hands do. The next player is filled in first, then the opposite one, then the previous one, and a
tile that has been given out is gone for the others. Doing all this again gives another guess, so
100 "worlds" show how sure or unsure we can be about the hidden tiles.

The reader's input is the grid from ml/encode.py, seen from the chair of the player whose hand is
filled in, with a few extra lines (all numbers in these are divided by 25):
    0-3     the tiles filled in so far
    36-39   copies this player can't have any more: visible to me, or already given out
    49-52   when each player last threw this tile: 1 = with their first discard, 2 = second, ...
            (this player, next, opposite, previous)
    53      the last 12 discards at the table: 12 = the latest one, 11 = the one before, ...
    54      how many tiles still have to be filled in (the same number all along the line)
"""

from functools import lru_cache

import numpy as np
import torch

from engine.imagine import Table, hidden_hand_sizes, unseen_tiles
from engine.tiles import NUM_TILE_TYPES
from ml.encode import NUM_PLANES, encode_many

EXTRA_LINES = 6
READER_PLANES = NUM_PLANES + EXTRA_LINES
SCALE = 25


@lru_cache
def likes_short_numbers(device_type):
    """Can this chip calculate with 16-bit numbers (bfloat16)? Then the network runs about twice as
    fast, and it still picks the same tile 99.8% of the time. Other chips would get much slower."""
    if device_type == "cuda":
        return True
    can_do = getattr(torch.cpu, "get_capabilities", dict)()          # older PyTorch versions can't tell
    return bool(can_do.get("avx512_bf16") or can_do.get("amx_bf16"))


def network_scores(network, states, masks, chunk=256):
    """The network's score for every tile, for many grids at once."""
    device = next(network.parameters()).device
    with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=likes_short_numbers(device.type)):
        return torch.cat([network(s.to(device), m.to(device)).float().cpu()
                          for s, m in zip(states.split(chunk), masks.split(chunk))])


def opponents_chairs(view):
    """
    What the next, opposite and previous player see, without their hands. Returns
      grids:  [3, 49, 34], the usual grid with an empty hand
      timing: [3, 5, 34] whole numbers, lines 49-53 above
    """
    table = Table(view.history)
    dealer = (view.seat + view.dealer) % 4
    seats = [(view.seat + k) % 4 for k in (1, 2, 3)]
    grids, _ = encode_many([table.seen_by(seat, dealer, view.prevailing_wind) for seat in seats])
    timing = np.zeros((3, 5, NUM_TILE_TYPES), dtype=np.uint8)
    for i, seat in enumerate(seats):
        for player in range(4):
            for number, discard in enumerate(table.discards[(seat + player) % 4]):
                timing[i, player, discard.tile] = number + 1
    latest = sorted((d for pile in table.discards for d in pile), key=lambda d: d.turn)[-12:]
    for age, discard in enumerate(latest, start=13 - len(latest)):
        timing[:, 4, discard.tile] = age
    return grids, torch.from_numpy(timing)


def reader_input(grids, timing, hands, left):
    """
    Put everything together for the network.
      grids [n, 49, 34], timing [n, 5, 34]   from opponents_chairs()
      hands [n, 34]    tiles filled in so far
      left  [n, 34]    copies this player could still get
    The mask marks the tiles that are still possible. Line 54 is filled in by the caller.
    """
    states = torch.zeros(len(grids), READER_PLANES, NUM_TILE_TYPES, device=grids.device)
    states[:, :NUM_PLANES] = grids
    states[:, NUM_PLANES:-1] = timing / SCALE
    for k in range(4):                                   # line k: "at least k+1 copies"
        states[:, k] = (hands > k).float()
        states[:, 36 + k] = (4 - left > k).float()
    return states, left > 0


def reader_chances(reader_scores, left):
    """
    From the network's scores to a chance per tile. The number of copies left is multiplied in, so
    a network that knows nothing (all scores equal) deals the tiles completely at random.
    Returns logarithms: log(chance).
    """
    return torch.log_softmax(reader_scores + torch.log(left.float().clamp(min=1e-9)), dim=1)


def read_hands(view, reader, worlds, rng):
    """Guess the three hidden hands `worlds` times: tile counts [worlds, 3, 34] for the next,
    opposite and previous player."""
    grids, timing = opponents_chairs(view)
    left = torch.tensor(unseen_tiles(view)[0]).repeat(worlds, 1)
    rows = torch.arange(worlds)
    hands = torch.zeros(worlds, 3, NUM_TILE_TYPES, dtype=torch.int64)
    for player, size in enumerate(hidden_hand_sizes(view)):
        grid = grids[player].expand(worlds, -1, -1)
        time = timing[player].expand(worlds, -1, -1)
        for still_to_come in range(size, 0, -1):
            states, possible = reader_input(grid, time, hands[:, player], left)
            states[:, -1] = still_to_come / SCALE
            log_chance = reader_chances(network_scores(reader, states, possible), left)
            # Pick a tile by chance (the Gumbel trick: add the right kind of noise, take the highest).
            tile = (log_chance + torch.from_numpy(rng.gumbel(size=(worlds, NUM_TILE_TYPES)))).argmax(dim=1)
            hands[rows, player, tile] += 1
            left[rows, tile] -= 1
    return hands.numpy()
