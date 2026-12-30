"""
Squeeze the 49 x 34 input grid into 205 bytes, so that hundreds of thousands
of hands fit on the GPU at once.

Why this works: every line of the grid is only ever 0 or 1, except line 43
(tiles left in the wall / 148, the same number all along the line). So:
  - the 48 yes/no lines are stored as bits: 48 x 34 = 1,632 bits = 204 bytes
  - line 43 is stored as one byte: the number of tiles left (0-148)
Saved as float16 the grid takes 3,332 bytes, so this is about 16x smaller.

unpack_states() rebuilds exactly the same grid (as float32), batch by batch,
right before it goes into the network. The data files on disk don't change.
"""

import torch

from engine.tiles import WALL_SIZE

NUM_PLANES = 49
NUM_TILE_TYPES = 34
WALL_LINE = 43
BIT_LINES = [line for line in range(NUM_PLANES) if line != WALL_LINE]   # the 48 yes/no lines
NUM_BITS = len(BIT_LINES) * NUM_TILE_TYPES                              # 1,632
NUM_BYTES = NUM_BITS // 8                                               # 204
_BIT_VALUES = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)


def pack_states(states):
    """[N, 49, 34] grid (any float type) -> [N, 205] uint8."""
    n = states.shape[0]
    bits = (states[:, BIT_LINES] > 0.5).to(torch.uint8).reshape(n, NUM_BYTES, 8)
    packed_bits = (bits * _BIT_VALUES).sum(dim=2, dtype=torch.uint8)    # 8 bits -> 1 byte
    wall = (states[:, WALL_LINE, 0].float() * WALL_SIZE).round().to(torch.uint8)
    return torch.cat([packed_bits, wall[:, None]], dim=1)


def unpack_states(packed):
    """[N, 205] uint8 -> [N, 49, 34] float32, the same grid encode() made."""
    n = packed.shape[0]
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = (packed[:, :NUM_BYTES, None] >> shifts) & 1                   # 1 byte -> 8 bits
    states = torch.empty(n, NUM_PLANES, NUM_TILE_TYPES, device=packed.device)
    states[:, BIT_LINES] = bits.reshape(n, len(BIT_LINES), NUM_TILE_TYPES).float()
    states[:, WALL_LINE] = (packed[:, NUM_BYTES].float() / WALL_SIZE)[:, None]
    return states


def questions_as_tensors(batch, device):
    """A batch of questions from ml/tables.py as tensors on the CPU or the graphics card: states (packed, see
    unpack_states) and allowed (True/False per choice) with one line per question, and one number per question
    for network, hand, seat, tile, giver and rule. If the players asked for them, also dangers: a number per tile."""
    n = len(batch["hand"])
    columns = {"states": torch.frombuffer(bytearray(batch["states"]), dtype=torch.uint8).view(n, -1),
               "allowed": torch.frombuffer(bytearray(batch["allowed"]), dtype=torch.bool).view(n, -1)}
    for name in ("network", "hand", "seat", "tile", "giver", "rule"):
        columns[name] = torch.tensor(batch[name])
    if batch.get("dangers"):
        columns["dangers"] = torch.frombuffer(bytearray(batch["dangers"]), dtype=torch.uint8).view(n, -1)
    return {name: column.to(device) for name, column in columns.items()}


def load_packed(path, chunk=100_000):
    """Load a data file from collect_data.py with the states packed.
    The file is memory-mapped (read from disk as needed), so even a file bigger
    than your RAM can be loaded, a chunk of rows at a time."""
    data = torch.load(path, mmap=True)
    states = data["states"]
    packed = torch.cat([pack_states(states[i:i + chunk]) for i in range(0, len(states), chunk)])
    return (packed, data["masks"].bool().clone(), data["labels"].long().clone(),
            data["game_id"].long().clone())


def load_points(path):
    """The chips each row's seat won or lost in its hand (the value head's target),
    as float32. Files from before this column existed give None."""
    data = torch.load(path, mmap=True)
    return data["points"].float().clone() if "points" in data else None
