"""
Play many hands to the end, side by side, with one network in all 4 seats.

    play_to_the_end(games, network)                   # games: a list of running Game objects
    play_to_the_end(games, network, at_discard=look)  # and call look(game, view) before every discard

A network needs about as long for one grid as for a hundred, so all hands go on at the same time and the
network chooses all their discards at once.

Everybody plays like NetworkBot at the table: the network throws its favourite tile; wins, kongs and
pongs follow GreedyBot's fixed rules, and nobody chows. (ml/test_playouts.py checks that a hand goes
exactly like it does with 4 NetworkBots.) If the bot learns to decide more than its discards, change
fixed_rules() and next_discard() below.
"""

from functools import lru_cache

import numpy as np
import torch

from bots.greedy_bot import GreedyBot
from engine.game import Action
from engine.tiles import FIRST_BONUS, NUM_TILE_TYPES, WALL_SIZE
from engine.view import view_for
from ml.encode import NUM_PLANES


def fixed_rules(network):
    """The bot that decides wins, kongs and pongs when this network plays: GreedyBot, as in NetworkBot.
    A newer network may answer pongs and kongs itself (it has a "claim head") or follow another bot's rule.
    Played by GreedyBot's rules it would be a different bot, and all our numbers would be wrong without
    anybody noticing. So stop here instead."""
    if getattr(network, "claim_head", None) is not None or getattr(network, "claim_rule", "greedy") != "greedy":
        raise NotImplementedError("this network doesn't pong and kong by GreedyBot's rules, and ml/playouts.py "
                                  "can't play it like that yet")
    return GreedyBot()


def next_discard(game, rules):
    """Play on by the fixed rules (win, kong, pong, pass) until somebody has to throw a tile.
    Returns what that player sees, or None if the hand is over. rules: from fixed_rules()."""
    while not game.is_over():
        seat = game.to_act()
        view = view_for(game, seat)
        if view.phase == "turn" and all(action.kind == "discard" for action in view.legal):
            return view                                  # no win and no kong possible: choose a tile
        game.apply(seat, rules.choose_action(view))
    return None


def play_to_the_end(games, network, at_discard=None):
    """Play all these hands until they are over. at_discard: a function that gets (game, view) every time
    somebody is about to throw a tile. view = what that player sees."""
    rules = fixed_rules(network)
    waiting = [(game, next_discard(game, rules)) for game in games]
    while waiting := [(game, view) for game, view in waiting if view is not None]:
        for (game, view), tile in zip(waiting, favourite_tiles(network, [view for _, view in waiting])):
            if at_discard:
                at_discard(game, view)
            game.apply(view.seat, Action("discard", tile))
        waiting = [(game, next_discard(game, rules)) for game, _ in waiting]


def favourite_tiles(network, views):
    """The tile the network would throw, for every view."""
    return network_scores(network, *encode_many(views)).argmax(dim=1).tolist()


def network_scores(network, states, masks, chunk=256):
    """The network's score for every tile, for many grids at once."""
    device = next(network.parameters()).device
    with torch.inference_mode(), torch.autocast(device.type, torch.bfloat16, enabled=likes_short_numbers(device.type)):
        return torch.cat([network(s.to(device), m.to(device)).float().cpu()
                          for s, m in zip(states.split(chunk), masks.split(chunk))])


@lru_cache
def likes_short_numbers(device_type):
    """Can this chip calculate with 16-bit numbers (bfloat16)? Then the network runs about twice as
    fast, and it still picks the same tile 99.8% of the time. Other chips would get much slower."""
    if device_type == "cuda":
        return True
    can_do = getattr(torch.cpu, "get_capabilities", dict)()          # older PyTorch versions can't tell
    return bool(can_do.get("avx512_bf16") or can_do.get("amx_bf16"))


def encode_many(views):
    """
    The same grids and masks as encode() in ml/encode.py, for a list of views at once. About 5 times
    faster per view, because it only writes down where the 1s are instead of building 49 little lists.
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
