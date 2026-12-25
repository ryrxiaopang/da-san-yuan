"""
DefensiveBot: plays like GreedyBot until someone looks close to winning, then stops
throwing risky tiles.

In our rules the player who throws the winning tile pays for everybody, so not throwing
it is worth a lot.

  1. Does someone look close to winning?
     We can't see their hand, so we use two clues: how many sets they have on the table, and
     how few tiles are left in the wall (see DANGER_WALL).
  2. If not: play exactly like GreedyBot.
  3. If so, it depends on my own hand:
       ready (one tile away)     keep going, play like GreedyBot
       two tiles away            throw the safest tile that keeps me two tiles away
       further away              give up on the hand: throw the safest tile I have, and
                                 don't pong or kong any discards
     Wins are always taken.

How safe is a tile? The numbers in RISK were measured, not guessed: in 900 hands
between our bots we looked at every tile a player could have thrown, and counted how
often it would have given a ready opponent the win. In short:
  - a tile that opponent threw away themselves is almost always safe (0.5%)
  - honours are safe once one or two copies are visible
  - 1s and 9s are safer than middle tiles
  - the more copies you can already see, the safer
The bot itself only uses what its seat can see (PlayerView).
"""

from bots.greedy_bot import GreedyBot
from engine.game import PASS, WIN
from engine.shanten import shanten, useful_tiles
from engine.tiles import NUM_TILE_TYPES, counts_of, is_honour, number

# An opponent with this many sets on the table (0, 1, 2, 3+) looks close to winning once
# the wall is down to this many tiles. From the same 900 hands: from these points on, an
# opponent is ready about 30-40% of the time (0 sets), 30-50% (1 set), 30-75% (2 sets) or
# 75-90% (3 sets), and it keeps rising as the wall gets shorter.
DANGER_WALL = (30, 45, 65, 148)

# Chance (%) that a tile is the one a ready opponent is waiting for, by the kind of tile and
# how many copies I can't see (0, 1, 2 or 3).
RISK = {
    "honour": (0.0, 0.1, 1.2, 2.4),
    "1 or 9": (2.3, 2.0, 3.4, 4.6),
    "2 or 8": (1.7, 3.2, 3.9, 6.8),
    "3 or 7": (4.9, 5.2, 6.2, 8.0),
    "4 5 6": (3.5, 5.5, 5.9, 8.6),
}
THROWN_BY_THEM = 0.1          # risk is multiplied by this if that opponent threw the tile before
THROWN_BY_OTHERS = 0.6        # ... or by this if only someone else did


def kind_of(tile):
    if is_honour(tile):
        return "honour"
    return {1: "1 or 9", 9: "1 or 9", 2: "2 or 8", 8: "2 or 8", 3: "3 or 7", 7: "3 or 7"}.get(number(tile), "4 5 6")


class DefensiveBot(GreedyBot):
    name = "defensive"
    danger_wall = DANGER_WALL

    # ------------------------------------------------------------------ reading the table
    def dangerous_opponents(self, view):
        """Which opponents (1 = next, 2 = opposite, 3 = previous) look close to winning?"""
        return [p for p in (1, 2, 3)
                if view.wall_left <= self.danger_wall[min(self._sets_on_table(view.melds[p]), 3)]]

    @staticmethod
    def _sets_on_table(meld_tiles):
        """The view lists a player's meld tiles one after another: 3 per pong/chow, 4 per kong."""
        kongs = sum(1 for t in set(meld_tiles) if meld_tiles.count(t) == 4)
        return kongs + (len(meld_tiles) - 4 * kongs) // 3

    def risk(self, tile, view, opponents, seen):
        """Rough chance (%) that throwing `tile` gives one of these opponents the win."""
        total = 0
        for p in opponents:
            r = RISK[kind_of(tile)][4 - seen[tile]]
            if tile in view.discards[p]:
                r *= THROWN_BY_THEM
            elif any(tile in pile for pile in view.discards):
                r *= THROWN_BY_OTHERS
            total += r
        return total

    # ------------------------------------------------------------------ decisions
    def choose_discard(self, view):
        opponents = self.dangerous_opponents(view)
        counts = counts_of(view.hand)
        n_melds = len(view.my_melds)

        after = {}                                            # tile -> shanten once it's thrown
        for tile in range(NUM_TILE_TYPES):
            if counts[tile] > 0:
                counts[tile] -= 1
                after[tile] = shanten(counts, n_melds)
                counts[tile] += 1
        distance = min(after.values())
        if not opponents or distance == 0:
            return super().choose_discard(view)               # no danger, or I'm ready myself

        if distance == 1:
            choices = [t for t in after if after[t] == 1]     # stay two tiles away
        else:
            choices = list(after)                             # give up on the hand

        seen = counts_of(view.hand)
        for p in range(4):
            for t in view.melds[p] + view.discards[p]:
                seen[t] += 1

        def key(tile):                                        # safest first, then GreedyBot's order
            counts[tile] -= 1
            useful, _ = useful_tiles(counts, n_melds, self._available(counts, view))
            counts[tile] += 1
            return (self.risk(tile, view, opponents, seen), after[tile], -useful, tile)

        return min(choices, key=key)

    def _claim(self, view):
        if self.dangerous_opponents(view) and shanten(counts_of(view.hand), len(view.my_melds)) >= 2:
            return PASS                                       # giving up: keep my safe tiles
        return super()._claim(view)
