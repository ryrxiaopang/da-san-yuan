"""
Fill in the tiles one player can't see.

A player sees their own hand, every tile thrown, every set on the table and every bonus tile
shown. Hidden are the other three hands and the order of the wall. The functions here make up
that hidden part, so a hand can be played on from the middle with "imagined" tiles:

    hands, wall = deal_unseen(view, rng)          # deal the unseen tiles at random
    game = imagined_game(view, hands, wall)       # a full Game that looks the same to this player

Nothing in this file ever receives the real Game, only a PlayerView. So the real hidden tiles
can't leak in, not even by mistake. (ml/read_hands.py makes better guesses than "at random".)
"""

from engine.game import RESERVE, Discard, Game, PlayerState
from engine.scoring import Meld
from engine.tiles import EAST, FIRST_BONUS, NUM_BONUS, NUM_TILE_TYPES, WALL_SIZE, counts_of, wind_tile
from engine.view import PlayerView


class Table:
    """
    Everything lying on the table, for the 4 ABSOLUTE seats. Start with an empty table and
    show it the events of a view's history one by one; it then knows what the table looked
    like at that moment.
    """

    def __init__(self, history=()):
        self.bonus = [[] for _ in range(4)]
        self.melds = [[] for _ in range(4)]          # Meld objects
        self.discards = [[] for _ in range(4)]       # Discard objects, also the claimed ones
        self.draws = [0, 0, 0, 0]
        self.turns = 0
        self.any_claim = False
        self.wall_left = WALL_SIZE
        self.last_thrower = None                     # who threw the most recent discard
        for event in history:
            self.see(event)

    def see(self, event):
        kind, seat, tile, self.wall_left = event
        if kind == "bonus":
            self.bonus[seat].append(tile)
        elif kind == "deal":
            self.draws[seat] = 1                     # the dealer starts with a 14th tile
        elif kind == "draw":
            self.draws[seat] += 1
        elif kind == "discard":
            self.turns += 1
            self.discards[seat].append(Discard(tile, turn=self.turns))
            self.last_thrower = seat
        elif kind == "concealed_kong":
            self.turns += 1
            self.melds[seat].append(Meld(kind, tile))
        elif kind == "added_kong":
            self.turns += 1
            for meld in self.melds[seat]:
                if meld.kind == "pong" and meld.tile == tile:
                    meld.kind = "added_kong"
        else:                                        # pong, exposed_kong or chow: takes the last discard
            self.any_claim = True
            self.discards[self.last_thrower][-1].claimed = True
            self.melds[seat].append(Meld(kind, tile, from_seat=self.last_thrower))

    def seen_by(self, seat, dealer, prevailing_wind):
        """What the player in `seat` sees right now, as a PlayerView. Their hand is left empty,
        because the table doesn't know it."""
        order = [(seat + k) % 4 for k in range(4)]
        return PlayerView(
            seat=seat, hand=[], my_melds=self.melds[seat],
            discards=[[d.tile for d in self.discards[s] if not d.claimed] for s in order],
            melds=[[t for m in self.melds[s] for t in m.tiles()] for s in order],
            bonus=[list(self.bonus[s]) for s in order],
            last_discard=None if self.last_thrower is None else self.discards[self.last_thrower][-1].tile,
            seat_wind=wind_tile((seat - dealer) % 4), prevailing_wind=prevailing_wind,
            wall_left=self.wall_left, dealer=(dealer - seat) % 4,
            phase="turn", offer_tile=None, offer_from=None, drawn=None, legal=[])


def unseen_tiles(view):
    """
    What this player can't see, as (counts, bonus):
      counts: 34 numbers, how many copies of each playing tile are still hidden somewhere
      bonus:  the flowers and animals nobody has shown. Those are always in the wall, because a
              player who draws one puts it face up straight away
    """
    seen = counts_of(view.hand)
    for player in range(4):
        for tile in view.discards[player] + view.melds[player]:
            seen[tile] += 1
    shown = {b for player_bonus in view.bonus for b in player_bonus}
    bonus = [b for b in range(FIRST_BONUS, FIRST_BONUS + NUM_BONUS) if b not in shown]
    return [4 - s for s in seen], bonus


def hidden_hand_sizes(view):
    """How many tiles the next, opposite and previous player hold in their hand."""
    table = Table(view.history)
    return [13 - 3 * len(table.melds[(view.seat + k) % 4]) for k in (1, 2, 3)]


def deal_unseen(view, rng):
    """
    Deal the unseen tiles completely at random. Returns (hands, wall):
      hands: 34 counts each for the next, opposite and previous player
      wall:  the other tiles, in the order they will be drawn
    rng is a numpy random generator.
    """
    counts, _ = unseen_tiles(view)
    pile = rng.permutation([t for t in range(NUM_TILE_TYPES) for _ in range(counts[t])]).tolist()
    hands, start = [], 0
    for size in hidden_hand_sizes(view):
        hands.append(counts_of(pile[start:start + size]))
        start += size
    return hands, wall_for(view, hands, rng)


def wall_for(view, hands, rng):
    """Whatever is neither visible nor in these three hands is in the wall, in random order."""
    counts, bonus = unseen_tiles(view)
    left = [counts[t] - sum(int(hand[t]) for hand in hands) for t in range(NUM_TILE_TYPES)]
    assert min(left) >= 0, "these hands use more copies of a tile than there are"
    wall = [t for t in range(NUM_TILE_TYPES) for _ in range(left[t])] + bonus
    assert len(wall) == view.wall_left, "the hidden tiles don't add up"
    return rng.permutation(wall).tolist()


def imagined_game(view, hands, wall):
    """
    A Game where `view.seat` is about to discard and sees exactly what `view` says, with these
    tiles in the three hidden hands and this wall. It can be played on like any other Game.
    """
    assert view.phase == "turn", "only for a player who is about to discard"
    table = Table(view.history)
    game = Game.__new__(Game)                        # skip __init__: it would deal new tiles
    game.dealer = (view.seat + view.dealer) % 4
    game.prevailing = view.prevailing_wind - EAST
    game.wall, game.front, game.back = list(wall), 0, len(wall)
    game.players = [PlayerState(bonus=table.bonus[s], melds=table.melds[s], discards=table.discards[s],
                                draws=table.draws[s]) for s in range(4)]
    for k, hand in enumerate([counts_of(view.hand), *hands]):
        game.players[(view.seat + k) % 4].hand = [int(c) for c in hand]
    game.turns = table.turns
    game.any_claim = table.any_claim
    game.last_draw = view.wall_left <= RESERVE
    game.log = list(view.history)
    game.result = None

    game.phase = "turn"
    game.current = view.seat
    game.drawn = view.drawn
    game.after_claim = view.history[-1].kind in ("pong", "chow")
    # These only matter for a win with the tile just drawn, and we are about to discard.
    game.after_kong, game.kongs_in_a_row, game.after_bonus = False, 0, False
    game.offer_tile = game.offer_from = None
    game.waiting, game.answers = [], {}
    return game
