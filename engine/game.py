"""
One hand of Singapore mahjong, played step by step.

How to drive a hand (this is all a bot loop needs):

    game = Game(dealer=0, prevailing=0, seed=1)
    while not game.is_over():
        seat = game.to_act()                    # whose decision is it?
        options = game.legal_actions(seat)      # everything that seat may do now
        game.apply(seat, options[0])            # do one of them
    print(game.result)

There are three kinds of decision ("phases"):
  "turn"   It's your turn: win (self-draw), declare a kong, or discard.
  "claim"  Someone discarded: win on it, pong, kong, chow, or pass.
           Only players with a real choice are asked; the others pass automatically.
           After everyone has answered, the claim priority decides:
           win > pong/kong > chow (and only the next player may chow).
  "rob"    Someone added a 4th tile to their pong: anyone who can win on that tile
           may "rob the kong"; otherwise pass.

One kind of win needs no decision: when the 8th flower is drawn and one player holds
all 8 (or holds the other 7), the hand ends at once. In very rare cases that is already
during the deal, so always check is_over() before asking to_act().

Rules follow RULES.md. Tiles are numbered as in engine/tiles.py.
"""

import random
from dataclasses import dataclass, field
from typing import NamedTuple

from engine.scoring import (
    MIN_TAI, Meld, Score, WinContext, flower_win_score, is_winning_shape, payments, score_hand,
)
from engine.tiles import (
    NUM_TILE_TYPES, WALL_SIZE, full_set, is_bonus, is_flower, number, tile_name,
)

RESERVE = 15          # the hand is a draw when this many live tiles are left


# --------------------------------------------------------------------------
# Small data types
# --------------------------------------------------------------------------
class Action(NamedTuple):
    """
    kind is one of:
      "discard"       tile = the tile thrown
      "kong"          tile = the tile (own turn: concealed kong, or adding to your own pong)
      "win"           self-draw on your turn, or winning on a discard / robbed kong
      "pong"          claim the discard as a pong
      "exposed_kong"  claim the discard as a kong (you hold the other 3)
      "chow"          tile = LOWEST tile of the run you make with the discard
      "pass"
    """
    kind: str
    tile: int = None

    def __str__(self):
        return self.kind if self.tile is None else f"{self.kind} {tile_name(self.tile)}"


PASS = Action("pass")
WIN = Action("win")
PONG, TABLE_KONG = Action("pong"), Action("exposed_kong")
# The actions with a tile, made only once. A hand needs hundreds of them. DISCARD[3] = Action("discard", 3), and so on.
DISCARD, KONG, CHOW = [[Action(kind, t) for t in range(NUM_TILE_TYPES)] for kind in ("discard", "kong", "chow")]
# RUNS[t]: the runs that tile t fits in. Each one is (its lowest tile, the two tiles I need for it besides t).
RUNS = [[] for _ in range(NUM_TILE_TYPES)]
for low in range(27):
    if number(low) <= 7:
        RUNS[low].append((low, low + 1, low + 2))
        RUNS[low + 1].append((low, low, low + 2))
        RUNS[low + 2].append((low, low, low + 1))


class Event(NamedTuple):
    """
    One thing everybody at the table saw happen (Game.log keeps them in order).
    kind is one of:
      "bonus"           tile = the flower or animal the seat put face up
      "deal"            the deal is finished; seat = the dealer
      "draw"            the seat now has a new tile in hand. Nobody else sees it, so tile is None
      "discard"         tile = the tile thrown
      "pong", "exposed_kong", "chow"       claimed the last discard (chow: tile = lowest of the run)
      "concealed_kong", "added_kong"       declared on their own turn
    """
    kind: str
    seat: int
    tile: int
    wall_left: int                                                     # tiles left in the wall afterwards


@dataclass
class Discard:
    tile: int
    claimed: bool = False        # later taken by someone (pong, chow, kong or win)
    just_drawn: bool = False     # the player threw the tile they had just drawn
    turn: int = 0                # turn counter when it was thrown (order across players)


@dataclass
class PlayerState:
    hand: list = field(default_factory=lambda: [0] * NUM_TILE_TYPES)   # concealed tile counts
    bonus: list = field(default_factory=list)                          # flowers / animals shown
    melds: list = field(default_factory=list)                          # Meld objects on the table
    discards: list = field(default_factory=list)                       # Discard objects, in order
    draws: int = 0                                                     # tiles drawn so far

    def hand_size(self):
        return sum(self.hand)

    def hand_tiles(self):
        return [t for t, count in enumerate(self.hand) if count for _ in range(count)]


@dataclass
class HandResult:
    winner: int = None           # seat, or None for a drawn hand
    discarder: int = None        # who threw the winning tile (None for self-draw or a draw)
    self_draw: bool = False
    score: Score = None
    deltas: list = field(default_factory=lambda: [0, 0, 0, 0])   # points won/lost per seat
    turns: int = 0


# --------------------------------------------------------------------------
# The hand
# --------------------------------------------------------------------------
class Game:
    def __init__(self, dealer=0, prevailing=0, seed=None, wall=None):
        """
        dealer:     seat (0-3) that deals and sits East
        prevailing: round wind, 0 = East ... 3 = North
        seed:       shuffle the wall with this seed (same seed = same hand)
        wall:       or give the exact wall order (148 tiles), e.g. for tests
        """
        if wall is None:
            wall = full_set()
            random.Random(seed).shuffle(wall)
        assert len(wall) == WALL_SIZE and sorted(wall) == sorted(full_set()), "not a full 148-tile wall"

        self.dealer = dealer
        self.prevailing = prevailing
        self.wall = list(wall)
        self.front = 0                  # next tile drawn normally
        self.back = WALL_SIZE           # replacement tiles are taken from the back (index back-1)
        self.players = [PlayerState() for _ in range(4)]
        self.turns = 0                  # counts own-turn actions (discards, kongs, self-draw wins)
        self.any_claim = False          # has anyone claimed a discard yet this hand?
        self.last_draw = False          # has the last live tile been drawn?
        self.log = []                   # everything the whole table has seen, in order (Event objects)
        self.result = None

        # Phase details (see the module docstring)
        self.phase = "turn"
        self.current = dealer           # "turn": whose turn it is
        self.drawn = None               # "turn": tile just drawn (None after a claim, or the dealer's first turn)
        self.after_kong = False         # "turn": the drawn tile is a kong replacement
        self.kongs_in_a_row = 0         # "turn": kongs this player made one after another, no discard between
        self.after_bonus = False        # "turn": the drawn tile replaced a flower or animal
        self.after_claim = False        # "turn": just ponged/chowed, so must discard
        self.offer_tile = None          # "claim"/"rob": the tile on offer
        self.offer_from = None          # "claim"/"rob": who threw / added it
        self.waiting = []               # "claim"/"rob": seats still to answer, in order
        self.answers = {}               # "claim"/"rob": seat -> Action

        self._deal()

    # ------------------------------------------------------------------ dealing and drawing
    def _deal(self):
        # Dealer takes 14 tiles, the others 13, from the front of the wall.
        to_show = [[], [], [], []]                    # bonus tiles each seat still has to set aside
        for i in range(4):
            seat = (self.dealer + i) % 4
            for _ in range(14 if i == 0 else 13):
                tile = self.wall[self.front]
                self.front += 1
                self._deal_tile(seat, tile, to_show)
        # Bonus tiles are set aside and replaced from the back, dealer first.
        for i in range(4):
            seat = (self.dealer + i) % 4
            while to_show[seat]:
                self._show_bonus(seat, to_show[seat].pop(0))
                if self.is_over():                    # a flower win during the deal
                    for s in range(4):                # the rest just show what they were dealt
                        self.players[s].bonus += to_show[s]
                    return
                self.back -= 1
                self._deal_tile(seat, self.wall[self.back], to_show)
        self.players[self.dealer].draws = 1
        self._note("deal", self.dealer)

    def _note(self, kind, seat, tile=None):
        """Write down something everybody at the table can see."""
        self.log.append(Event(kind, seat, tile, self.live_tiles()))

    def _deal_tile(self, seat, tile, to_show):
        """Put a dealt tile in a hand, or on the seat's list of bonus tiles to set aside."""
        if is_bonus(tile):
            to_show[seat].append(tile)
        else:
            self.players[seat].hand[tile] += 1

    def _show_bonus(self, seat, tile):
        """
        Set a bonus tile aside. If it is the 8th flower, the hand may end right here:
          - this player now holds all 8 flowers: they win, and everyone pays (like a self-draw);
          - another player holds the other 7: they rob it, and this player pays (like a robbed kong).
        """
        self.players[seat].bonus.append(tile)
        self._note("bonus", seat, tile)
        if not is_flower(tile):
            return
        flowers = [sum(is_flower(b) for b in p.bonus) for p in self.players]
        if flowers[seat] == 8:
            self._finish(seat, None, flower_win_score(robbed=False))
        elif 7 in flowers and flowers[seat] == 1:
            self._finish(flowers.index(7), seat, flower_win_score(robbed=True))

    def live_tiles(self):
        """Tiles left in the wall (front and back together)."""
        return self.back - self.front

    def draws_left(self):
        """How many more tiles can be drawn before the hand is a draw."""
        return max(0, self.live_tiles() - RESERVE)

    def _draw(self, seat, from_back):
        """
        Draw a tile for `seat`. Bonus tiles are set aside and replaced from the back.
        Returns the playing tile drawn, or None if there is none: the wall ran out (the hand
        is a draw) or the 8th flower ended the hand (then is_over() is already True).
        """
        self.after_bonus = False
        if self.live_tiles() <= RESERVE:
            return None
        if from_back:
            self.back -= 1
            tile = self.wall[self.back]
        else:
            tile = self.wall[self.front]
            self.front += 1
        while True:
            if self.live_tiles() <= RESERVE:
                self.last_draw = True
            if not is_bonus(tile):
                break
            self._show_bonus(seat, tile)
            if self.is_over() or self.live_tiles() <= RESERVE:
                return None
            self.after_bonus = True
            self.back -= 1
            tile = self.wall[self.back]
        self.players[seat].hand[tile] += 1
        self.players[seat].draws += 1
        self._note("draw", seat)
        return tile

    # ------------------------------------------------------------------ who acts
    def is_over(self):
        return self.phase == "over"

    def to_act(self):
        """The seat that must decide now, or None if the hand is over."""
        if self.phase == "turn":
            return self.current
        if self.phase in ("claim", "rob"):
            return self.waiting[0]
        return None

    def seat_wind(self, seat):
        """0 = East ... 3 = North. The dealer is always East."""
        return (seat - self.dealer) % 4

    # ------------------------------------------------------------------ winning
    def _win_context(self, seat, win_tile, self_draw):
        p = self.players[seat]
        first_turn = p.draws == 1 and not self.any_claim and len(p.discards) == 0
        return WinContext(
            seat_wind=self.seat_wind(seat),
            prevailing=self.prevailing,
            bonus=list(p.bonus),
            self_draw=self_draw,
            win_tile=win_tile,
            kong_replacement=self_draw and self.phase == "turn" and self.after_kong,
            kong_on_kong=self_draw and self.phase == "turn" and self.kongs_in_a_row >= 2,
            bonus_replacement=self_draw and self.phase == "turn" and self.after_bonus,
            robbing_kong=self.phase == "rob",
            last_tile=self.last_draw,
            heavenly=self_draw and first_turn and seat == self.dealer,
            earthly=self_draw and first_turn and seat != self.dealer,
        )

    def win_score(self, seat):
        """The Score if `seat` may win right now (at least MIN_TAI), else None."""
        p = self.players[seat]
        counts = list(p.hand)
        if self.phase in ("claim", "rob") and seat != self.offer_from:
            counts[self.offer_tile] += 1
        if not is_winning_shape(counts, len(p.melds)):       # most hands stop here, and this is quick to see
            return None
        if self.phase == "turn":
            if seat != self.current or self.after_claim:
                return None
            if self.drawn is not None:
                win_tiles = [self.drawn]
            else:
                # Dealer's dealt hand: any tile in it can count as the winning tile.
                win_tiles = [t for t in range(NUM_TILE_TYPES) if counts[t] > 0]
            best = None
            for w in win_tiles:
                s = score_hand(counts, p.melds, self._win_context(seat, w, True))
                if s is not None and (best is None or (s.tai, s.raw_tai) > (best.tai, best.raw_tai)):
                    best = s
        elif self.phase in ("claim", "rob") and seat != self.offer_from:
            best = score_hand(counts, p.melds, self._win_context(seat, self.offer_tile, False))
        else:
            return None
        if best is None or best.tai < MIN_TAI:
            return None
        return best

    # ------------------------------------------------------------------ legal moves
    def legal_actions(self, seat):
        """Everything `seat` may do right now (empty if it's not their decision)."""
        p = self.players[seat]
        actions = []

        if self.phase == "turn" and seat == self.current:
            if self.win_score(seat):
                actions.append(WIN)
            # A kong needs a replacement tile, so it's only allowed while tiles remain.
            if not self.after_claim and self.draws_left() > 0:
                my_pongs = [m.tile for m in p.melds if m.kind == "pong"]
                if my_pongs or 4 in p.hand:
                    actions += [KONG[t] for t, count in enumerate(p.hand) if count == 4 or count and t in my_pongs]
            actions += [DISCARD[t] for t, count in enumerate(p.hand) if count]

        elif self.phase == "claim" and seat != self.offer_from and seat not in self.answers:
            t = self.offer_tile
            if self.win_score(seat):
                actions.append(WIN)
            if p.hand[t] >= 2:
                actions.append(PONG)
            if p.hand[t] == 3 and self.draws_left() > 0:
                actions.append(TABLE_KONG)
            if seat == (self.offer_from + 1) % 4:                    # only the next player may chow
                actions += [CHOW[low] for low, a, b in RUNS[t] if p.hand[a] and p.hand[b]]
            actions.append(PASS)

        elif self.phase == "rob" and seat != self.offer_from and seat not in self.answers:
            if self.win_score(seat):
                actions.append(WIN)
            actions.append(PASS)

        return actions

    # ------------------------------------------------------------------ making moves
    def apply(self, seat, action, legal=None):
        """
        Carry out `action` for `seat`. Raises ValueError if it isn't legal.
        legal: what legal_actions(seat) says right now, if you have just asked for it (it is in every PlayerView).
               That saves working it out a second time.
        """
        if self.is_over():
            raise ValueError("the hand is over")
        if legal is None:
            legal = self.legal_actions(seat)
        if seat != self.to_act() or action not in legal:
            raise ValueError(f"seat {seat} can't {action} now")

        if self.phase == "turn":
            self._apply_turn(seat, action)
        else:
            self.answers[seat] = action
            self.waiting.pop(0)
            if not self.waiting:
                if self.phase == "claim":
                    self._resolve_claims()
                else:
                    self._resolve_rob()

    def _apply_turn(self, seat, action):
        p = self.players[seat]
        self.turns += 1
        if action.kind == "win":
            self._finish(seat, None, self.win_score(seat))
        elif action.kind == "discard":
            t = action.tile
            p.hand[t] -= 1
            p.discards.append(Discard(t, just_drawn=(t == self.drawn), turn=self.turns))
            self._note("discard", seat, t)
            self._open_window("claim", t, seat)
        elif action.kind == "kong":
            t = action.tile
            if p.hand[t] == 4:                                    # concealed kong
                p.hand[t] = 0
                p.melds.append(Meld("concealed_kong", t))
                self._note("concealed_kong", seat, t)
                self._replacement_draw(seat)
            else:                                                 # adding to own pong: can be robbed
                p.hand[t] -= 1
                self._note("added_kong", seat, t)
                self._open_window("rob", t, seat)

    def _open_window(self, phase, tile, from_seat):
        """Offer a tile to the other players. Only those with a real choice are asked."""
        self.phase = phase
        self.offer_tile = tile
        self.offer_from = from_seat
        self.answers = {}
        self.waiting = []
        for i in (1, 2, 3):
            s = (from_seat + i) % 4
            if self.legal_actions(s) != [PASS]:
                self.waiting.append(s)
        if not self.waiting:
            if phase == "claim":
                self._resolve_claims()
            else:
                self._resolve_rob()

    def _resolve_claims(self):
        t, frm = self.offer_tile, self.offer_from
        order = [(frm + i) % 4 for i in (1, 2, 3)]           # nearest after the discarder first
        # 1. A win beats everything.
        for s in order:
            if self.answers.get(s) == WIN:
                score = self.win_score(s)
                self.players[s].hand[t] += 1
                self.players[frm].discards[-1].claimed = True
                self._finish(s, frm, score)
                return
        # 2. Then pong or kong.
        for s in order:
            a = self.answers.get(s)
            if a is not None and a.kind in ("pong", "exposed_kong"):
                p = self.players[s]
                kong = a.kind == "exposed_kong"
                p.hand[t] -= 3 if kong else 2
                p.melds.append(Meld("exposed_kong" if kong else "pong", t, from_seat=frm))
                self._note("exposed_kong" if kong else "pong", s, t)
                self.players[frm].discards[-1].claimed = True
                self.any_claim = True
                if kong:
                    self._replacement_draw(s)
                else:
                    self._start_turn(s, drawn=None, after_claim=True)
                return
        # 3. Then chow, by the next player only.
        nxt = (frm + 1) % 4
        a = self.answers.get(nxt)
        if a is not None and a.kind == "chow":
            p = self.players[nxt]
            for x in (a.tile, a.tile + 1, a.tile + 2):
                if x != t:
                    p.hand[x] -= 1
            p.melds.append(Meld("chow", a.tile, from_seat=frm))
            self._note("chow", nxt, a.tile)
            self.players[frm].discards[-1].claimed = True
            self.any_claim = True
            self._start_turn(nxt, drawn=None, after_claim=True)
            return
        # 4. Nobody claimed: the next player draws.
        drawn = self._draw(nxt, from_back=False)
        if self.is_over():                                   # ended by the 8th flower
            return
        if drawn is None:
            self._finish(None, None, None)
        else:
            self._start_turn(nxt, drawn=drawn)

    def _resolve_rob(self):
        t, konger = self.offer_tile, self.offer_from
        for i in (1, 2, 3):
            s = (konger + i) % 4
            if self.answers.get(s) == WIN:
                score = self.win_score(s)
                self.players[s].hand[t] += 1
                self._finish(s, konger, score)               # the konger pays, like a discarder
                return
        # Nobody robbed: the pong becomes a kong and the konger draws a replacement.
        for m in self.players[konger].melds:
            if m.kind == "pong" and m.tile == t:
                m.kind = "added_kong"
                break
        self._replacement_draw(konger)

    def _replacement_draw(self, seat):
        drawn = self._draw(seat, from_back=True)
        if self.is_over():                                   # ended by the 8th flower
            return
        if drawn is None:
            self._finish(None, None, None)
        else:
            self._start_turn(seat, drawn=drawn, after_kong=True)

    def _start_turn(self, seat, drawn, after_kong=False, after_claim=False):
        self.phase = "turn"
        self.current = seat
        self.drawn = drawn
        self.after_kong = after_kong
        self.kongs_in_a_row = self.kongs_in_a_row + 1 if after_kong else 0
        if drawn is None:                                    # after a pong or chow nothing was drawn
            self.after_bonus = False
        self.after_claim = after_claim
        self.offer_tile = self.offer_from = None
        self.waiting, self.answers = [], {}

    def _finish(self, winner, discarder, score):
        deltas = payments(score.tai, winner, discarder) if winner is not None else [0, 0, 0, 0]
        self.result = HandResult(winner=winner, discarder=discarder,
                                 self_draw=winner is not None and discarder is None,
                                 score=score, deltas=deltas, turns=self.turns)
        self.phase = "over"

    # ------------------------------------------------------------------ checks
    def any_kong(self):
        """Does anyone hold a kong? (Decides whether the dealer stays after a drawn hand.)"""
        return any(m.is_kong() for p in self.players for m in p.melds)

    def tile_census(self):
        """
        Count every tile: in the wall, in hands, in melds, shown as bonus, or in discard piles.
        Returns a dict tile -> count. In a correct game every playing tile appears 4 times and
        every bonus tile once. (A tile being added to a pong is "in the air" during a rob.)
        """
        seen = {}

        def add(t):
            seen[t] = seen.get(t, 0) + 1

        for t in self.wall[self.front:self.back]:
            add(t)
        for p in self.players:
            for t in p.hand_tiles() + p.bonus:
                add(t)
            for m in p.melds:
                for t in m.tiles():
                    add(t)
            for d in p.discards:
                if not d.claimed:
                    add(d.tile)
        if self.phase == "rob":
            add(self.offer_tile)
        return seen


# --------------------------------------------------------------------------
# Dealer rule between hands (RULES.md "A full game")
# --------------------------------------------------------------------------
@dataclass
class TableState:
    """
    Who deals the next hand, and in which round.
      - The dealer stays (a "repeat") after winning, or after a drawn hand where nobody holds a kong.
      - Otherwise the deal passes to the next seat.
      - After the round's 4th dealer passes the deal, the round wind moves on (E -> S -> W -> N).
      - After the North round, a new game starts from the East round.
    """
    dealer: int = 0
    prevailing: int = 0
    dealer_number: int = 1        # 1-4: the round's first to fourth dealer
    repeat: int = 0               # 0 = this dealer's first hand, 1 = first repeat ...
    game_number: int = 1

    def next_hand(self, result, any_kong):
        dealer_stays = (result.winner == self.dealer) or (result.winner is None and not any_kong)
        if dealer_stays:
            self.repeat += 1
            return
        self.repeat = 0
        self.dealer = (self.dealer + 1) % 4
        self.dealer_number += 1
        if self.dealer_number > 4:
            self.dealer_number = 1
            self.prevailing += 1
            if self.prevailing > 3:
                self.prevailing = 0
                self.game_number += 1
