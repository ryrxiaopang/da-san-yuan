"""
What the network is asked, and how its answer becomes a move.

At first the network was only asked one kind of question: "which tile do you throw?". A
network with a claim head (see ml/model.py) is asked a second kind: "here is a tile. Pass,
pong or kong?". That question comes up in three situations:

    1. someone throws a tile and I hold two or three more of it    pass, pong (or kong)
    2. it's my turn and I hold all four of a tile                   pass or kong (concealed kong)
    3. it's my turn and I hold the fourth tile of my own pong       pass or kong (added kong)

A network that also has a chow head is asked about chows too:

    4. the player before me throws a tile that makes a run          pass or chow, and which run
       with two of mine (4-5 and a 3 or 6, 4-6 and a 5, ...)

If one tile could be a pong as well as a chow, that is still one question, with all those answers.

Still a fixed rule, never asked: win whenever it's allowed. Without a chow head: never chow.

Every answer is one number, a "choice":

    0-33   throw that tile
    34     pass  (on my own turn: no kong, just carry on and throw a tile)
    35     pong
    36     kong
    37     chow, the offered tile is the lowest of the run     (a 3 for my 4-5)
    38     chow, the offered tile is in the middle              (a 5 for my 4-6)
    39     chow, the offered tile is the highest of the run    (a 6 for my 4-5)

`allowed` marks the choices that make sense for the question: only tiles from my hand when I
have to throw one, only pass/pong/kong/chow when I'm offered a tile. So one network with 37 scores
(40 with a chow head) can answer every kind of question, and a choice that isn't allowed is never picked.

Self-play training (ml/train_reinforce.py) and the bot at the table (bots/network_bot.py) both use
this file, so the network is asked exactly the same questions in training and in a real game.
"""

from dataclasses import replace
from typing import NamedTuple

from engine.game import CHOW, DISCARD, KONG, PASS, PONG, TABLE_KONG, WIN
from engine.tiles import NUM_TILE_TYPES

PASS_CHOICE, PONG_CHOICE, KONG_CHOICE = 34, 35, 36
FIRST_CHOW = 37                      # 37, 38, 39 = the offered tile is the lowest, middle, highest of the run
NUM_CHOICES = 40
WITHOUT_CHOW = FIRST_CHOW            # how many choices there are for a network that never chows


class Question(NamedTuple):
    allowed: list            # 40 x True/False: which choices may be picked
    tile: int = 0            # claim question: the tile it is about
    giver: int = 0           # claim question: who it comes from. 0 = me (a kong on my own turn),
                             #   1 = next player, 2 = opposite, 3 = previous player

    def is_claim(self):
        """True for "pass, pong, kong or chow?", False for "which tile do you throw?"."""
        return self.allowed[PASS_CHOICE]

    def can_chow(self):
        return any(self.allowed[FIRST_CHOW:])


def _question(choices, tile=0, giver=0):
    allowed = [False] * NUM_CHOICES
    for choice in choices:
        allowed[choice] = True
    return Question(allowed, tile, giver)


def chow_choice(action, tile):
    """The choice for an engine chow (which names the LOWEST tile of the run) of the offered tile."""
    return FIRST_CHOW + tile - action.tile


def can_chow(view):
    return any(a.kind == "chow" for a in view.legal)


def fixed_move(view, chow=False):
    """The move, if the fixed rules already decide it. None = the network has to be asked.
    chow: may this player chow? False = it never does, so it isn't asked."""
    if WIN in view.legal:
        return WIN                                      # always win
    if view.phase == "turn" or PONG in view.legal:      # (a kong from the table can always be a pong too)
        return None
    if chow and can_chow(view):
        return None
    return PASS                                         # only a chow is possible (never), or a kong I can't rob


def questions(view, chow=False):
    """Everything to ask about this view, in order. Ask one by one and stop at the first answer that
    gives a move: after "no kong" comes the next question. (Only call this if fixed_move is None.)"""
    if view.phase == "claim":
        choices = [PASS_CHOICE] + [c for c, a in ((PONG_CHOICE, PONG), (KONG_CHOICE, TABLE_KONG)) if a in view.legal]
        if chow:
            choices += [chow_choice(a, view.offer_tile) for a in view.legal if a.kind == "chow"]
        return [_question(choices, view.offer_tile, view.offer_from)]
    kongs = [_question([PASS_CHOICE, KONG_CHOICE], a.tile) for a in view.legal if a.kind == "kong"]
    return kongs + [_question([a.tile for a in view.legal if a.kind == "discard"])]


def move(view, question, choice):
    """The engine's move for an answer, or None after "no kong" on my own turn (ask the next question)."""
    if choice < NUM_TILE_TYPES:
        return DISCARD[choice]
    if view.phase == "claim":
        if choice >= FIRST_CHOW:
            return CHOW[question.tile - (choice - FIRST_CHOW)]
        return {PASS_CHOICE: PASS, PONG_CHOICE: PONG, KONG_CHOICE: TABLE_KONG}[choice]
    return KONG[question.tile] if choice == KONG_CHOICE else None


def rule_choice(bot, view, question):
    """How a rule-based bot (GreedyBot, BalancedBot, FixedRules below) would answer a claim question.
    The bot is only shown the kong this question is about, and only sees chows if they may be chosen."""
    def asked(action):
        return ((action.kind != "kong" or action.tile == question.tile)
                and (action.kind != "chow" or question.can_chow()))
    action = bot.choose_action(replace(view, legal=[a for a in view.legal if asked(a)]))
    if action.kind == "chow":
        return chow_choice(action, question.tile)
    return {"pong": PONG_CHOICE, "exposed_kong": KONG_CHOICE, "kong": KONG_CHOICE}.get(action.kind, PASS_CHOICE)


class FixedRules:
    """Two rule-based bots as one: pongs and kongs like `claims`. If that one passes, chows like `chows`.
    Either can be None: never."""

    def __init__(self, claims, chows):
        self.claims, self.chows = claims, chows

    def choose_action(self, view):
        action = self.claims.choose_action(view) if self.claims else PASS
        return self.chow_or_pass(view) if action == PASS else action

    def chow_or_pass(self, view):
        """What the chow rule does when this player doesn't want a pong or a kong."""
        if self.chows is None or not can_chow(view):
            return PASS
        return self.chows.choose_action(replace(view, legal=[a for a in view.legal if a.kind in ("chow", "pass")]))
