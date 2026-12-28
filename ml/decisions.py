"""
What the network is asked, and how its answer becomes a move.

Until now the network was only asked one kind of question: "which tile do you throw?". A
network with a claim head (see ml/model.py) is asked a second kind: "here is a tile. Pass,
pong or kong?". That question comes up in three situations:

    1. someone throws a tile and I hold two or three more of it    pass, pong (or kong)
    2. it's my turn and I hold all four of a tile                   pass or kong (concealed kong)
    3. it's my turn and I hold the fourth tile of my own pong       pass or kong (added kong)

Still fixed rules, never asked: win whenever it's allowed, and never chow.

Every answer is one number, a "choice":

    0-33   throw that tile
    34     pass  (on my own turn: no kong, just carry on and throw a tile)
    35     pong
    36     kong

`allowed` marks the choices that make sense for the question: only tiles from my hand when I
have to throw one, only pass/pong/kong when I'm offered a tile. So one network with 37
scores can answer both kinds of question, and a choice that isn't allowed is never picked.

Self-play training (ml/train_reinforce.py) and the bot at the table (bots/network_bot.py) both use
this file, so the network is asked exactly the same questions in training and in a real game.
"""

from dataclasses import replace
from typing import NamedTuple

from engine.game import PASS, WIN, Action
from engine.tiles import NUM_TILE_TYPES

PASS_CHOICE, PONG_CHOICE, KONG_CHOICE = 34, 35, 36
NUM_CHOICES = 37

PONG, TABLE_KONG = Action("pong"), Action("exposed_kong")


class Question(NamedTuple):
    allowed: list            # 37 x True/False: which choices may be picked
    tile: int = 0            # pong/kong question: the tile it is about
    giver: int = 0           # pong/kong question: who it comes from. 0 = me (a kong on my own turn),
                             #   1 = next player, 2 = opposite, 3 = previous player

    def is_claim(self):
        """True for a pong/kong question, False for "which tile do you throw?"."""
        return self.allowed[PASS_CHOICE]


def _question(choices, tile=0, giver=0):
    return Question([c in choices for c in range(NUM_CHOICES)], tile, giver)


def fixed_move(view):
    """The move, if the fixed rules already decide it. None = the network has to be asked."""
    if WIN in view.legal:
        return WIN                                      # always win
    if view.phase == "turn" or PONG in view.legal:      # (a kong from the table can always be a pong too)
        return None
    return PASS                                         # only a chow is possible (never), or a kong I can't rob


def questions(view):
    """Everything to ask about this view, in order. Ask one by one and stop at the first answer that
    gives a move: after "no kong" comes the next question. (Only call this if fixed_move is None.)"""
    if view.phase == "claim":
        choices = [PASS_CHOICE, PONG_CHOICE] + ([KONG_CHOICE] if TABLE_KONG in view.legal else [])
        return [_question(choices, view.offer_tile, view.offer_from)]
    kongs = [_question([PASS_CHOICE, KONG_CHOICE], a.tile) for a in view.legal if a.kind == "kong"]
    return kongs + [_question([a.tile for a in view.legal if a.kind == "discard"])]


def move(view, question, choice):
    """The engine's move for an answer, or None after "no kong" on my own turn (ask the next question)."""
    if choice < NUM_TILE_TYPES:
        return Action("discard", choice)
    if view.phase == "claim":
        return {PASS_CHOICE: PASS, PONG_CHOICE: PONG, KONG_CHOICE: TABLE_KONG}[choice]
    return Action("kong", question.tile) if choice == KONG_CHOICE else None


def rule_choice(bot, view, question):
    """How a rule-based bot (GreedyBot, BalancedBot) would answer a pong/kong question."""
    if view.phase == "turn":                            # show it only the kong this question is about
        view = replace(view, legal=[a for a in view.legal if a.kind != "kong" or a.tile == question.tile])
    return {"pong": PONG_CHOICE, "exposed_kong": KONG_CHOICE, "kong": KONG_CHOICE}.get(
        bot.choose_action(view).kind, PASS_CHOICE)
