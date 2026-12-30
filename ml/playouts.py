"""
Play many hands to the end, side by side, with one bot in all 4 seats.

    bot = NetworkBot("runs/r3_s2.pt")
    play_to_the_end(games, bot)                       # games: a list of running Game objects
    play_to_the_end(games, bot, at_discard=look)      # and call look(game, view) before every discard

A network needs about as long for one question as for a hundred, so all hands go on at the same time and
the network answers the questions of all hands at once.

Everybody plays exactly like NetworkBot does at the table (ml/test_playouts.py checks it): the network
answers the questions of ml/decisions.py. That is always "which tile do you throw?", and also "pass, pong,
kong or chow?" if the bot decides those itself. If not, fixed rules do (bot.rules).

ml/tables.py does the same for matches and training. But it deals new hands and only gives back the chips.
Here the hands have already started, and afterwards we want to see what happened in them.
"""

from functools import lru_cache

import torch

from engine.game import PASS
from engine.view import view_for
from ml.decisions import PASS_CHOICE, fixed_move, move, questions, rule_choice
from ml.encode import encode_bytes
from ml.packed import unpack_states


def next_question(game, bot):
    """Play on until the network has to decide something. Returns (what that player sees, the questions for
    it), or None if the hand is over."""
    while not game.is_over():
        seat = game.to_act()
        legal = game.legal_actions(seat)
        if legal[0].kind == "chow" and not bot.may_chow:                # nothing but a chow is possible: no need to look
            game.apply(seat, PASS, legal)
            continue
        view = view_for(game, seat, legal)
        action = fixed_move(view, bot.may_chow)                         # a win, or nothing to decide
        todo = questions(view, bot.may_chow) if action is None else []
        while action is None and todo[0].is_claim() and bot.claims != "network":          # fixed rules decide it
            action = move(view, todo[0], rule_choice(bot.rules, view, todo[0]))
            todo = todo[1:]
        if action is None:
            return view, todo
        game.apply(seat, action, legal)
    return None


def play_to_the_end(games, bot, at_discard=None):
    """Play all these hands until they are over. at_discard: a function that gets (game, view) every time
    somebody is about to throw a tile. view = what that player sees."""
    waiting = [(game, *found) for game in games if (found := next_question(game, bot))]
    while waiting:
        choices = favourite_choices(bot, [(view, todo[0]) for _, view, todo in waiting])
        hands, waiting = waiting, []
        for (game, view, todo), choice in zip(hands, choices):
            if choice == PASS_CHOICE and todo[0].can_chow() and bot.chows != "network":
                choice = rule_choice(bot.rules, view, todo[0])          # its own pongs and kongs, but a fixed chow rule
            action = move(view, todo[0], choice)
            if action is None:                                          # "no kong": on to this player's next question
                waiting.append((game, view, todo[1:]))
                continue
            if at_discard and action.kind == "discard":
                at_discard(game, view)
            game.apply(view.seat, action, view.legal)
            if found := next_question(game, bot):
                waiting.append((game, *found))


def favourite_choices(bot, asked):
    """The network's favourite answer (a choice, see ml/decisions.py) to every question. asked: (view, question) pairs."""
    questions_asked = [question for _, question in asked]
    return in_chunks(bot.favourites, input_grids([view for view, _ in asked]),
                     torch.tensor([question.allowed for question in questions_asked]),
                     torch.tensor([question.tile for question in questions_asked]),
                     torch.tensor([question.giver for question in questions_asked])).tolist()


def favourite_tile(bot, view):
    """The tile the bot would throw here."""
    return favourite_choices(bot, [(view, questions(view)[-1])])[0]     # the last question is about the discard


def input_grids(views):
    """The same grids as encode() in ml/encode.py makes, for many views at once: [views, 49, 34]."""
    packed = torch.frombuffer(bytearray(b"".join(encode_bytes(view) for view in views)), dtype=torch.uint8)
    return unpack_states(packed.view(len(views), -1)).half().float()    # half(): rounded like encode() does it


def in_chunks(network, *columns, chunk=256):
    """Let a network work through long columns of input, a chunk of lines at a time (on the CPU)."""
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16, enabled=likes_short_numbers()):
        return torch.cat([network(*lines) for lines in zip(*(column.split(chunk) for column in columns))])


@lru_cache
def likes_short_numbers():
    """Can this CPU calculate with 16-bit numbers (bfloat16)? Then a network runs about twice as fast, and it
    still picks the same tile 99.8% of the time. Other CPUs would get much slower."""
    can_do = getattr(torch.cpu, "get_capabilities", dict)()              # older PyTorch versions can't tell
    return bool(can_do.get("avx512_bf16") or can_do.get("amx_bf16"))
