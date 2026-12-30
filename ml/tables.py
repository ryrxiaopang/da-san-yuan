"""
Many mahjong tables side by side, with networks in some of the seats.

A network needs about as long for one question as for hundreds of questions at once. So we play
hundreds of hands at the same time, and collect the questions:

  - Worker processes play the hands: the rules of the game, the rule-based bots and the input grid are
    ordinary Python. When a network has to decide something, that hand waits, and the worker goes on with
    the next one. When they are all waiting, it sends their questions to the main process.
  - The main process has the networks. It puts the questions of all workers together, lets the networks
    answer them (on the graphics card, if there is one), and sends the answers back.
  - Every worker has two groups of hands. While one group waits for its answers, the worker plays on with the
    other one. So the processor and the graphics card work at the same time, and not one after the other.

    tables = Tables(workers=14)
    results = tables.play(hands, answer)        # answer(questions) returns one choice per question
    tables.close()

Don't import PyTorch in this file, or in a file it imports. Every worker would load it too, and that takes
about 0.5 GB of memory per worker, and it reserves 1.4 GB.
"""

import multiprocessing
import sys
import threading
import traceback
import types
from typing import NamedTuple

from bots.defensive_bot import DefensiveBot
from bots.greedy_bot import GreedyBot
from bots.plan_bot import BalancedBot, BalancedChowBot, BalancedDiscardBot, HighTaiBot
from bots.random_bot import RandomBot
from engine.game import PASS, Game
from engine.tiles import NUM_TILE_TYPES
from engine.view import view_for
from ml.decisions import FixedRules, fixed_move, move, questions, rule_choice
from ml.encode import encode_bytes

SIDE_BY_SIDE = 500        # hands one worker plays at the same time (more = bigger batches, but more memory).
                          # Not many thousands: then the answers no longer fit into the connection to the
                          # worker, and both sides wait for each other forever
STYLE_BOTS = {b.name: b for b in (BalancedBot, BalancedChowBot, BalancedDiscardBot, HighTaiBot, DefensiveBot)}


class NetSeat(NamedTuple):
    """A player that is a network. The workers don't have the network, they only know its number."""
    network: int = 0             # which network: the main process can have several
    asked: bool = True           # who decides its pongs and kongs? True = the main process, False = the fixed rule ...
    rule: str = None             # ... of this rule-based bot (None = the rule is "never")
    chows: bool = False          # who decides its chows? True = the main process, False = the fixed rule ...
    chow_rule: str = None        # ... of this one (None = "never"), whenever the player doesn't want a pong or a kong
    tell_rule: bool = True       # when the main process decides: also tell it what these rules would answer (takes time)
    compare: bool = False        # also tell the main process which tile GreedyBot would throw
    dangers: bool = False        # also tell it on which tiles somebody would have won. That is hindsight: only for judging the
                                 # answers after the hand. The network must never see it


# ---------------------------------------------------------------------------
# In the workers
# ---------------------------------------------------------------------------
def fixed_rules(player, bots):
    """The fixed rules of a network player (a NetSeat) as one bot."""
    claims, chows = [name and bots(name, None) for name in (player.rule, player.chow_rule)]
    return FixedRules(claims, chows)


class Table:
    """One hand. It plays on by itself until a network has to answer something: `todo` then has the questions
    for that player (`view` is what the player sees), and answer() goes on from there."""

    def __init__(self, setup, players, bots):
        """setup: what Game() needs. players: 4 x a NetSeat or the name of a rule-based bot.
        bots: function that turns a name into a bot."""
        self.game = Game(**setup)
        self.players = [p if isinstance(p, NetSeat) else bots(p, setup["seed"]) for p in players]
        self.rules = [fixed_rules(p, bots) if isinstance(p, NetSeat) else None for p in players]
        self.never_chow = [seat for seat, p in enumerate(players) if isinstance(p, NetSeat) and not p.chows and p.chow_rule is None]
        self.view, self.todo = None, []
        self.play_on()

    def play_on(self):
        self.todo = []
        while not self.game.is_over():
            seat = self.game.to_act()
            player, legal = self.players[seat], self.game.legal_actions(seat)
            if legal[0].kind == "chow" and seat in self.never_chow:        # nothing but a chow is possible: no need to look
                self.game.apply(seat, PASS, legal)
                continue
            view = view_for(self.game, seat, legal)
            if not isinstance(player, NetSeat):
                self.game.apply(seat, player.choose_action(view), view.legal)
                continue
            action = fixed_move(view, player.chows)
            todo = questions(view, player.chows) if action is None else []
            while action is None and todo[0].is_claim() and not player.asked:
                action = move(view, todo[0], rule_choice(self.rules[seat], view, todo[0]))
                todo = todo[1:]
            if action is None:
                self.view, self.todo = view, todo
                return
            self.do(view, action)

    def answer(self, choice):
        action = move(self.view, self.todo[0], choice)
        if action is None:                                 # "no kong": on to this player's next question
            self.todo = self.todo[1:]
        else:
            self.do(self.view, action)
            self.play_on()

    def do(self, view, action):
        """Make this move. If the player passes and the main process doesn't decide its chows, the chow rule does."""
        if action == PASS and not self.players[view.seat].chows:
            action = self.rules[view.seat].chow_or_pass(view)
        self.game.apply(view.seat, action, view.legal)

    def rule_answer(self):
        """What the fixed rules would answer to a question about a pong, kong or chow. For a discard: the tile GreedyBot
        would throw. -1 if nobody wants to know."""
        seat, question = self.view.seat, self.todo[0]
        player = self.players[seat]
        if question.is_claim():
            return rule_choice(self.rules[seat], self.view, question) if player.tell_rule else -1
        return GreedyBot().choose_discard(self.view) if player.compare else -1

    def dangers(self):
        """One byte per tile for a question about a discard: the tai that somebody would win with if it was thrown now, 0 = nobody can
        (Game.tai_if_thrown). All 0 for a question about a pong or kong. Nothing at all if nobody wants to know."""
        if not self.players[self.view.seat].dangers:
            return b""
        return bytes(NUM_TILE_TYPES) if self.todo[0].is_claim() else bytes(self.game.tai_if_thrown(self.view.seat))


def play_hands(hands, conn):
    """Play all these hands, SIDE_BY_SIDE at a time. Returns {number of the hand: its HandResult}.
    The hands are in two groups that take turns: one group plays while the other one waits for its answers."""
    ready_made = {}

    def bots(name, seed):
        """Rule-based bots remember nothing between two moves, so one copy can sit at all tables.
        Only RandomBot needs its own dice for each hand."""
        if name == "random":
            return RandomBot(seed)
        if name not in ready_made:
            ready_made[name] = GreedyBot() if name == "greedy" else STYLE_BOTS[name]()
        return ready_made[name]

    to_play = [iter(hands[0::2]), iter(hands[1::2])]
    groups = [{}, {}]                                      # the tables of each group: {number of the hand: its table}
    asked = [None, None]                                   # the questions of each group that are with the main process
    results, turn = {}, 0
    while True:
        tables = groups[turn]
        if asked[turn]:                                    # this group gets its answers, and plays on
            for (_, table, _, _), choice in zip(asked[turn], conn.recv()):
                table.answer(choice)
        # Clear the tables where the hand is over, and start new hands there.
        for number in [n for n, table in tables.items() if not table.todo]:
            results[number] = tables.pop(number).game.result
        while len(tables) < SIDE_BY_SIDE // 2 and (hand := next(to_play[turn], None)) is not None:
            number, setup, players = hand
            table = Table(setup, players, bots)
            if table.todo:
                tables[number] = table
            else:                                          # over already, without asking a network
                results[number] = table.game.result
        # Now every hand of this group waits for a network. Ask everything in one go: one column per kind of information.
        waiting = asked[turn] = [(number, table, table.view, table.todo[0]) for number, table in tables.items()]
        if waiting:
            conn.send({"states": b"".join(encode_bytes(view) for _, _, view, _ in waiting),
                       "allowed": b"".join(bytes(question.allowed) for _, _, _, question in waiting),
                       "network": [table.players[view.seat].network for _, table, view, _ in waiting],
                       "hand": [number for number, _, _, _ in waiting],
                       "seat": [view.seat for _, _, view, _ in waiting],
                       "tile": [question.tile for _, _, _, question in waiting],
                       "giver": [question.giver for _, _, _, question in waiting],
                       "rule": [table.rule_answer() for _, table, _, _ in waiting],
                       "dangers": b"".join(table.dangers() for _, table, _, _ in waiting)})
        elif asked == [[], []]:                            # both groups have had their turn, and nothing is left
            return results
        turn = 1 - turn


def worker(conn):
    """One CPU core. Gets a list of hands, sends questions while it plays them, and the results at the end.
    It stops when the main process closes its end of the connection."""
    try:
        while True:
            hands = conn.recv()
            try:
                conn.send({"results": play_hands(hands, conn)})
            except (EOFError, OSError):
                raise                                      # the main process is gone, see below
            except Exception:                              # tell the main process, so that it doesn't wait forever
                conn.send({"error": traceback.format_exc()})
    except (EOFError, OSError):
        pass                                               # nobody at the other end any more: done


# ---------------------------------------------------------------------------
# In the main process
# ---------------------------------------------------------------------------
class Tables:
    """The workers, and the exchange of questions and answers with them."""

    def __init__(self, workers):
        """workers: CPU cores to use, one process each. 0 = play inside this process: slower, but it needs the
        least memory (for tests and small trials)."""
        self.workers = []                                  # one (connection, process) each
        kind = multiprocessing.Process if workers else threading.Thread
        # On Windows a new process first loads the main script again. The scripts that train load PyTorch,
        # and the workers don't need that. So hide the main script for a moment.
        main_script = sys.modules["__main__"]
        sys.modules["__main__"] = types.ModuleType("__main__")
        try:
            for _ in range(max(workers, 1)):
                ours, theirs = multiprocessing.Pipe()
                helper = kind(target=worker, args=(theirs,), daemon=True)
                helper.start()
                if workers:
                    theirs.close()                         # the worker has its own copy
                self.workers.append((ours, helper))
        finally:
            sys.modules["__main__"] = main_script

    def play(self, hands, answer, together=1, meanwhile=None):
        """Play these hands. Returns {number of the hand: its HandResult}.
        hands: list of (number, setup for Game(), 4 players), numbered 0, 1, 2, ... A player is a NetSeat or the
            name of a rule-based bot.
        answer: a function that gets a batch of questions, the columns of play_hands() put together, and returns a
            list with one choice (ml/decisions.py) for each.
        together: this many hands in a row go to the same worker. (Useful if they start with the same tiles:
            the bots remember some of their calculations.)
        meanwhile: other work for the main process, cut into small pieces (an iterator). It gets on with one piece whenever the
            answers have been sent, because then the workers have something to do."""
        for i, (conn, _) in enumerate(self.workers):
            conn.send([hand for hand in hands if hand[0] // together % len(self.workers) == i])
        playing, results = list(self.workers), {}
        while playing:
            asking = []
            for conn, helper in list(playing):
                message = self.receive(conn, helper)
                if "results" in message:                   # this worker has played all its hands
                    results.update(message["results"])
                    playing.remove((conn, helper))
                else:
                    asking.append((conn, message))
            if not asking:
                continue
            batch = {name: b"".join(m[name] for _, m in asking) for name in ("states", "allowed", "dangers")}
            for name in ("network", "hand", "seat", "tile", "giver", "rule"):
                batch[name] = [value for _, m in asking for value in m[name]]
            choices, start = answer(batch), 0
            for conn, message in asking:
                conn.send(choices[start:start + len(message["hand"])])
                start += len(message["hand"])
            if meanwhile is not None:
                next(meanwhile, None)                      # (None: nothing happens if there is no piece left)
        return results

    @staticmethod
    def receive(conn, helper):
        """The next message of this worker. Stops with an error if the worker is gone, instead of waiting forever."""
        while not conn.poll(1):                            # True as soon as there is a message
            if not helper.is_alive():
                raise RuntimeError("a worker process has died (is the memory full?)")
        message = conn.recv()
        if "error" in message:
            raise RuntimeError("a worker stopped:\n" + message["error"])
        return message

    def close(self):
        for conn, _ in self.workers:
            conn.close()
        for _, helper in self.workers:
            helper.join()
