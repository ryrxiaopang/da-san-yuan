"""
The mahjong table of the live view (tools/live_view.py): the newest saved bot plays a practice hand, and
every step is written down, with how strongly the bot favoured each tile.

Training itself plays about 2,000 hands every few seconds, far too fast to watch. So this plays separate
hands with the newest save. They have their own walls, used by no training and no test.

Which save is the newest?
    NAME_100.pt         written at every check (often only every 100 rounds)
    NAME_resume.pt      written every 10 rounds, to carry on after a power cut
    NAME.pt             the finished bot

Careful with NAME_resume.pt. Training swaps in a new one every 10 rounds, and on Windows that swap FAILS, and
training crashes, if another program has the file open at that moment. So it is only read in the rounds
in between (see `safe_to_read`), and in one go: open, copy to memory, close.
"""

import io
import re
from collections import OrderedDict
from pathlib import Path

import torch

from bots.network_bot import NetworkBot
from engine.game import Game
from engine.view import view_for
from ml.decisions import NUM_CHOICES, WITHOUT_CHOW
from ml.encode import encode
from tools.evaluate import make_bot

FIRST_DEAL = 9_500_000        # walls used by nothing else
OUR_SEAT = 0                  # the bot we watch; the dealer changes, so it gets every seat wind
MIXED = ("balanced", "hightai", "defensive")

torch.set_num_threads(1)


# --------------------------------------------------------------------------
# Finding and loading the newest save
# --------------------------------------------------------------------------
def safe_to_read(last_round, every, last):
    """May NAME_resume.pt be read now? It is replaced at the end of rounds `every`, 2 x `every`, ... and of the
    last round. So only in the first half after a save: then the next one is many rounds (about a minute) away, and
    reading takes less than a second. `last_round` = the last finished round in the learning curve."""
    past = last_round % every
    return 1 <= past <= every // 2 and last_round <= last - every // 2


def newest_numbered(run):
    """The newest NAME_<round>.pt: (round, path), or (0, None)."""
    found = [(int(m[1]), p) for p in run.folder.glob(f"{run.name}_*.pt")
             if (m := re.fullmatch(re.escape(run.name) + r"_(\d+)\.pt", p.name))]
    found = [f for f in found if f[0] <= run.last_round()]          # a later round can only be from an earlier try
    return max(found, default=(0, None), key=lambda f: f[0])


def newest_save(run, have=None):
    """(round, file for load_model) of the newest save of this run.
    have: the round we already loaded; if there is nothing newer, returns (have, None)."""
    settings = run.settings()
    if run.finished():
        best, source = settings["iterations"], run.history.with_suffix(".pt")
    else:
        best, source = newest_numbered(run)
    resume = run.folder / f"{run.name}_resume.pt"
    every, start = settings["resume_every"], settings["init"]
    # Only when we know how often it is replaced, and only if it is newer than what we have.
    if not run.finished() and settings["known"] and start and resume.exists():
        saved_at = run.last_round() // every * every
        if saved_at > max(best, have or 0) and safe_to_read(run.last_round(), every, settings["iterations"]):
            copy = io.BytesIO(resume.read_bytes())
            saved = torch.load(copy, map_location="cpu")
            # The same file training would write: the starting network's description with the new weights.
            whole = dict(torch.load(start, map_location="cpu"), state_dict=saved["model"], value_head=False)
            best, source = saved["iteration"], io.BytesIO()
            torch.save(whole, source)
            source.seek(0)
    if have is not None and have >= best:
        return have, None
    if source is None and start:                            # nothing saved yet: still the bot it started from
        source = start
    if source is None:
        raise ValueError(f"{run.name} has not saved a bot yet")
    return best, source


# --------------------------------------------------------------------------
# A bot that tells what it is thinking
# --------------------------------------------------------------------------
def chances(bot, view, question, temperature):
    """{choice: probability} for the allowed answers. The same question NetworkBot asks its network, but as the
    probabilities used in training (scores / temperature), not only the favourite."""
    allowed = question.allowed[:NUM_CHOICES if bot.chows == "network" else WITHOUT_CHOW]
    state, mask = encode(view)
    state = state[None].float()
    with torch.no_grad():
        if bot.claims == "network":
            scores = bot.model.all_scores(state, torch.tensor([allowed]), torch.tensor([question.tile]),
                                          torch.tensor([question.giver]))
        else:
            scores = bot.model(state, mask[None])
    shares = torch.softmax(scores[0] / temperature, dim=0).tolist()
    return {choice: share for choice, share in enumerate(shares) if allowed[choice]}


class WatchedBot(NetworkBot):
    """Plays exactly like NetworkBot, and notes for every question how strongly it favoured each answer,
    and what the bot it started from (`start`) would have answered in the same spot."""

    def __init__(self, file, start=None, temperature=5.0):
        super().__init__(file)
        self.start, self.temperature, self.thoughts = start, temperature, []

    def answer(self, view, question):
        if not question.is_claim() or self.claims == "network":         # otherwise a fixed rule answers, not the network
            self.note(view, question)
        return super().answer(view, question)

    def note(self, view, question):
        now = chances(self, view, question, self.temperature)
        # Only comparable if the starting bot's network is asked the same kinds of questions.
        same = self.start and (self.start.claims, self.start.chows) == (self.claims, self.chows)
        before = chances(self.start, view, question, self.temperature) if same else {}
        pick = max(now, key=now.get)
        self.thoughts.append({
            "claim": question.is_claim(), "tile": question.tile if question.is_claim() else None,
            "pick": pick, "start_pick": max(before, key=before.get) if before else None,
            "options": [[c, round(p, 4), round(before[c], 4) if before else None]
                        for c, p in sorted(now.items(), key=lambda item: -item[1])]})


# --------------------------------------------------------------------------
# Playing one hand and writing it down
# --------------------------------------------------------------------------
def snapshot(game):
    """Everything on the table right now. (All 4 hands: the page shows the others only if you want.)"""
    thrown = [(d.turn, seat, d) for seat, p in enumerate(game.players) for d in p.discards]
    last = max(thrown, key=lambda t: t[0], default=(0, None, None))[2]
    return {
        "turn": game.to_act() if game.phase != "over" else None,
        "drawn": game.drawn if game.phase == "turn" else None,
        "wall": game.live_tiles(),
        "players": [{"hand": p.hand_tiles(), "bonus": list(p.bonus),
                     "melds": [[m.kind, m.tiles()] for m in p.melds],
                     "discards": [[d.tile, d is last] for d in p.discards if not d.claimed]}
                    for p in game.players]}


def play_hand(number, bots):
    """Play hand `number`. Returns the steps, each with the table and what happened."""
    game = Game(dealer=number % 4, prevailing=(number // 4) % 4, seed=FIRST_DEAL + number)
    steps = [dict(snapshot(game), did=None)]
    while not game.is_over():
        seat = game.to_act()
        view = view_for(game, seat)
        bots[seat].thoughts = []
        action = bots[seat].choose_action(view)
        if bots[seat].thoughts and seat == OUR_SEAT:         # first show what it is thinking about
            steps.append(dict(snapshot(game), did=None, thoughts=bots[seat].thoughts))
        game.apply(seat, action)
        if action.kind != "pass" or game.is_over():          # passing is not worth a step of its own
            steps.append(dict(snapshot(game), did={"seat": seat, "kind": action.kind, "tile": action.tile}))
    r = game.result
    return {"number": number, "dealer": game.dealer, "wind": game.prevailing, "steps": steps,
            "result": {"winner": r.winner, "discarder": r.discarder, "self_draw": r.self_draw, "chips": r.deltas,
                       "tai": r.score.tai if r.score else 0,
                       "patterns": [list(p) for p in r.score.patterns] if r.score else []}}


class Table:
    """Keeps the last few loaded bots, so a hand doesn't have to load them again."""

    def __init__(self, keep=2):
        self.keep, self.loaded = keep, OrderedDict()         # run id -> (round, bot, starting bot)

    def bot_of(self, run):
        round_, bot, start = self.loaded.pop(run.id, (None, None, None))
        settings = run.settings()
        newest, file = newest_save(run, round_)
        if file is not None:
            if start is None and settings["init"] and Path(settings["init"]).exists():
                start = NetworkBot(settings["init"])
            round_, bot = newest, WatchedBot(file, start, settings["temperature"])
        self.loaded[run.id] = (round_, bot, start)
        while len(self.loaded) > self.keep:
            self.loaded.popitem(last=False)
        return round_, bot, start

    def play(self, run, number, vs="balanced"):
        round_, bot, start = self.bot_of(run)
        if vs == "start" and start is None:                  # we don't know which bot it started from
            vs = "balanced"
        if vs == "start":
            others = [start] * 3
        else:
            others = [make_bot(name, None) for name in (MIXED if vs == "mixed" else ("balanced",) * 3)]
        hand = play_hand(number, [bot, *others])
        return dict(hand, run=run.id, round=round_, vs=vs, temperature=bot.temperature, has_start=start is not None)
