"""
NetworkBot: a trained network plays. It always decides the discards. Pongs and kongs are
decided by one of these (`claims`):

    "network"    the network itself (only if it was trained with a claim head)
    "greedy"     GreedyBot's fixed rule: pong/kong only valuable tiles or when it lowers
                 shanten, always declare own kongs. All networks before the claim head play this way.
    "balanced"   BalancedBot's rule: only if the hand is worth more afterwards
    "rule"       one of those two rules: the one this network started from (model.claim_rule)

Not given: the network if it has a claim head, otherwise "rule". Always a fixed rule: win when
allowed, never chow.

    bot = NetworkBot("bc_model.pt")
    action = bot.choose_action(view)

It also counts how often its discard matches what GreedyBot would have thrown
in the same spot (bot.agreement()), which is a direct check of behavioural cloning.

favourites() answers many questions in one go. Matches (tools/evaluate.py) use it, because the network needs
about as long for one question as for hundreds.
"""

import torch

from bots.greedy_bot import GreedyBot
from bots.plan_bot import BalancedBot
from engine.tiles import NUM_TILE_TYPES
from ml.decisions import fixed_move, move, questions, rule_choice
from ml.encode import encode
from ml.model import load_model

CLAIM_RULES = {"greedy": GreedyBot, "balanced": BalancedBot}


class NetworkBot:
    name = "net"

    def __init__(self, model_path, device="cpu", claims=None):
        self.model = load_model(model_path, device)   # any network train_bc.py saved, in play mode
        self.device = device
        self.greedy = GreedyBot()                     # to compare the discards with
        if claims is None:
            claims = "network" if getattr(self.model, "claim_head", None) is not None else "rule"
        if claims == "rule":
            claims = self.model.claim_rule
        self.claims = claims
        self.claim_rule = None if claims == "network" else CLAIM_RULES[claims]()
        self.discards = 0
        self.same_as_greedy = 0

    def choose_action(self, view):
        action = fixed_move(view)                     # a win, or nothing to decide
        if action is None:
            action = self.first_move(view, questions(view))
        if action.kind == "discard":
            self.discards += 1
            self.same_as_greedy += action.tile == self.greedy.choose_discard(view)
        return action

    def first_move(self, view, todo):
        """Ask these questions one by one until an answer gives a move ("no kong" on my turn doesn't)."""
        for question in todo:
            action = move(view, question, self.answer(view, question))
            if action is not None:
                return action

    def answer(self, view, question):
        """The network's favourite among the allowed answers (or the fixed rule's, see the top of this file)."""
        if question.is_claim() and self.claim_rule is not None:
            return rule_choice(self.claim_rule, view, question)
        state, _ = encode(view)                       # [None] = a batch of one
        return self.favourites(state[None].float(), torch.tensor([question.allowed]),
                               torch.tensor([question.tile]), torch.tensor([question.giver]))[0]

    def favourites(self, states, allowed, tiles, givers):
        """The network's favourite answer to each of N questions, as a list of choices (ml/decisions.py).
        states [N, 49, 34], allowed [N, 37], tiles [N] and givers [N]: tensors on the CPU or the graphics card."""
        states, allowed = states.to(self.device), allowed.to(self.device)
        with torch.no_grad():                         # we're only using the network, not training it
            if self.claims == "network":
                scores = self.model.all_scores(states, allowed, tiles.to(self.device), givers.to(self.device))
            else:                                     # only asked for discards: 34 choices are enough
                scores = self.model(states, allowed[:, :NUM_TILE_TYPES])
        return scores.argmax(dim=1).tolist()

    def agreement(self):
        """Share of discards where the network threw the same tile GreedyBot would have."""
        return self.same_as_greedy / self.discards if self.discards else 0.0
