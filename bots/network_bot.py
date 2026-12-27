"""
NetworkBot: a trained network plays. It always decides the discards. Pongs and kongs are
decided by one of these (`claims`):

    "network"    the network itself (only if it was trained with a claim head)
    "greedy"     GreedyBot's fixed rule: pong/kong only valuable tiles or when it lowers
                 shanten, always declare own kongs. All networks before the claim head play this way.
    "balanced"   BalancedBot's rule: only if the hand is worth more afterwards
    "rule"       one of those two rules: the one this network started from (model.claim_rule)

Not given: the network if it has a claim head, otherwise "rule".

Chows are decided by one of these (`chows`):

    "network"    the network itself (only if it was trained with a chow head)
    "never"      no chows. All networks before the chow head play this way.
    "balanced"   BalancedChowBot's rule: only if the hand is worth clearly more afterwards
    "rule"       one of those two rules: the one this network started from (model.chow_rule)

Not given: the network if it decides pongs and kongs itself and has a chow head, otherwise "rule".
Always a fixed rule: win when allowed.

    bot = NetworkBot("bc_model.pt")
    action = bot.choose_action(view)

It also counts how often its discard matches what GreedyBot would have thrown
in the same spot (bot.agreement()), which is a direct check of behavioural cloning.
"""

import torch

from bots.greedy_bot import GreedyBot
from bots.plan_bot import BalancedBot, BalancedChowBot
from ml.decisions import (NUM_CHOICES, PASS_CHOICE, WITHOUT_CHOW, FixedRules, fixed_move, move, questions,
                          rule_choice)
from ml.encode import encode
from ml.model import load_model

CLAIM_RULES = {"greedy": GreedyBot, "balanced": BalancedBot}
CHOW_RULES = {"never": None, "balanced": BalancedChowBot}


class NetworkBot:
    name = "net"

    def __init__(self, model_path, device="cpu", claims=None, chows=None):
        self.model = load_model(model_path, device)   # any network train_bc.py saved, in play mode
        self.device = device
        self.greedy = GreedyBot()                     # to compare the discards with
        if claims is None:
            claims = "network" if getattr(self.model, "claim_head", None) is not None else "rule"
        if claims == "rule":
            claims = self.model.claim_rule
        if chows is None:
            has_chow_head = getattr(self.model, "chow_head", None) is not None
            chows = "network" if claims == "network" and has_chow_head else "rule"
        if chows == "rule":
            chows = self.model.chow_rule
        if chows == "network" and claims != "network":
            raise ValueError("a network that decides chows has to decide pongs and kongs too: it is one question")
        self.claims, self.chows = claims, chows
        self.may_chow = chows != "never"
        claim_rule = None if claims == "network" else CLAIM_RULES[claims]
        chow_rule = None if chows == "network" else CHOW_RULES[chows]
        self.rules = FixedRules(claim_rule and claim_rule(), chow_rule and chow_rule())
        self.discards = 0
        self.same_as_greedy = 0

    def choose_action(self, view):
        action = fixed_move(view, self.may_chow)      # a win, or nothing to decide
        if action is None:
            action = self.first_move(view, questions(view, self.may_chow))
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
        """The network's favourite among the allowed answers (or the fixed rules', see the top of this file)."""
        if question.is_claim() and self.claims != "network":
            return rule_choice(self.rules, view, question)
        choice = self.network_answer(view, question)
        if choice == PASS_CHOICE and question.can_chow() and self.chows != "network":
            return rule_choice(self.rules, view, question)         # its own pongs and kongs, but a fixed chow rule
        return choice

    def network_answer(self, view, question):
        allowed = question.allowed[:NUM_CHOICES if self.chows == "network" else WITHOUT_CHOW]
        if allowed.count(True) == 1:                  # nothing to choose
            return allowed.index(True)
        state, mask = encode(view)
        state = state[None].float()                   # [None] = a batch of one
        with torch.no_grad():                         # we're only using the network, not training it
            if self.claims == "network":
                scores = self.model.all_scores(state, torch.tensor([allowed]),
                                               torch.tensor([question.tile]), torch.tensor([question.giver]))
            else:
                scores = self.model(state, mask[None])
        return int(scores.argmax(dim=1))

    def agreement(self):
        """Share of discards where the network threw the same tile GreedyBot would have."""
        return self.same_as_greedy / self.discards if self.discards else 0.0
