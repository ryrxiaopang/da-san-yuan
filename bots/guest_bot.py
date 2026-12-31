"""
GuestBot: a whole group of made-up players, each with its own style.

Why? A network that only plays against copies of itself learns habits that only work against copies of itself
(PROGRESS.md, 2026-12-31). At a real table everybody plays differently: fast or slow, careful or brave, some love
flushes, some chow everything, and everybody makes mistakes. So guests can sit at the training tables, and a test match
can have strangers: guests that the network has never met in its training.

    guest_0, guest_1, ...    one player each. The number decides the style, and the same number is always the same player
    guests                   for train_ppo.py --opponents: any of the guests 0 to 31, another one for every seat
    strangers                for evaluate.py --vs: three of the guests 100 to 131, other ones in every deal

What makes a style:
    step_cost      fast and cheap hands, or slow and big ones (see plan_bot.py)
    favourite      a kind of hand that they like more than they should, or None
    chow_margin    how much better their hand must get before they chow (some never chow)
    careful        some stop throwing risky tiles when somebody looks close to winning, earlier or later (defensive_bot.py)
    mistakes       how often they throw their second-best tile
    pass_wins      a few don't take a win of 1 tai early in the hand

Like all our bots they only use what their seat can see (PlayerView).
"""

import random

from bots.defensive_bot import DANGER_WALL, DefensiveBot
from bots.plan_bot import PlanBot
from engine.game import PASS, Action
from engine.shanten import shanten
from engine.tiles import counts_of

GUESTS = range(32)                 # they may sit at the training tables
STRANGERS = range(100, 132)        # only for tests: never train with them
FAVOURITES = (None, None, "half flush", "full flush", "all pongs", "ping hu")


def three_strangers(deal):
    """The names of the three strangers who play this deal."""
    return [f"guest_{number}" for number in random.Random(deal).sample(STRANGERS, 3)]


class GuestBot(PlanBot):
    def __init__(self, number):
        dice = random.Random(number)
        self.number, self.name = number, f"guest_{number}"
        self.step_cost = dice.uniform(1, 4)
        self.favourite, self.love = dice.choice(FAVOURITES), dice.uniform(0.5, 2)         # love: so many tai too much
        self.chows, self.chow_margin = dice.random() < 0.8, dice.uniform(0, 2)
        self.careful, earlier = None, dice.choice((None, None, -15, 0, 15))
        if earlier is not None:
            self.careful = DefensiveBot()                      # it tells them who looks dangerous, and which tile is the safest
            self.careful.danger_wall = [wall + earlier for wall in DANGER_WALL]
        self.mistakes = dice.uniform(0, 0.15)
        if dice.random() < 0.2:
            self.pass_wins_below, self.pass_wins_until = 2, 60

    def plans(self, counts, melds, view):
        """All plans for a hand (see plan_bot.py). The favourite kind counts as if it was worth more."""
        plans = super().plans(counts, melds, view)
        if self.favourite is None:
            return plans
        return [(name, distance, tai + self.love if name.startswith(self.favourite) else tai) for name, distance, tai in plans]

    def _worried(self, view, steps):
        """Does somebody look close to winning, while my own hand is at least so many tiles from ready?"""
        return self.careful is not None and self.careful.dangerous_opponents(view) \
            and shanten(counts_of(view.hand), len(view.my_melds)) >= steps

    def _own_turn(self, view):
        action = super()._own_turn(view)
        if action.kind != "discard":
            return action
        if self._worried(view, 1):
            return Action("discard", self.careful.choose_discard(view))
        return Action("discard", self._second_best(view, action.tile) if self._slips(view) else action.tile)

    def _claim(self, view):
        return PASS if self._worried(view, 2) else super()._claim(view)

    def _slips(self, view):
        """Do they make a mistake here? The dice only depend on the player and on what is on the table, so that the same hand
        can be played again in exactly the same way."""
        return random.Random(f"{self.number} {view.wall_left} {view.hand}").random() < self.mistakes

    def _second_best(self, view, best):
        """The tile that they throw when they overlook the best one."""
        after = self._values_after_discard(counts_of(view.hand), view.my_melds, view)
        del after[best]
        return max(after, key=after.get) if after else best
