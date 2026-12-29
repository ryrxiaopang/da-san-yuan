"""
HighTaiBot and BalancedBot: two opponents with their own playstyle.

GreedyBot only asks "how close am I to winning?". These two bots also ask "and how
much would that hand be worth?". Both use the same steps:

  1. List the PLANS the hand could go for (any hand, half flush, full flush, all pongs,
     ping hu, thirteen orphans).
  2. For each plan, work out
         distance = how many tiles away the hand is (shanten, counting only the tiles
                    that fit the plan)
         tai      = roughly how much the finished hand would score (at most 5)
  3. value = tai - step_cost x distance
     and the best plan is the one with the highest value.

`step_cost` is the playstyle. It says how many tai one step of speed is worth:
  - small step_cost: happy to be slower if the hand gets bigger   -> HighTaiBot
  - middle:          weighs speed against tai                     -> BalancedBot
  - very large:      only speed counts, which is what GreedyBot does

Why tai minus distance? One more tai doubles the chips, and one more step away from
winning cuts the chance of winning by some factor. Doubling and halving become plus and
minus when you count in tai.

The bots only use what their seat can see (PlayerView). They never chow, like all our
other bots, except BalancedChowBot. HighTaiBot also passes on small wins early in the hand
(`pass_wins_below`).
"""

from bots.greedy_bot import GreedyBot
from engine.game import PASS, WIN, Action
from engine.scoring import MAX_TAI, Meld, WinContext, bonus_patterns, score_hand
from engine.shanten import (
    closer_tiles, closer_to_orphans, closer_to_winning, normal_groups, orphans_shanten, shanten, shape_shanten,
)
from engine.tiles import EAST, NUM_TILE_TYPES, counts_of, is_dragon, is_honour

IMPOSSIBLE = 99               # distance of a plan the hand can no longer reach


# --------------------------------------------------------------------------
# Distance to each plan (0 = ready, 1 = two tiles away, ... like shanten)
# --------------------------------------------------------------------------
def _flush_groups(counts, suit, honours_allowed):
    """The tiles that count for a flush (groups as in engine/shanten.py): one suit, and maybe the honours."""
    groups = normal_groups(counts)
    return [groups[suit], groups[3]] if honours_allowed else [groups[suit]]


def _runs_groups(counts, valued):
    """The tiles that count for ping hu: runs only, and a pair that isn't a dragon, my wind or the round wind."""
    plain_honours = tuple(0 if t in valued else counts[t] for t in range(27, 34))
    return [(0, counts[0:9], False, True), (9, counts[9:18], False, True), (18, counts[18:27], False, True),
            (27, plain_honours, False, False)]


def flush_distance(counts, n_melds, suit, honours_allowed):
    """Shanten when only one suit (and maybe honours) may be used; other tiles don't count."""
    return shape_shanten(_flush_groups(counts, suit, honours_allowed), 4 - n_melds)


def runs_distance(counts, valued, n_melds=0):
    """Shanten for ping hu: four runs and a pair that isn't a dragon, my wind or the round wind.
    n_melds: runs that are already on the table (chows)."""
    return shape_shanten(_runs_groups(counts, valued), 4 - n_melds)


def _pongs_and_pairs(counts, n_melds):
    """Returns (how many pongs are still missing, how many pairs I have)."""
    pongs = sum(1 for c in counts if c >= 3)
    return max(4 - n_melds - pongs, 0), sum(1 for c in counts if c == 2)


def pongs_distance(counts, n_melds):
    """Shanten when every set must be a pong."""
    missing, pairs = _pongs_and_pairs(counts, n_melds)
    return 2 * missing - min(pairs, missing + 1)             # one pair for each missing pong, one as the pair


def closer_to_plan(name, counts, n_melds, valued):
    """The tiles that would bring the hand one step closer to this plan (a name from PlanBot.plans) if drawn."""
    if name == "any hand":
        return closer_to_winning(counts, n_melds)
    if name == "thirteen orphans":
        return closer_to_orphans(counts)
    if name == "all pongs":                                   # a pair becomes a pong, or a single tile a pair
        missing, pairs = _pongs_and_pairs(counts, n_melds)
        return [t for t, c in enumerate(counts) if (c == 2 and missing > 0) or (c == 1 and pairs <= missing)]
    if name == "ping hu":
        return closer_tiles(_runs_groups(counts, valued), 4 - n_melds)
    kind, _, suit = name.split()                              # "half flush 0" or "full flush 0"
    return closer_tiles(_flush_groups(counts, int(suit), kind == "half"), 4 - n_melds)


# --------------------------------------------------------------------------
# The bot
# --------------------------------------------------------------------------
class PlanBot:
    """Shared by both bots; see the module docstring. Subclasses only set the numbers."""

    name = "plan"
    step_cost = 1.0           # how many tai one step of speed is worth
    pass_wins_below = 0       # don't take wins smaller than this many tai ...
    pass_wins_until = 0       # ... while more than this many tiles are left in the wall
    chows = False             # may it chow?
    chow_margin = 0.0         # ... and only if the hand gets better by more than this
    open_ping_hu_with_flower = 0.75    # tai to count for ping hu with chows on the table and a flower

    # ------------------------------------------------------------------ what is a hand worth?
    def plans(self, counts, melds, view):
        """All plans for these concealed tiles and melds: a list of (name, distance, tai)."""
        n = len(melds)
        valued = self._valued_tiles(view)
        concealed = not any(m.is_open() for m in melds)
        meld_tiles = [m.tile for m in melds]

        # Tai I already have, whatever the plan.
        bonus, bonus_scores, _ = bonus_patterns(view.bonus[0], view.seat_wind - EAST)
        have = sum(tai for _, tai in bonus)
        if concealed:
            have += 1                                         # men qing
        for tile, tai in valued.items():
            if tile in meld_tiles or counts[tile] >= 3:
                have += tai
            elif counts[tile] == 2:
                have += tai / 2                               # a pair: maybe a pong later

        c = tuple(counts)
        plans = [("any hand", shanten(c, n), have)]
        for s in range(3):
            in_suit = all(t // 9 == s for t in meld_tiles if not is_honour(t))
            if in_suit:
                plans.append((f"half flush {s}", flush_distance(c, n, s, True), have + 2))
                if not any(is_honour(t) for t in meld_tiles):
                    plans.append((f"full flush {s}", flush_distance(c, n, s, False), have + 5))
        chows = [m for m in melds if m.kind == "chow"]
        if not chows:
            plans.append(("all pongs", pongs_distance(c, n), have + 2))
        if n == 0:
            plans.append(("thirteen orphans", orphans_shanten(c), have + 5))
        if len(chows) == n and not bonus_scores:              # (also without any meld)
            # Worth 4, but only on a two-sided wait, which we can't promise: count 3.
            # With chows on the table and a flower (not my own number) it is worth only 1.
            ping_hu = 3 if concealed or not view.bonus[0] else self.open_ping_hu_with_flower
            plans.append(("ping hu", runs_distance(c, valued, n), have + ping_hu))
        return [(name, d, min(tai, MAX_TAI)) for name, d, tai in plans]

    @staticmethod
    def _valued_tiles(view):
        """Honours that score as a pong for me: {tile: tai}. My wind can also be the round wind."""
        valued = {t: 1 for t in range(27, 34) if is_dragon(t)}
        for wind in (view.seat_wind, view.prevailing_wind):
            valued[wind] = valued.get(wind, 0) + 1
        return valued

    def plan_value(self, distance, tai):
        value = tai - self.step_cost * distance
        if tai < 1:                                           # can't win yet: a tai must still be found,
            value -= self.step_cost * (1 - tai)               # which costs about one more step
        return value

    def best_value(self, counts, melds, view):
        return max(self.plan_value(d, tai) for _, d, tai in self.plans(counts, melds, view))

    # ------------------------------------------------------------------ discards
    def choose_discard(self, view):
        """Throw the tile that leaves the best plan. Ties: most tiles that would improve the
        hand, then the lowest tile number."""
        return self._best_discard(counts_of(view.hand), view.my_melds, view)[1]

    def _values_after_discard(self, counts, melds, view):
        """{tile: value of the hand after throwing it} for every tile in the hand."""
        after = {}
        for tile in range(NUM_TILE_TYPES):
            if counts[tile] > 0:
                counts[tile] -= 1
                after[tile] = self.best_value(counts, melds, view)
                counts[tile] += 1
        return after

    def _best_discard(self, counts, melds, view):
        """Returns (value of the hand after the best discard, the tile)."""
        after = self._values_after_discard(counts, melds, view)
        best = max(after.values())
        tied = [t for t, v in after.items() if v == best]
        if len(tied) == 1:
            return best, tied[0]

        unseen = self._unseen(view)

        def improving(tile):
            """How many unseen tiles would raise the value of the hand after throwing `tile`?"""
            counts[tile] -= 1
            total = sum(unseen[t] for t in self._better_draws(counts, melds, view))
            counts[tile] += 1
            return total

        return best, max(tied, key=lambda t: (improving(t), -t))

    def _better_draws(self, counts, melds, view):
        """The tiles that would make this hand worth more if drawn.

        Trying all 34 tiles with every plan would be slow. But one tile brings a plan at most one step closer. So
        first find the plans that would beat what the hand is worth now if they were one step closer. Then only
        the tiles that bring one of those plans closer can help."""
        plans, valued = self.plans(counts, melds, view), self._valued_tiles(view)
        now = max(self.plan_value(distance, tai) for _, distance, tai in plans)
        better = set()
        for name, distance, tai in plans:
            if self.plan_value(distance - 1, tai) > now:
                better.update(closer_to_plan(name, tuple(counts), len(melds), valued))
        for t in valued:                                      # a pair or pong of these also adds tai: really try them
            if counts[t] in (1, 2) and t not in better:
                counts[t] += 1
                if self.best_value(counts, melds, view) > now:
                    better.add(t)
                counts[t] -= 1
        return better

    @staticmethod
    def _unseen(view):
        """Copies of each tile I can't see: 4 minus my hand, all melds and all discards."""
        seen = counts_of(view.hand)
        for player in range(4):
            for t in view.melds[player] + view.discards[player]:
                seen[t] += 1
        return [4 - s for s in seen]

    # ------------------------------------------------------------------ all decisions
    def choose_action(self, view):
        if WIN in view.legal and self._take_win(view):
            return WIN
        if view.phase == "turn":
            return self._own_turn(view)
        if view.phase == "claim":
            return self._claim(view)
        return PASS

    def _own_turn(self, view):
        counts = counts_of(view.hand)
        value, tile = self._best_discard(counts, view.my_melds, view)
        for action in view.legal:                             # a kong is a free extra draw ...
            if action.kind == "kong" and self._kong_value(counts, action.tile, view) >= value:
                return action                                 # ... unless it breaks up the hand
        return Action("discard", tile)

    def _kong_value(self, counts, tile, view):
        counts = list(counts)
        if counts[tile] == 4:
            counts[tile] = 0
            melds = view.my_melds + [Meld("concealed_kong", tile)]
        else:                                                 # added to my own pong
            counts[tile] -= 1
            melds = view.my_melds
        return self.best_value(counts, melds, view)

    def _claim(self, view):
        """Kong or pong only if the hand is worth more afterwards (faster, bigger, or both)."""
        tile = view.offer_tile
        counts = counts_of(view.hand)
        now = self.best_value(counts, view.my_melds, view)
        if Action("exposed_kong") in view.legal:
            left = list(counts)
            left[tile] -= 3
            if self.best_value(left, view.my_melds + [Meld("exposed_kong", tile)], view) > now:
                return Action("exposed_kong")
        if Action("pong") in view.legal:
            left = list(counts)
            left[tile] -= 2
            if max(self._values_after_discard(left, view.my_melds + [Meld("pong", tile)], view).values()) > now:
                return Action("pong")
        if self.chows:
            gains = {action: gain for action, gain in self.chow_gains(view).items() if gain > self.chow_margin}
            if gains:
                return max(gains, key=gains.get)
        return PASS

    def chow_gains(self, view):
        """For every chow I could make: how much more is my hand worth after it (and after the best discard)?"""
        counts, gains = counts_of(view.hand), {}
        now = self.best_value(counts, view.my_melds, view)
        for action in view.legal:
            if action.kind == "chow":
                left = list(counts)
                for t in (action.tile, action.tile + 1, action.tile + 2):
                    if t != view.offer_tile:
                        left[t] -= 1
                after = self._values_after_discard(left, view.my_melds + [Meld("chow", action.tile)], view)
                gains[action] = max(after.values()) - now
        return gains

    # ------------------------------------------------------------------ is this win big enough?
    def _take_win(self, view):
        if view.wall_left <= self.pass_wins_until:
            return True                                       # late in the hand: take anything
        return win_tai(view) >= self.pass_wins_below


def win_tai(view):
    """Tai of the win on offer. (Rare extras such as a kong replacement are not in the
    PlayerView, so this can be 1 too low; a win the rules allow is always worth at least 1.)"""
    counts = counts_of(view.hand)
    self_draw = view.phase == "turn"
    if not self_draw:
        counts[view.offer_tile] += 1
    if self_draw and view.drawn is None:
        return MAX_TAI                                        # the dealer's dealt hand: heavenly hand
    context = WinContext(seat_wind=view.seat_wind - EAST, prevailing=view.prevailing_wind - EAST,
                         bonus=view.bonus[0], self_draw=self_draw,
                         win_tile=view.drawn if self_draw else view.offer_tile,
                         robbing_kong=view.phase == "rob")
    score = score_hand(counts, view.my_melds, context)
    return max(1, score.tai)


class BalancedBot(PlanBot):
    """Weighs speed against tai. Takes every win."""
    name = "balanced"
    step_cost = 2.0           # 1.5, 2 and 3 scored the same on practice deals; 1 was worse


class BalancedChowBot(BalancedBot):
    """BalancedBot that also chows, if its hand is worth clearly more afterwards.

    Why "clearly"? Passing isn't giving up: I'm next, so I draw a tile myself, and that may help just as
    much. A margin of 1.5 leaves the chows that bring the hand a full step closer without costing a tai, so
    mostly those of a hand that is already open. Tried on 1,000 practice hands, every chow played out both
    ways: those bring +1.7 chips each, the ones that open a closed hand and cost its tai -0.8."""
    name = "balanced_chow"
    chows = True
    chow_margin = 1.5


class BalancedDiscardBot(BalancedBot):
    """BalancedBot's discards, but GreedyBot's fixed rules for wins, kongs and pongs.

    This is the teacher for the balanced clone. Our networks only decide discards, and the
    rest of their moves follow GreedyBot's rules, so the teacher has to play that way too:
    then the hands the clone learns from look like the hands it will meet when it plays."""
    name = "balanced_discards"

    def __init__(self):
        self.rules = GreedyBot()

    def choose_action(self, view):
        action = self.rules.choose_action(view)
        if action.kind != "discard":
            return action
        return Action("discard", self.choose_discard(view))


class HighTaiBot(PlanBot):
    """Goes for big hands even if they are slower."""
    name = "hightai"
    step_cost = 0.7
    pass_wins_below = 3
    pass_wins_until = 50
