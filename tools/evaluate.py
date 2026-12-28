"""
Duplicate evaluation: is bot A really better than bot B, or just luckier?

    python tools/evaluate.py --bot net --model bc_model.pt --vs greedy --deals 2000 --workers 14
    python tools/evaluate.py --bot net --model runs/reinforce.pt --vs net:bc_model.pt --deals 2000 --workers 14
                                                        (one network against 3 copies of another)
    python tools/evaluate.py --bot net --vs greedy,balanced,defensive --deals 2000 --workers 14
                                                        (a mixed table: three different bots)
    python tools/evaluate.py --bot net:runs/claims.pt --vs net-rule:runs/claims.pt --deals 2000 --workers 14
                                                        (what do its own pongs and kongs bring? The same
                                                        network against itself with the fixed pong/kong rule)

Why "duplicate"?
    In mahjong most of the result is luck: who gets the good tiles. Playing more
    hands shrinks that luck only slowly. Duplicate mahjong (like duplicate bridge)
    removes most of it: every deal (one shuffled wall, one dealer, one round wind)
    is played 4 times, and each time the bot we are testing sits in a different
    seat, with the baseline bot in the other three. Over the 4 plays the tested
    bot has held every hand of that deal once, good and bad, so the luck of the
    deal cancels out. What is left is how differently it played.

    Score for one deal = the tested bot's chips, averaged over its 4 seats.
    If the tested bot plays exactly like the baseline, all 4 plays are the same
    game, the 4 seats' chips add up to 0 (mahjong is zero-sum), and the score is
    exactly 0. So 0 means "level with the baseline", and positive means better.

    At a mixed table (3 different baseline bots) the 4 rotations are never the same
    game. A positive score then means: wins chips at this table on average.

Report:
    chips per hand with a 95% confidence interval (CI): the range the true
    average very likely lies in. If the CI includes 0, we can't tell the two
    bots apart with this many deals. The script also prints how wide the CI
    would have been from the same number of ordinary (non-duplicate) hands, to
    show how much luck the duplicate method removed.

Deals use their own wall numbers (from 5,000,000 by default), so they never
repeat a training hand (0-199,999) or a BC test hand (from 1,000,000).
Dealer and round wind follow a fixed cycle (dealer = deal % 4, round wind =
(deal // 4) % 4), so every combination comes up equally often and every
rotation of a deal is set up identically.

Speed:
    The hands are played side by side (ml/tables.py), so that a network answers the
    questions of hundreds of hands in one go, on the graphics card if there is one.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.greedy_bot import GreedyBot                      # noqa: E402
from bots.random_bot import RandomBot                      # noqa: E402
from ml.tables import STYLE_BOTS, NetSeat, Tables          # noqa: E402

FIRST_DEAL = 5_000_000
# Who decides a network's pongs and kongs? (See bots/network_bot.py.) "net": the network itself if it has
# learned that, otherwise a fixed rule. "net-rule": always the fixed rule it started from.
# "net-greedy" and "net-balanced": always that bot's fixed rule.
NETWORK_CLAIMS = {"net": None, "net-rule": "rule", "net-greedy": "greedy", "net-balanced": "balanced"}


def make_bot(name, model_path, device="cpu"):
    if name == "greedy":
        return GreedyBot()
    if name == "random":
        return RandomBot()
    kind, _, file = name.partition(":")    # "net:FILE" = the network saved in FILE
    if kind in NETWORK_CLAIMS:
        from bots.network_bot import NetworkBot            # only here, because it loads PyTorch
        return NetworkBot(file or model_path, device, claims=NETWORK_CLAIMS[kind])
    if name in STYLE_BOTS:
        return STYLE_BOTS[name]()
    raise ValueError(f"unknown bot {name!r} (use greedy, random, net or {', '.join(STYLE_BOTS)})")


def baseline_names(vs):
    """The 3 baseline seats: "greedy" -> three GreedyBots, "greedy,balanced,defensive" -> one of each."""
    names = vs.split(",")
    if len(names) == 1:
        names = names * 3
    if len(names) != 3:
        raise ValueError(f"--vs needs 1 or 3 bots, got {vs!r}")
    return names


def deal_setup(deal):
    """Wall seed, dealer and round wind for deal number `deal` (same for all 4 rotations)."""
    return {"seed": deal, "dealer": deal % 4, "prevailing": (deal // 4) % 4}


class Networks:
    """The networks in a match. The tables only know them by number, and send their questions here."""

    def __init__(self, device):
        self.device = device
        self.bots, self.numbers = [], {}
        self.discards = self.same_as_greedy = 0            # of the tested bot, where we compare it with GreedyBot

    def player(self, name, model_path):
        """This bot as a player at the tables: a rule-based bot is just its name, a network is a NetSeat."""
        kind, _, file = name.partition(":")
        if kind not in NETWORK_CLAIMS:
            make_bot(name, None)                           # an error if there is no such bot
            return name
        if self.device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        key = (kind, file or model_path)
        if key not in self.numbers:                        # load every network only once
            self.numbers[key] = len(self.bots)
            self.bots.append(make_bot(name, model_path, self.device))
        claims = self.bots[self.numbers[key]].claims       # who decides its pongs and kongs?
        if claims == "network":
            return NetSeat(self.numbers[key])
        return NetSeat(self.numbers[key], rule=claims, asked=False)

    def answer(self, batch):
        """Answer a batch of questions from the tables (the columns are listed in ml/tables.py)."""
        import torch
        from ml.packed import NUM_BYTES, unpack_states
        states = torch.frombuffer(bytearray(batch["states"]), dtype=torch.uint8).view(-1, NUM_BYTES + 1)
        allowed = torch.frombuffer(bytearray(batch["allowed"]), dtype=torch.bool).view(len(states), -1)
        network, tile, giver, rule = (torch.tensor(batch[name]) for name in ("network", "tile", "giver", "rule"))
        choices = torch.zeros(len(states), dtype=torch.long)
        for number, bot in enumerate(self.bots):
            mine = network == number
            if mine.any():
                # half(): rounded like the grid of encode(), so that a bot plays exactly as it does at a real table.
                grid = unpack_states(states[mine].to(self.device)).half().float()
                choices[mine] = torch.tensor(bot.favourites(grid, allowed[mine], tile[mine], giver[mine]))
        self.discards += (rule >= 0).sum().item()
        self.same_as_greedy += (rule == choices).sum().item()
        return choices.tolist()


def mean_and_ci(values):
    """Average and 95% confidence interval (normal approximation: mean ± 1.96 standard errors)."""
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def play_match(bot, vs, deals, first_deal=FIRST_DEAL, workers=1, model_path="bc_model.pt", device=None):
    """Play every deal 4 times. Returns (results, agreement).
    results[4 * d + s]: the engine's HandResult for deal d with the tested bot in seat s.
    agreement: (discards where a tested network threw the same tile as GreedyBot would, all discards compared)."""
    networks = Networks(device)
    tested = networks.player(bot, model_path)
    baseline = [networks.player(name, model_path) for name in baseline_names(vs)]
    hands = []
    for number in range(4 * deals):
        d, seat = divmod(number, 4)
        others, me = iter(baseline), tested
        if isinstance(tested, NetSeat):                    # comparing takes time, and one seat is plenty
            me = tested._replace(compare=seat == 0)
        hands.append((number, deal_setup(first_deal + d), [me if s == seat else next(others) for s in range(4)]))

    tables = Tables(min(workers, deals) if workers > 1 else 0)
    try:
        results = tables.play(hands, networks.answer, together=4)
    finally:
        tables.close()
    return results, (networks.same_as_greedy, networks.discards) if isinstance(tested, NetSeat) else None


def evaluate(bot, vs, deals, first_deal=FIRST_DEAL, workers=1, model_path="bc_model.pt", device=None):
    """Play `deals` duplicate deals of `bot` against three `vs` bots. Returns a summary dict.
    device: where the networks run. None = the graphics card if there is one."""
    results, agreement = play_match(bot, vs, deals, first_deal, workers, model_path, device)
    records = []                                                # one per deal, for the tested bot
    for d in range(deals):
        rec = {"chips": [], "wins": 0, "deal_ins": 0, "tai": 0, "outcomes": set()}
        for seat in range(4):
            r = results[4 * d + seat]
            rec["chips"].append(r.deltas[seat])
            rec["wins"] += r.winner == seat
            rec["deal_ins"] += r.discarder == seat
            if r.winner == seat:
                rec["tai"] += r.score.tai
            # If the tested bot played like the baseline, all 4 rotations are the
            # same game, so they end with the same winner and the same chips.
            rec["outcomes"].add((r.winner, tuple(r.deltas)))
        records.append(rec)

    per_deal = [sum(r["chips"]) / 4 for r in records]           # the duplicate score of each deal
    every_hand = [c for r in records for c in r["chips"]]        # all 4 x deals hands, one by one
    plain_mean, _, plain_high = mean_and_ci(every_hand)
    plays = 4 * len(records)
    wins = sum(r["wins"] for r in records)
    summary = {
        "deals": len(records),
        "chips": mean_and_ci(per_deal),
        # The same hands treated as ordinary, unrelated hands (what play_bots.py does):
        "plain_ci_half_width": plain_high - plain_mean,
        "win_rate": wins / plays,
        "deal_in_rate": sum(r["deal_ins"] for r in records) / plays,
        "avg_tai": sum(r["tai"] for r in records) / wins if wins else 0.0,
        "deals_changed": sum(len(r["outcomes"]) > 1 for r in records) / len(records),
    }
    if agreement:
        same, total = agreement
        summary["agreement"] = (same / total if total else 0.0, total)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="net", help="bot to test: net, greedy, balanced, hightai, defensive or random; "
                                                 "net-rule, net-greedy, net-balanced: a network with a fixed pong/kong rule")
    ap.add_argument("--vs", default="greedy", help="baseline bot in the other 3 seats (any --bot name, or net:FILE), "
                                                 "or three names with commas for a mixed table")
    ap.add_argument("--model", default="bc_model.pt", help="network file for 'net'")
    ap.add_argument("--deals", type=int, default=1000, help="deals to play (each is played 4 times)")
    ap.add_argument("--first-deal", type=int, default=FIRST_DEAL, help="wall number of the first deal")
    ap.add_argument("--workers", type=int, default=1, help="CPU cores to use")
    ap.add_argument("--device", help="where the networks run: cuda (the graphics card) or cpu. "
                                     "Default: the graphics card if there is one")
    args = ap.parse_args()

    start = time.time()
    s = evaluate(args.bot, args.vs, args.deals, args.first_deal, args.workers, args.model, args.device)
    mean, lo, hi = s["chips"]
    label = f"{args.bot} ({args.model})" if args.bot in NETWORK_CLAIMS else args.bot
    print(f"{label} vs {'' if ',' in args.vs else '3x '}{args.vs}: {s['deals']:,} deals x 4 seats = {4 * s['deals']:,} hands "
          f"in {time.time() - start:.0f}s\n")
    print(f"  chips per hand vs {args.vs}: {mean:+.3f}   95% CI {lo:+.3f} to {hi:+.3f}")
    verdict = ("level with" if lo <= 0 <= hi else "better than" if lo > 0 else "worse than")
    print(f"  -> {verdict} {args.vs} (the CI {'includes' if lo <= 0 <= hi else 'excludes'} 0)")
    print(f"  same hands without duplicate pairing: +/- {s['plain_ci_half_width']:.3f} "
          f"(duplicate gives +/- {(hi - lo) / 2:.3f})")
    print(f"  deals where the tested bot changed the outcome: {s['deals_changed']:.1%}")
    print(f"  won {s['win_rate']:.1%} of hands, dealt in {s['deal_in_rate']:.1%}, "
          f"avg tai when winning {s['avg_tai']:.2f}")
    if "agreement" in s:
        rate, total = s["agreement"]
        print(f"  discarded the same tile as GreedyBot in {rate:.1%} of {total:,} discards (counted in seat 0)")


if __name__ == "__main__":
    main()
