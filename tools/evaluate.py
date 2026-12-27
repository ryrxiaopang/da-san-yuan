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
    python tools/evaluate.py --bot net:runs/chow.pt --vs net-nochow:runs/chow.pt --deals 2000 --workers 14
                                                        (what do its chows bring? Itself without them)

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
"""

import argparse
import math
import multiprocessing
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.defensive_bot import DefensiveBot                # noqa: E402
from bots.greedy_bot import GreedyBot                      # noqa: E402
from bots.plan_bot import BalancedBot, BalancedChowBot, BalancedDiscardBot, HighTaiBot  # noqa: E402
from bots.random_bot import RandomBot                      # noqa: E402
from engine.game import Game                               # noqa: E402
from engine.view import view_for                           # noqa: E402

FIRST_DEAL = 5_000_000
STYLE_BOTS = {b.name: b for b in (BalancedBot, BalancedChowBot, BalancedDiscardBot, HighTaiBot, DefensiveBot)}
# Who decides a network's (pongs and kongs, chows)? See bots/network_bot.py. None: the network itself if it has
# learned that, otherwise the fixed rule it plays with.
NETWORK_CLAIMS = {
    "net": (None, None),
    "net-rule": ("rule", "rule"),                # the fixed rules it started from
    "net-greedy": ("greedy", "rule"),            # GreedyBot's pong/kong rule
    "net-balanced": ("balanced", "rule"),        # BalancedBot's pong/kong rule
    "net-nochow": (None, "never"),               # its own pongs and kongs, but it never chows
    "net-balancedchow": (None, "balanced"),      # its own pongs and kongs, and BalancedChowBot's chow rule
    "net-chowrule": (None, "rule"),              # its own pongs and kongs, and the chow rule it started from
}


def make_bot(name, model_path):
    if name == "greedy":
        return GreedyBot()
    if name == "random":
        return RandomBot()
    kind, _, file = name.partition(":")    # "net:FILE" = the network saved in FILE
    if kind in NETWORK_CLAIMS:
        import torch
        from bots.network_bot import NetworkBot
        torch.set_num_threads(1)       # one core per worker; the workers already use all cores
        claims, chows = NETWORK_CLAIMS[kind]
        return NetworkBot(file or model_path, claims=claims, chows=chows)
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


def play_one(setup, bots):
    """Play one hand with bots[seat] in each seat; return the engine's HandResult."""
    game = Game(dealer=setup["dealer"], prevailing=setup["prevailing"], seed=setup["seed"])
    for bot in bots:
        if isinstance(bot, RandomBot):            # same random choices in every rotation
            bot.rng.seed(setup["seed"])
    while not game.is_over():
        seat = game.to_act()
        game.apply(seat, bots[seat].choose_action(view_for(game, seat)))
    return game.result


def play_deals(job):
    """Run by each worker: play a block of deals, 4 rotations each.
    Returns one record per deal: the tested bot's chips in each of its 4 seats,
    plus counts for wins, deal-ins and tai."""
    first, count, bot_name, vs_name, model_path = job
    tested = make_bot(bot_name, model_path)
    baseline = [make_bot(name, model_path) for name in baseline_names(vs_name)]
    records = []
    for deal in range(first, first + count):
        setup = deal_setup(deal)
        rec = {"chips": [], "wins": 0, "deal_ins": 0, "tai": 0, "outcomes": set()}
        for seat in range(4):                     # the tested bot sits in seat 0, then 1, 2, 3
            others = iter(baseline)
            bots = [tested if s == seat else next(others) for s in range(4)]
            r = play_one(setup, bots)
            rec["chips"].append(r.deltas[seat])
            rec["wins"] += r.winner == seat
            rec["deal_ins"] += r.discarder == seat
            if r.winner == seat:
                rec["tai"] += r.score.tai
            # If the tested bot played like the baseline, all 4 rotations are the
            # same game, so they end with the same winner and the same chips.
            rec["outcomes"].add((r.winner, tuple(r.deltas)))
        records.append(rec)
    agreement = (tested.same_as_greedy, tested.discards) if hasattr(tested, "discards") else None
    return records, agreement


def mean_and_ci(values):
    """Average and 95% confidence interval (normal approximation: mean ± 1.96 standard errors)."""
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    half = 1.96 * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def evaluate(bot, vs, deals, first_deal=FIRST_DEAL, workers=1, model_path="bc_model.pt"):
    """Play `deals` duplicate deals of `bot` against three `vs` bots. Returns a summary dict."""
    block = -(-deals // max(workers, 1))
    jobs = [(first_deal + s, min(block, deals - s), bot, vs, model_path) for s in range(0, deals, block)]
    if len(jobs) == 1:
        results = [play_deals(jobs[0])]
    else:
        with multiprocessing.Pool(len(jobs)) as pool:
            results = pool.map(play_deals, jobs)
    records = [rec for recs, _ in results for rec in recs]

    per_deal = [sum(r["chips"]) / 4 for r in records]           # the duplicate score of each deal
    every_hand = [c for r in records for c in r["chips"]]        # all 4 x deals hands, one by one
    plays = 4 * len(records)
    wins = sum(r["wins"] for r in records)
    summary = {
        "deals": len(records),
        "chips": mean_and_ci(per_deal),
        # The same hands treated as ordinary, unrelated hands (what play_bots.py does):
        "plain_ci_half_width": 1.96 * math.sqrt(
            sum((x - sum(every_hand) / plays) ** 2 for x in every_hand) / (plays - 1)) / math.sqrt(plays),
        "win_rate": wins / plays,
        "deal_in_rate": sum(r["deal_ins"] for r in records) / plays,
        "avg_tai": sum(r["tai"] for r in records) / wins if wins else 0.0,
        "deals_changed": sum(len(r["outcomes"]) > 1 for r in records) / len(records),
    }
    agree = [a for _, a in results if a is not None]
    if agree:
        same, total = sum(a[0] for a in agree), sum(a[1] for a in agree)
        summary["agreement"] = (same / total if total else 0.0, total)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="net", help="bot to test: net, greedy, balanced, balanced_chow, hightai, defensive "
                    "or random; net-rule, net-greedy, net-balanced: a network with a fixed pong/kong rule; "
                    "net-nochow, net-balancedchow, net-chowrule: a network with a fixed chow rule")
    ap.add_argument("--vs", default="greedy", help="baseline bot in the other 3 seats (any --bot name, or net:FILE), "
                                                 "or three names with commas for a mixed table")
    ap.add_argument("--model", default="bc_model.pt", help="network file for 'net'")
    ap.add_argument("--deals", type=int, default=1000, help="deals to play (each is played 4 times)")
    ap.add_argument("--first-deal", type=int, default=FIRST_DEAL, help="wall number of the first deal")
    ap.add_argument("--workers", type=int, default=1, help="CPU cores to use")
    args = ap.parse_args()

    start = time.time()
    s = evaluate(args.bot, args.vs, args.deals, args.first_deal, args.workers, args.model)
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
        print(f"  discarded the same tile as GreedyBot in {rate:.1%} of {total:,} discards")


if __name__ == "__main__":
    main()
