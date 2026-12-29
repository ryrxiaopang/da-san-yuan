"""
What does a network do with pongs and kongs, and does it pay?

    python tools/analyze_claims.py runs/claims_s0.pt --hands 2000 --workers 14

Four copies of the network play. At every pong/kong question (see ml/decisions.py) this notes the
network's answer, and what GreedyBot's and BalancedBot's fixed rules would have said.

"Worth" is the answer key. At every question the game is copied and played to the end once for each
answer, with exactly the same wall, and the network plays on as usual in all seats. Worth of a pong = my
chips after the pong - my chips after passing. One such comparison is mostly luck, but the average over
hundreds of them shows whether that kind of pong pays. (The copies are only used to look back. The
network never sees them.)

The last lines add it all up: how many chips per hand each way of answering brings, compared with
always passing.
"""

import argparse
import copy
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.greedy_bot import GreedyBot                      # noqa: E402
from bots.plan_bot import BalancedBot, runs_distance       # noqa: E402
from engine.game import Game                               # noqa: E402
from engine.scoring import bonus_patterns                  # noqa: E402
from engine.shanten import shanten                         # noqa: E402
from engine.tiles import EAST, counts_of, is_dragon, is_honour, number  # noqa: E402
from engine.view import view_for                           # noqa: E402
from ml.decisions import KONG_CHOICE, PASS_CHOICE, PONG_CHOICE, fixed_move, move, questions, rule_choice  # noqa: E402
from tools.evaluate import deal_setup, make_bot, mean_and_ci  # noqa: E402

FIRST_DEAL = 8_500_000        # walls used by nothing else
POLICIES = ("network", "greedy", "balanced")


def situations(view, question):
    """The lines of the report this question belongs to."""
    tile = question.tile
    if view.phase == "turn":
        added = any(m.kind == "pong" and m.tile == tile for m in view.my_melds)
        return ["my own kong: fourth tile of my pong" if added else "my own kong: four in hand"]
    if question.allowed[KONG_CHOICE]:
        return ["I hold three of it"]
    if is_dragon(tile) or tile in (view.seat_wind, view.prevailing_wind):
        kind = "pong of a dragon, my wind or the round wind"
    elif is_honour(tile):
        kind = "pong of another wind"
    else:
        kind = "pong of a 1 or 9" if number(tile) in (1, 9) else "pong of a 2 to 8"
    counts, melds = counts_of(view.hand), len(view.my_melds)
    before = shanten(counts, melds)
    counts[tile] -= 2
    closer = shanten(counts, melds + 1) < before
    lines = [kind,
             "pong, " + ("brings the hand closer" if closer else "doesn't bring the hand closer"),
             "pong, " + ("hand still closed" if not any(m.is_open() for m in view.my_melds) else "hand already open"),
             "pong, " + ("more than 60 tiles left" if view.wall_left > 60 else "60 tiles or fewer left")]
    return lines + (["pong, gives up a closed ping hu"] if near_ping_hu(view) else [])


def near_ping_hu(view):
    """Is this a closed hand, at most 3 tiles away from winning with four runs, and no other win is nearer? That
    can become a ping hu worth 5 tai (unless a bonus tile scores: an animal or my own flower). Any pong gives it up."""
    counts = tuple(counts_of(view.hand))
    distance = runs_distance(counts, tuple(BalancedBot._valued_tiles(view)))        # 0 = one tile away, like shanten
    _, bonus_scores, _ = bonus_patterns(view.bonus[0], view.seat_wind - EAST)
    return not view.my_melds and not bonus_scores and distance <= 2 and distance == shanten(counts, 0)


def play_on(game, bot):
    """The same network finishes the hand in all 4 seats. Returns everybody's chips."""
    while not game.is_over():
        view = view_for(game, game.to_act())
        action = fixed_move(view) or bot.first_move(view, questions(view))
        game.apply(view.seat, action)
    return game.result.deltas


def chips_after(game, bot, view, todo, choice):
    """My chips if I give this answer to todo[0]."""
    game = copy.deepcopy(game)
    action = move(view, todo[0], choice)
    if action is None:                                     # "no kong": on to my next question
        action = bot.first_move(view, todo[1:])
    game.apply(view.seat, action)
    return play_on(game, bot)[view.seat]


def study(job):
    """Run by each worker: play some hands. Returns one record per pong/kong question."""
    import torch
    torch.set_num_threads(1)                               # one core per worker: together they use all cores
    first, count, network = job
    bot, greedy, balanced = make_bot("net", network), GreedyBot(), BalancedBot()
    records = []
    for deal in range(first, first + count):
        game = Game(**deal_setup(deal))
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = fixed_move(view)
            todo = questions(view) if action is None else []
            while action is None:
                question = todo[0]
                answer = bot.answer(view, question)
                if question.is_claim():
                    options = [c for c in (PASS_CHOICE, PONG_CHOICE, KONG_CHOICE) if question.allowed[c]]
                    records.append({"deal": deal, "seat": view.seat, "situations": situations(view, question),
                                    "chips": {c: chips_after(game, bot, view, todo, c) for c in options},
                                    "network": answer, "greedy": rule_choice(greedy, view, question),
                                    "balanced": rule_choice(balanced, view, question)})
                action = move(view, question, answer)
                todo = todo[1:]
            game.apply(view.seat, action)
    return records


def worth(record, choice):
    """What this answer brought, compared with passing."""
    return record["chips"][choice] - record["chips"][PASS_CHOICE]


def report(records, hands):
    lines = [f"{'':<46}{'per 100':>8}{'how often it is taken by':^36}{'worth of taking it':>22}",
             f"{'':<46}{'hands':>8}{'network':>12}{'greedy':>12}{'balanced':>12}{'chips':>14}"]
    order = ["pong of a dragon, my wind or the round wind", "pong of another wind", "pong of a 1 or 9",
             "pong of a 2 to 8", "pong, brings the hand closer", "pong, doesn't bring the hand closer",
             "pong, hand still closed", "pong, hand already open", "pong, more than 60 tiles left",
             "pong, 60 tiles or fewer left", "pong, gives up a closed ping hu", "I hold three of it",
             "my own kong: four in hand", "my own kong: fourth tile of my pong"]
    for name in order:
        group = [r for r in records if name in r["situations"]]
        if len(group) < 2:
            continue
        taken = "".join(f"{sum(r[p] != PASS_CHOICE for r in group) / len(group):>12.0%}" for p in POLICIES)
        for choice, word in ((PONG_CHOICE, "pong"), (KONG_CHOICE, "kong")):
            brought = [worth(r, choice) for r in group if choice in r["chips"]]
            if len(brought) > 1:
                mean, low, high = mean_and_ci(brought)
                label = f"{name}: {word}" if name == "I hold three of it" else name
                lines.append(f"{label:<46}{100 * len(group) / hands:>8.1f}{taken}{mean:>+14.2f} +/- {(high - low) / 2:.2f}")
    lines.append("\nChips per hand and player from these answers, compared with always passing:")
    totals = {p: {} for p in POLICIES}
    for r in records:
        for p in POLICIES:
            totals[p][r["deal"]] = totals[p].get(r["deal"], 0) + worth(r, r[p]) / 4
    for p in POLICIES:
        mean, low, high = mean_and_ci(list(totals[p].values()) + [0.0] * (hands - len(totals[p])))
        lines.append(f"  {p:<10}{mean:+.3f} +/- {(high - low) / 2:.3f}")
    for p in POLICIES[1:]:
        gap = [totals["network"].get(d, 0) - totals[p].get(d, 0) for d in totals["network"]]
        mean, low, high = mean_and_ci(gap + [0.0] * (hands - len(gap)))
        lines.append(f"  the network minus {p}: {mean:+.3f} +/- {(high - low) / 2:.3f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("network")
    ap.add_argument("--hands", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    block = 10                                             # small blocks, so that no worker is left waiting
    jobs = [(FIRST_DEAL + s, min(block, args.hands - s), args.network) for s in range(0, args.hands, block)]
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            parts = pool.map(study, jobs, chunksize=1)
    else:
        parts = [study(job) for job in jobs]
    records = [r for part in parts for r in part]
    print(f"{args.network}: {len(records):,} pong/kong questions in {args.hands:,} hands\n")
    print(report(records, args.hands))


if __name__ == "__main__":
    main()
