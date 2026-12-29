"""
What does a network do with pongs, kongs and chows, and does it pay?

    python tools/analyze_claims.py runs/claims_s0.pt --hands 2000 --workers 14
    python tools/analyze_claims.py runs/chow_s0.pt --chows --hands 2000 --workers 14

Four copies of the network play. At every pong/kong question (see ml/decisions.py) this notes the
network's answer, and what the fixed rules of our bots would have said.

"Worth" is the answer key. At every question the game is copied and played to the end once for each
answer, with exactly the same wall, and the network plays on as usual in all seats. Worth of a pong = my
chips after the pong - my chips after passing. One such comparison is mostly luck, but the average over
hundreds of them shows whether that kind of pong pays. (The copies are only used to look back. The
network never sees them.)

The last lines add it all up: how many chips per hand each way of answering brings, compared with
always passing.

--chows also looks at every possible chow. That works for a network that never chows too: then it shows
what the chows it leaves on the table would have brought.
"""

import argparse
import copy
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.greedy_bot import GreedyBot                      # noqa: E402
from bots.plan_bot import BalancedBot, BalancedChowBot, runs_distance  # noqa: E402
from engine.game import Game                               # noqa: E402
from engine.scoring import bonus_patterns                  # noqa: E402
from engine.shanten import shanten                         # noqa: E402
from engine.tiles import EAST, counts_of, is_dragon, is_honour, number  # noqa: E402
from engine.view import view_for                           # noqa: E402
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, fixed_move, move, questions, rule_choice  # noqa: E402
from tools.evaluate import deal_setup, make_bot, mean_and_ci  # noqa: E402

FIRST_DEAL = 8_500_000        # walls used by nothing else
RULES = {"greedy": GreedyBot, "balanced": BalancedBot, "bal.chow": BalancedChowBot}     # bal.chow: only with --chows

# The lines of the report, in order. A pong, kong or chow can belong to several of them.
LINES = ["pong of a dragon, my wind or the round wind", "pong of another wind", "pong of a 1 or 9",
         "pong of a 2 to 8", "pong, brings the hand closer", "pong, doesn't bring the hand closer",
         "pong, hand still closed", "pong, hand already open", "pong, more than 60 tiles left",
         "pong, 60 tiles or fewer left", "pong, gives up a closed ping hu",
         "I hold three of it: pong", "I hold three of it: kong",
         "my own kong: four in hand", "my own kong: fourth tile of my pong",
         "chow, open hand, brings it closer", "chow, open hand, doesn't bring it closer",
         "chow, closed hand, brings it closer", "chow, closed hand, doesn't bring it closer",
         "closer chow, only this tile fits (gap, edge)", "closer chow, two tiles would fit",
         "closer chow, I have a tai besides men qing", "closer chow, no such tai yet",
         "closer chow, more than 60 tiles left", "closer chow, 60 tiles or fewer left"]


def situations(view, question, choice):
    """The lines of the report this answer belongs to."""
    tile = question.tile
    if view.phase == "turn":
        added = any(m.kind == "pong" and m.tile == tile for m in view.my_melds)
        return ["my own kong: fourth tile of my pong" if added else "my own kong: four in hand"]
    counts, melds = counts_of(view.hand), len(view.my_melds)
    before = shanten(counts, melds)
    is_open = any(m.is_open() for m in view.my_melds)
    late = "60 tiles or fewer left" if view.wall_left <= 60 else "more than 60 tiles left"

    if choice >= FIRST_CHOW:
        low = move(view, question, choice).tile
        for t in (low, low + 1, low + 2):
            counts[t] -= t != tile
        closer = shanten(counts, melds + 1) < before
        lines = [f"chow, {'open' if is_open else 'closed'} hand, "
                 + ("brings it closer" if closer else "doesn't bring it closer")]
        if closer:
            # My two tiles can be 4-5 (a 3 or a 6 fits), 4-6 (only a 5), 1-2 (only a 3) or 8-9 (only a 7).
            gap = tile == low + 1
            edge = (tile == low + 2 and number(low) == 1) or (tile == low and number(low) == 7)
            lines += ["closer chow, " + ("only this tile fits (gap, edge)" if gap or edge else "two tiles would fit"),
                      "closer chow, " + ("I have a tai besides men qing" if has_tai(view) else "no such tai yet"),
                      f"closer chow, {late}"]
        return lines

    if question.allowed[KONG_CHOICE]:
        return ["I hold three of it: " + ("kong" if choice == KONG_CHOICE else "pong")]
    if is_dragon(tile) or tile in (view.seat_wind, view.prevailing_wind):
        kind = "pong of a dragon, my wind or the round wind"
    elif is_honour(tile):
        kind = "pong of another wind"
    else:
        kind = "pong of a 1 or 9" if number(tile) in (1, 9) else "pong of a 2 to 8"
    counts[tile] -= 2
    closer = shanten(counts, melds + 1) < before
    lines = [kind,
             "pong, " + ("brings the hand closer" if closer else "doesn't bring the hand closer"),
             "pong, " + ("hand already open" if is_open else "hand still closed"),
             f"pong, {late}"]
    return lines + (["pong, gives up a closed ping hu"] if near_ping_hu(view) else [])


def near_ping_hu(view):
    """Is this a closed hand, at most 3 tiles away from winning with four runs, and no other win is nearer? That
    can become a ping hu worth 5 tai (unless a bonus tile scores: an animal or my own flower). Any pong gives it up."""
    counts = tuple(counts_of(view.hand))
    distance = runs_distance(counts, tuple(BalancedBot._valued_tiles(view)))        # 0 = one tile away, like shanten
    _, bonus_scores, _ = bonus_patterns(view.bonus[0], view.seat_wind - EAST)
    return not view.my_melds and not bonus_scores and distance <= 2 and distance == shanten(counts, 0)


def has_tai(view):
    """Do I already have a tai that an open hand keeps? (An animal, my own flower, a pong of a dragon or
    of my wind or the round wind.)"""
    counts = counts_of(view.hand)
    _, flowers_score, _ = bonus_patterns(view.bonus[0], view.seat_wind - EAST)
    return flowers_score or any(counts[t] >= 3 or any(m.tile == t for m in view.my_melds)
                                for t in BalancedBot._valued_tiles(view))


def play_on(game, bot):
    """The same network finishes the hand in all 4 seats. Returns everybody's chips."""
    while not game.is_over():
        view = view_for(game, game.to_act())
        action = fixed_move(view, bot.may_chow) or bot.first_move(view, questions(view, bot.may_chow))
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
    """Run by each worker: play some hands. Returns one record per question."""
    import torch
    torch.set_num_threads(1)                               # one core per worker: together they use all cores
    first, count, network, chows = job
    bot = make_bot("net", network)
    rules = {name: rule() for name, rule in RULES.items() if chows or name != "bal.chow"}
    records = []
    for deal in range(first, first + count):
        game = Game(**deal_setup(deal))
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = fixed_move(view, chows)
            todo = questions(view, chows) if action is None else []
            while action is None:
                question = todo[0]
                answer = bot.answer(view, question)
                if question.is_claim():
                    options = [c for c, allowed in enumerate(question.allowed) if allowed and c != PASS_CHOICE]
                    records.append({"deal": deal, "seat": view.seat,
                                    "situations": {c: situations(view, question, c) for c in options},
                                    "chips": {c: chips_after(game, bot, view, todo, c) for c in [PASS_CHOICE] + options},
                                    "answers": {"network": answer, **{name: rule_choice(rule, view, question)
                                                                      for name, rule in rules.items()}}})
                action = move(view, question, answer)
                todo = todo[1:]
            game.apply(view.seat, action)
    return records


def worth(record, choice):
    """What this answer brought, compared with passing."""
    return record["chips"][choice] - record["chips"][PASS_CHOICE]


def report(records, hands):
    who = list(records[0]["answers"])
    lines = [f"{'':<46}{'per 100':>8}{'how often it is taken by':^{12 * len(who)}}{'worth of taking it':>22}",
             f"{'':<46}{'hands':>8}" + "".join(f"{name:>12}" for name in who) + f"{'chips':>14}"]
    for name in LINES:
        group = [(r, choice) for r in records for choice, about in r["situations"].items() if name in about]
        if len(group) < 2:
            continue
        taken = "".join(f"{sum(r['answers'][w] == choice for r, choice in group) / len(group):>12.0%}" for w in who)
        mean, low, high = mean_and_ci([worth(r, choice) for r, choice in group])
        lines.append(f"{name:<46}{100 * len(group) / hands:>8.1f}{taken}{mean:>+14.2f} +/- {(high - low) / 2:.2f}")

    lines.append("\nChips per hand and player from these answers, compared with always passing:")
    totals = {w: {} for w in who}
    for r in records:
        for w in who:
            totals[w][r["deal"]] = totals[w].get(r["deal"], 0) + worth(r, r["answers"][w]) / 4
    for w in who:
        mean, low, high = mean_and_ci(list(totals[w].values()) + [0.0] * (hands - len(totals[w])))
        lines.append(f"  {w:<10}{mean:+.3f} +/- {(high - low) / 2:.3f}")
    for w in who[1:]:
        gap = [totals["network"][d] - totals[w][d] for d in totals["network"]]
        mean, low, high = mean_and_ci(gap + [0.0] * (hands - len(gap)))
        lines.append(f"  the network minus {w}: {mean:+.3f} +/- {(high - low) / 2:.3f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("network")
    ap.add_argument("--hands", type=int, default=2000)
    ap.add_argument("--chows", action="store_true", help="also look at every possible chow (takes about 3 times as long)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    block = 10                                             # small blocks, so that no worker is left waiting
    jobs = [(FIRST_DEAL + s, min(block, args.hands - s), args.network, args.chows)
            for s in range(0, args.hands, block)]
    if args.workers > 1:
        with multiprocessing.Pool(args.workers) as pool:
            parts = pool.map(study, jobs, chunksize=1)
    else:
        parts = [study(job) for job in jobs]
    records = [r for part in parts for r in part]
    print(f"{args.network}: {len(records):,} questions about pongs, kongs{' and chows' if args.chows else ''} "
          f"in {args.hands:,} hands\n")
    print(report(records, args.hands))


if __name__ == "__main__":
    main()
