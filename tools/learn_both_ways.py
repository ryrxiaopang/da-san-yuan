"""
Let a network find out which pongs and kongs pay, by playing them out both ways (how and why: ml/both_ways.py):

    python tools/learn_both_ways.py --network runs/claims/clone.pt --out runs/claims_both --workers 14
    python tools/learn_both_ways.py --network runs/claims/clone.pt --out runs/tiny --tiny       # a minute, to test the steps

The network needs a claim head: the copy of a fixed rule (tools/make_claim_clone.py), or a later bot.

Not part of the training plan: after 40,000 hands the answers were as good as the balanced bot's rule, not better
(PROGRESS.md, 29 Dec 2026). It can still polish a finished bot whose own pongs are worse than that rule.

Steps:
  1. play    the network plays --hands hands against itself, and every pong/kong question in them both ways
  2. learn   its claim head learns what the answers bring. The rest of the network is frozen, so its discards
             stay exactly the same. One hand in 8 is kept apart, to check what it has learned
  3. again   steps 1 and 2 once more: with better answers it gets into other situations. The second time it
             learns from the hands of both rounds
  4. test    duplicate deals against the network it started from

Results in OUT:
  hands1.pt, hands2.pt    the questions and what every answer brought
  round1.pt, round2.pt    the network after each round
  start.pt                for ml/train_ppo.py --init: the new network if it is clearly better, else the old one
  result.json             what step 4 found (written last)
Run the same command again after a power cut: finished steps are skipped.
"""

import argparse
import json
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.network_bot import NetworkBot                              # noqa: E402
from ml.both_ways import chips_gained, learn_what_pays, play_both_ways          # noqa: E402
from ml.decisions import NUM_CHOICES                                 # noqa: E402
from ml.packed import unpack_states                                  # noqa: E402
from ml.tables import NetSeat, Tables                                # noqa: E402
from ml.train_ppo import all_log_probs, some_rows                    # noqa: E402
from tools.evaluate import evaluate                                  # noqa: E402

FIRST_DEAL = 9_000_000        # walls used by nothing else


def play(network, first, hands, workers, device, together=5000):
    """This network plays these hands, and every pong/kong question in them both ways. Returns the rows of
    play_both_ways(), where `game` is the number of the wall."""
    bot = NetworkBot(network, device)

    def answers(q):
        # half(): rounded like the grid of encode(), so that the bot plays exactly as it does at a real table.
        return bot.favourites(unpack_states(q["states"]).half().float(), q["allowed"], q["tile"], q["giver"])

    tables, parts = Tables(workers), []
    for start in range(first, first + hands, together):
        deals = range(start, min(start + together, first + hands))
        rows = play_both_ways(tables, NetSeat(rule=bot.model.claim_rule), answers, deals, device)
        rows["game"] += start
        parts.append(rows)
        print(f"  [{time.strftime('%H:%M')}] {deals.stop - first:,} hands, "
              f"{sum(len(part['game']) for part in parts):,} questions", flush=True)
    tables.close()
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True, help="network with a claim head to start from")
    ap.add_argument("--out", required=True, help="folder for the results")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--hands", type=int, default=100_000, help="hands per round")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=5.0, help="use the same as for ml/train_ppo.py")
    ap.add_argument("--deals", type=int, default=100_000, help="duplicate deals in the test")
    ap.add_argument("--tiny", action="store_true", help="very little of everything, to test the steps")
    args = ap.parse_args(argv)
    if args.tiny:
        args.hands, args.epochs, args.deals = 32, 2, 4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    if not torch.load(args.network, map_location="cpu").get("claim_head"):
        sys.exit(f"{args.network} has no claim head. First let it copy a fixed rule (tools/make_claim_clone.py)")

    def out(name):
        return f"{args.out}/{name}"

    def save(name, write):
        """Write a result under a temporary name first: a half-written file must not look finished."""
        write(out(name) + ".unfinished")
        os.replace(out(name) + ".unfinished", out(name))

    def step(name, title):
        """True if this step still has to be done (its result file isn't there yet)."""
        done = os.path.exists(out(name))
        print(f"[{time.strftime('%H:%M')}] {title}{' (done already)' if done else ''}", flush=True)
        return not done

    network = args.network                                           # the newest one so far
    for number in range(1, args.rounds + 1):
        if step(f"hands{number}.pt", f"round {number}: play"):
            rows = play(network, FIRST_DEAL + (number - 1) * args.hands, args.hands, args.workers, device)
            save(f"hands{number}.pt", lambda path: torch.save(rows, path))

        if step(f"round{number}.pt", f"round {number}: learn"):
            files = [torch.load(out(f"hands{n}.pt"), map_location=device) for n in range(1, number + 1)]
            rows = {name: torch.cat([part[name] for part in files]) for name in files[0]}
            # Every 8th group of 16 walls is kept apart: a group has every dealer with every round wind once.
            apart = (rows["game"] - FIRST_DEAL) // 16 % 8 == 0
            check = some_rows(rows, apart)
            print(f"  {(~apart).sum():,} questions to learn from, {apart.sum():,} to check", flush=True)
            bot = NetworkBot(network, device)
            learn_what_pays(bot.model, "claim_head", some_rows(rows, ~apart), check, args.temperature, epochs=args.epochs)

            rule = torch.nn.functional.one_hot(check["rule"], NUM_CHOICES)
            gain, margin = chips_gained(check, all_log_probs(bot.model, check, args.temperature), rule)
            often = apart.sum().item() / len(check["game"].unique()) / 4               # questions per hand for one player
            print(f"  compared with the fixed rule, its answers bring {gain:+.3f} (+/- {margin:.3f}) chips per question, "
                  f"so about {gain * often:+.3f} (+/- {margin * often:.3f}) per hand", flush=True)
            checkpoint = torch.load(network, map_location="cpu")
            save(f"round{number}.pt", lambda path: torch.save(dict(checkpoint, state_dict=bot.model.state_dict()), path))
        network = out(f"round{number}.pt")

    if step("result.json", "test: the new network against the old one"):
        mean, low, high = evaluate(f"net:{network}", f"net:{args.network}", args.deals, workers=args.workers)["chips"]
        better = low > 0                                             # even at the low end of the margin
        save("start.pt", lambda path: shutil.copyfile(network if better else args.network, path))
        result = {"new_vs_old": mean, "low": low, "high": high, "deals": args.deals, "start.pt is": "new" if better else "old"}
        print(f"  {json.dumps(result)}", flush=True)

        def write(path):
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=1)
        save("result.json", write)


if __name__ == "__main__":
    main()
