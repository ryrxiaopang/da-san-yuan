"""
Make a network that copies the balanced bot's discards, from start to finish:

    python tools/make_balanced_clone.py --workers 14        # the real run
    python tools/make_balanced_clone.py --tiny              # a few minutes, only to check that every step works

Steps:
  1. collect  5 files of 20,000 hands to learn from, and 5,000 separate hands to test on.
              4 copies of the teacher play: BalancedBot's discards, with GreedyBot's rules
              for wins, kongs and pongs (`balanced_discards` in bots/plan_bot.py)
  2. clone    train a new suitgrid network to throw the same tiles
  3. critic   freeze it and train a value head (guesses the chips) on the same hands, for RL
  4. check    leak check and accuracy on the 5,000 test hands
  5. play     10,000-deal duplicate matches: clone against the teacher (level = a good copy), clone
              against GreedyBot, and the teacher against GreedyBot for comparison

The real run takes about 2 to 2.5 hours on the RTX 5070 PC (an estimate) and needs 15 GB of disk.

If the PC turns off, run the same command again: finished steps are skipped, and only the step
that was cut off starts over. A step writes to a temporary name first, so a half-written
file is never mistaken for a finished one. Results are kept in runs/balanced_clone/.
The old clone (bc_model.pt) is not touched.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEACHER = "balanced_discards"


def run_step(result, command, saves_file):
    """Run `python command...` unless its result file already exists.
    saves_file=True: the script writes the result itself (we add --out).
    saves_file=False: the result is what the script prints."""
    if os.path.exists(result):
        print(f"[done already] {result}", flush=True)
        return
    print(f"[{time.strftime('%H:%M')}] making {result}", flush=True)
    start = time.time()
    unfinished = result + ".unfinished"
    command = [sys.executable, "-X", "utf8"] + command
    if saves_file:
        log = result + ".log"
        command += ["--out", unfinished]
    else:
        log = unfinished
    with open(log, "w", encoding="utf8") as f:
        subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    os.replace(unfinished, result)
    print(f"        took {(time.time() - start) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=14, help="CPU cores to use")
    parser.add_argument("--tiny", action="store_true", help="very little of everything, to test the steps")
    args = parser.parse_args()
    workers = str(args.workers)

    if args.tiny:
        name, files, hands, test_hands, epochs, critic_epochs, deals = "tiny", 2, 60, 30, 2, 1, 8
    else:
        name, files, hands, test_hands, epochs, critic_epochs, deals = "full", 5, 20_000, 5_000, 20, 4, 10_000
    out = os.path.join("runs", "balanced_clone", name)
    data = os.path.join("datasets", f"balanced_{name}")
    os.chdir(ROOT)
    os.makedirs(out, exist_ok=True)
    os.makedirs(data, exist_ok=True)

    # 1. collect. Each file has its own range of hand numbers, so no hand appears twice.
    def collect(path, n, first):
        run_step(path, ["data/collect_data.py", "--teacher", TEACHER, "--games", str(n),
                        "--first-game-id", str(first), "--workers", workers], saves_file=True)

    train = [f"{data}/train{i}.pt" for i in range(files)]
    test = f"{data}/test.pt"
    collect(test, test_hands, 1_000_000)
    for i, path in enumerate(train):
        collect(path, hands, i * hands)

    # 2. the clone, 3. its critic
    clone, final = f"{out}/clone.pt", f"{out}/clone_with_critic.pt"
    run_step(clone, ["ml/train_bc.py", *train, "--test-data", test, "--model", "suitgrid",
                     "--dropout", "0.1", "--epochs", str(epochs)], saves_file=True)
    run_step(final, ["ml/train_bc.py", *train, "--test-data", test, "--init", clone, "--value-only",
                     "--epochs", str(critic_epochs)], saves_file=True)

    # 4. check
    run_step(f"{out}/accuracy.txt", ["tools/verify_bc.py", "--train", *train, "--test", test,
                                     "--models", clone, final], saves_file=False)
    run_step(f"{out}/critic.txt", ["tools/analyze_value.py", test, final], saves_file=False)

    # 5. play
    matches = {"clone_vs_teacher": ["--bot", "net", "--model", final, "--vs", TEACHER],
               "clone_vs_greedy": ["--bot", "net", "--model", final, "--vs", "greedy"],
               "teacher_vs_greedy": ["--bot", TEACHER, "--vs", "greedy"]}
    for match, bots in matches.items():
        run_step(f"{out}/{match}.txt", ["tools/evaluate.py", *bots, "--deals", str(deals),
                                        "--workers", workers], saves_file=False)

    print("\nAll steps finished.")
    for result in ("accuracy", "critic", *matches):
        with open(f"{out}/{result}.txt", encoding="utf8") as f:
            print(f"\n===== {result}\n{f.read().rstrip()}")


if __name__ == "__main__":
    main()
