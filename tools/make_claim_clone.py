"""
Teach a trained discard network to answer "pass, pong or kong?" the way a fixed rule does. After that is
learned, --chow does the same for chows, starting from a network that already decides pongs and kongs:

    python tools/make_claim_clone.py --parent runs/r2_s0.pt --out runs/claims --workers 14
    python tools/make_claim_clone.py --chow --parent runs/claims_s0.pt --out runs/chow --workers 14
    python tools/make_claim_clone.py --parent runs/r2_s0.pt --out runs/tiny --tiny      # a minute, to test the steps

Why copy a rule first? It is the same idea as cloning before RL for the discards: PPO then starts from
the level we already have, instead of from ponging at random. PPO (ml/train_ppo.py) does the improving.

Steps:
  1. parent   copy the network to start from to OUT/parent.pt. If several files are given, take the one with
              the best 10,000-deal test results (dup_NAME_balanced.log and dup_NAME_mixed.log, next to the
              network or in the --logs folder)
  2. rule     which rule to copy, BalancedBot's or GreedyBot's? The parent plays duplicate deals with the one
              against itself with the other. The better rule is copied. For chows the choice is between
              BalancedChowBot's rule and never chowing
  3. play     the parent plays itself with that rule. All questions and the rule's answers are kept.
              A few questions get a random answer, so that the network also learns what the rule says in
              spots it would not get into by itself. (With --chow the parent decides its own pongs and kongs)
  4. copy     train only the new head to give the rule's answers. The rest of the network is frozen,
              so its discards (and with --chow its pongs and kongs) stay exactly the parent's.
              The critic practises on the same hands: it has never seen such a question before
  5. lambda   how much of what happens later should count when PPO judges an answer? Measured the same way
              as for the discards (tools/compare_baselines.py). The best value is saved in clone.pt, and
              ml/train_ppo.py uses it
  6. check    duplicate deals against the parent with the rule (level = a good copy)

Results in OUT:
  clone.pt, critic_head.pt    for ml/train_ppo.py: --init and --critic-head
  parent.pt                   the parent exactly as it was
  parent_rule.pt              the parent playing with the better rule: what training starts level with
  rule.json, copy.json, lambda.json, level.json     what steps 2, 4, 5 and 6 found (level.json comes last)
Run the same command again after a power cut: finished steps are skipped.

--only-head: for the training with the better judge (ml/critic.py), where the critic gets ready by itself (train_ppo.py --only-critic).
Then everything about the critic is left out: its practice in step 4, critic_head.pt, and step 5. train_ppo.py uses the same lambda for
all questions.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time

from typing import NamedTuple

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.critic import chow_questions, some_rows, train_critic                        # noqa: E402
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, PONG_CHOICE           # noqa: E402
from ml.model import VALUE_SCALE, load_model                                         # noqa: E402
from ml.packed import unpack_states                                                  # noqa: E402
from ml.train_ppo import all_log_probs                                               # noqa: E402
from ml.train_reinforce import SelfPlay, choice_scores, critic_values                # noqa: E402
from tools.compare_baselines import compare                                          # noqa: E402
from tools.evaluate import evaluate                                                  # noqa: E402

TEMPERATURE = 5.0                 # the same as in the PPO runs so far; --temperature changes it
LAMBDAS = (0.95, 0.8, 0.5)        # lambda 0 is left out: it would trust the critic's very next guess completely


class Lesson(NamedTuple):
    """Everything that differs between learning pongs and kongs, and learning chows."""
    head: str               # the new part of the network
    rule: str               # the network file remembers under this name which rule was copied ...
    lambda_name: str        # ... and under this name the GAE lambda for these questions
    rules: tuple            # the two rules to choose from ...
    players: tuple          # ... and what tools/evaluate.py calls a network that follows them
    started_from: str       # its name for "this network, with the rule it started from"
    first_deal: int         # walls to learn from, used by nothing else
    more_batches: int       # extra batches of hands, from which only the questions for the new head are kept


PONGS = Lesson("claim_head", "claim_rule", "claim_lambda", ("balanced", "greedy"), ("net-balanced", "net-greedy"),
               "net-rule", 8_000_000, more_batches=0)
# The rule chows at only 7 of 100 chances, so it takes many more hands to see enough examples (PROGRESS.md, 2026-12-29).
# All 144 batches of 2,048 hands end just before 8,500,000, where tools/analyze_claims.py starts.
CHOWS = Lesson("chow_head", "chow_rule", "chow_lambda", ("balanced", "never"), ("net-balancedchow", "net-nochow"),
               "net-chowrule", 8_200_000, more_batches=100)


# ---------------------------------------------------------------------------
# Steps 1 and 2: which network, which rule
# ---------------------------------------------------------------------------
def past_score(network, logs=None):
    """Average chips per hand of a network in its 10,000-deal tests, read from the test logs (in the folder
    `logs`, or else next to it). None if there are none."""
    folder, name = logs or os.path.dirname(network), os.path.basename(network).replace(".pt", "")
    scores = []
    for table in ("balanced", "mixed"):
        path = os.path.join(folder, f"dup_{name}_{table}.log")
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                scores += [float(x) for x in re.findall(r"chips per hand vs \S+ ([+-][\d.]+)", f.read())[-1:]]
    return sum(scores) / len(scores) if len(scores) == 2 else None


def best_parent(files, logs=None):
    """The network with the best test results. Missing files are left out."""
    files = [f for f in files if os.path.exists(f)]
    if not files:
        sys.exit("none of the --parent files exists")
    for f in files:
        print(f"  {f}: test score {past_score(f, logs)}", flush=True)
    return max(files, key=lambda f: -999 if past_score(f, logs) is None else past_score(f, logs))


def compare_rules(parent, lesson, deals, workers):
    """Which fixed rule suits this network?"""
    first, second = lesson.rules
    result = evaluate(f"{lesson.players[0]}:{parent}", f"{lesson.players[1]}:{parent}", deals, workers=workers)
    mean, low, high = result["chips"]
    return {"rule": first if mean > 0 else second, f"{first}_vs_{second}": mean, "low": low, "high": high,
            "deals": deals}


# ---------------------------------------------------------------------------
# Steps 3 and 4: play, then copy
# ---------------------------------------------------------------------------
def questions_for(lesson, rows):
    """True for the rows that the new head has to answer."""
    return chow_questions(rows) if lesson is CHOWS else rows["rule"] >= 0


def play_hands(parent, lesson, rule, batches, hands, workers, device, surprise, temperature=TEMPERATURE,
               only_questions=False):
    """The parent plays itself with the fixed rule. Returns (rows, returns, batch number of every row).
    batches: which ones, e.g. range(44). only_questions: keep only the questions for the new head (saves memory)."""
    answers = ({"claims": "rule", "claim_rule": rule} if lesson is PONGS else
               {"claims": "network", "chows": "rule", "chow_rule": rule})
    selfplay = SelfPlay(workers)
    everything, returns, batch_of = {}, [], []
    for batch in batches:
        first = lesson.first_deal + batch * hands
        rows, chips = selfplay.play(parent, range(first, first + hands), 1, temperature, device,
                                    surprise=surprise, **answers)
        if only_questions:
            rows = some_rows(rows, questions_for(lesson, rows))
        for name, column in rows.items():
            everything.setdefault(name, []).append(column)
        returns.append(chips[rows["game"], rows["seat"]] / VALUE_SCALE)
        batch_of.append(torch.full_like(rows["game"], batch))
        if (batch + 1) % 10 == 0:
            print(f"  played {(batch + 1) * hands:,} hands", flush=True)
    selfplay.close()
    return {name: torch.cat(columns) for name, columns in everything.items()}, torch.cat(returns), torch.cat(batch_of)


def soft_answers(rows, doubt):
    """What to copy: the rule's answer gets 1 - doubt, the other allowed answers share `doubt`.
    A copy that is 100% sure of itself would never try anything else in PPO, so it couldn't learn."""
    rule = torch.nn.functional.one_hot(rows["rule"], rows["masks"].shape[1]).float()
    others = rows["masks"].float() - rule
    return (1 - doubt) * rule + doubt * others / others.sum(1, keepdim=True)


def copy_rule(model, train, test, doubt, epochs, lr=3e-3, minibatch=1024, head="claim_head", temperature=TEMPERATURE):
    """Train this head (nothing else) on its questions, with big steps (lr) first and smaller and smaller ones later.
    Keeps the epoch that fits new questions best: the rule's answers AND the wanted doubt. (Counting only the same
    answers isn't enough. A rule that nearly always passes is matched at once, long before the head has learned to
    be sure of it.)"""
    for name, weight in model.named_parameters():
        weight.requires_grad_(name.startswith(head + "."))
    learner = getattr(model, head)
    optimizer = torch.optim.Adam(learner.parameters(), lr=lr)
    target, test_target, best, best_weights = soft_answers(train, doubt), soft_answers(test, doubt), None, None
    for epoch in range(1, epochs + 1):
        optimizer.param_groups[0]["lr"] = lr * (1 - (epoch - 1) / epochs)
        for pick in torch.randperm(len(target), device=target.device).split(minibatch):
            log_probs = torch.log_softmax(choice_scores(model, some_rows(train, pick)) / temperature, dim=1)
            loss = -(target[pick] * log_probs).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        misfit = -(test_target * all_log_probs(model, test, temperature)).sum(1).mean().item()
        agree = agreement(model, test, temperature)["all"]
        print(f"  epoch {epoch:2d}: same answer as the rule on {agree:.2%} of new questions, misfit {misfit:.4f}", flush=True)
        if best is None or misfit < best:
            best, best_weights = misfit, {k: v.clone() for k, v in learner.state_dict().items()}
    learner.load_state_dict(best_weights)


def agreement(model, rows, temperature=TEMPERATURE):
    """Share of questions where the network's favourite answer is the rule's: overall, and split by what
    the rule says and by whose tile it is."""
    probs = all_log_probs(model, rows, temperature).exp()
    same = (probs.argmax(1) == rows["rule"]).float()
    mine = rows["giver"] == 0
    groups = {"all": torch.ones_like(mine), "rule passes": (rows["rule"] == PASS_CHOICE) & ~mine,
              "rule pongs": rows["rule"] == PONG_CHOICE, "rule kongs": (rows["rule"] == KONG_CHOICE) & ~mine,
              "rule chows": rows["rule"] >= FIRST_CHOW, "my own kongs": mine}
    result = {name: same[group].mean().item() for name, group in groups.items() if group.any()}
    result["tries another answer"] = 1 - probs.gather(1, rows["rule"][:, None]).mean().item()
    return result


def load_critic(network, head_file, device):
    """The critic of ml/train_ppo.py: this network's frozen body, with the value head from another file."""
    critic = load_model(network, device, value_head=True)
    critic.value_head.load_state_dict(torch.load(head_file, map_location=device, weights_only=False)["value_head"])
    for name, weight in critic.named_parameters():
        weight.requires_grad_(name.startswith("value_head."))
    return critic


def explained(values, returns):
    """Explained variance: how much of the spread in chips the critic predicts (0 = nothing, 1 = all)."""
    return 1 - ((returns - values).var() / returns.var()).item()


def chow_of_mine(rows, chunk=32768):
    """True for the rows where one of my own chows lies on the table: then there are tiles in my melds
    (line 20 of the grid) that I have fewer than three of there (line 22)."""
    return torch.cat([(states[:, 20] > states[:, 22]).any(dim=1)
                      for states in (unpack_states(part) for part in rows["states"].split(chunk))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", nargs="+", required=True, help="network to start from (several: the best one)")
    ap.add_argument("--logs", help="folder with the test logs of the parents (default: next to each network)")
    ap.add_argument("--chow", action="store_true", help="learn chows instead of pongs and kongs. The parent must "
                    "have a claim head already")
    ap.add_argument("--critic", default="runs/balanced_clone/clone_with_critic.pt",
                    help="network whose frozen body the critic uses, as in ml/train_ppo.py")
    ap.add_argument("--rule", choices=["auto", "greedy", "balanced", "never"], default="auto",
                    help="auto = play to find out. greedy is only for pongs and kongs, never only for chows")
    ap.add_argument("--out", default="runs/claims")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--batches", type=int, default=40, help="batches of hands to learn from")
    ap.add_argument("--more-batches", type=int, help="extra batches that only the new head learns from, not the critic "
                    "(default: 0, with --chow 100)")
    ap.add_argument("--test-batches", type=int, default=4, help="batches kept apart for the check")
    ap.add_argument("--hands", type=int, default=2048, help="hands per batch")
    ap.add_argument("--surprise", type=float, default=0.1, help="share of questions with a random answer")
    ap.add_argument("--doubt", type=float, default=0.1, help="how often the copy tries another answer in PPO")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE, help="use the same as for ml/train_ppo.py: the "
                    "doubt is set for this temperature")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--deals", type=int, default=10_000, help="duplicate deals per match")
    ap.add_argument("--lambda-batches", type=int, default=80, help="batches of 2,048 hands for the reference in step 5")
    ap.add_argument("--only-head", action="store_true", help="nothing for the critic, and no step 5 (see the top of this file)")
    ap.add_argument("--tiny", action="store_true", help="very little of everything, to test the steps")
    args = ap.parse_args(argv)
    lesson = CHOWS if args.chow else PONGS
    if args.rule not in ("auto", *lesson.rules):
        ap.error(f"--rule {args.rule} doesn't fit here, use one of {', '.join(lesson.rules)}")
    if args.more_batches is None:
        args.more_batches = lesson.more_batches
    if args.tiny:
        args.batches, args.test_batches, args.hands, args.epochs, args.deals = 2, 1, 16, 2, 4
        args.more_batches = min(args.more_batches, 1)
        args.lambda_batches = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)

    def out(name):
        return f"{args.out}/{name}"

    def write(name, result):
        """Write to a temporary name first: a half-written result must not look finished."""
        with open(out(name) + ".unfinished", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        os.replace(out(name) + ".unfinished", out(name))
        print(f"  {json.dumps(result)}", flush=True)

    def save(name, network, **changes):
        """A copy of a network file with some entries changed. Also under a temporary name first."""
        torch.save(dict(torch.load(out(network), map_location="cpu"), **changes), out(name) + ".unfinished")
        os.replace(out(name) + ".unfinished", out(name))

    def step(name, title):
        """True if this step still has to be done (its result file isn't there yet)."""
        done = os.path.exists(out(name))
        print(f"[{time.strftime('%H:%M')}] {title}{' (done already)' if done else ''}", flush=True)
        return not done

    if step("parent.pt", "1. choose the parent"):
        parent = best_parent(args.parent, args.logs)
        if args.chow and not torch.load(parent, map_location="cpu").get("claim_head"):
            sys.exit(f"{parent} has no claim head. First teach it pongs and kongs (without --chow)")
        if not args.only_head:
            # The critic this parent trained along the way is in its resume file; carry on from there.
            resume = parent.replace(".pt", "_resume.pt")
            if os.path.exists(resume):
                head = torch.load(resume, map_location="cpu", weights_only=False)["value_head"]
            else:                                                  # not made by PPO: the critic as it is in --critic
                head = load_model(args.critic, value_head=True).value_head.state_dict()
            torch.save({"value_head": head, "parent": parent}, out("parent_critic_head.pt"))
        shutil.copyfile(parent, out("parent.pt.unfinished"))
        os.replace(out("parent.pt.unfinished"), out("parent.pt"))
        print(f"  the parent is {parent}", flush=True)

    if step("rule.json", "2. choose the rule to copy"):
        write("rule.json", {"rule": args.rule} if args.rule != "auto"
              else compare_rules(out("parent.pt"), lesson, args.deals, args.workers))
    with open(out("rule.json"), encoding="utf-8") as f:
        rule = json.load(f)["rule"]
    if not os.path.exists(out("parent_rule.pt")):
        save("parent_rule.pt", "parent.pt", **{lesson.rule: rule})

    if step("copy.json", f"3 and 4. play with the rule {rule!r}, and copy it"):
        parent = load_model(out("parent.pt"), device, value_head=False)
        batches = args.batches + args.test_batches

        def play(which, **options):
            return play_hands(parent, lesson, rule, which, args.hands, args.workers, device, args.surprise,
                              args.temperature, **options)

        rows, returns, batch = play(range(batches), only_questions=args.only_head)
        learn = batch < args.batches                               # split by batch, so by hand
        ask = questions_for(lesson, rows)
        print(f"  {len(returns):,} decisions, of which {ask.sum():,} {'chow' if args.chow else 'pong/kong'} questions "
              f"({ask.sum() / (batches * args.hands):.1f} per hand)", flush=True)
        train, test = some_rows(rows, ask & learn), some_rows(rows, ask & ~learn)
        if args.more_batches:
            more = play(range(batches, batches + args.more_batches), only_questions=True)[0]
            train = {name: torch.cat([column, more[name]]) for name, column in train.items()}
        print(f"  the new head learns from {len(train['rule']):,} questions", flush=True)

        model = load_model(out("parent.pt"), device, value_head=False, **{lesson.head: True})
        copy_rule(model, train, test, args.doubt, args.epochs, head=lesson.head, temperature=args.temperature)
        report = {"questions": len(train["rule"]) + len(test["rule"]), "same answer as the rule": agreement(model, test, args.temperature)}

        def critic_report():
            values, real = critic_values(critic, some_rows(rows, ~learn)), returns[~learn]
            asked = ask[~learn]
            report = {"discards": explained(values[~asked], real[~asked]), "questions": explained(values[asked], real[asked])}
            if after_chow.any():                 # it had never seen a chow. Is its guess right on average?
                report["chips with my chow on the table"] = {"guess": VALUE_SCALE * values[after_chow].mean().item(),
                                                             "real": VALUE_SCALE * real[after_chow].mean().item()}
            return report

        if not args.only_head:
            critic = load_critic(args.critic, out("parent_critic_head.pt"), device)
            after_chow = chow_of_mine(some_rows(rows, ~learn))
            report["critic explains, before"] = critic_report()
            optimizer = torch.optim.Adam(critic.value_head.parameters(), lr=1e-4)
            for _ in range(3):
                train_critic(critic, optimizer, some_rows(rows, learn), returns[learn])
            report["critic explains, after"] = critic_report()
            torch.save({"value_head": critic.value_head.state_dict()}, out("critic_head.pt"))

        save("copy.pt", "parent.pt", state_dict=model.state_dict(), value_head=False,
             **{lesson.head: True, lesson.rule: rule})
        write("copy.json", report)

    if not args.only_head and step("lambda.json", "5. how much of what happens later should count for an answer?"):
        model = load_model(out("copy.pt"), device)
        critic = load_critic(args.critic, out("critic_head.pt"), device)
        match, _ = compare(model, critic, lesson.head, args.workers, device, args.temperature, args.lambda_batches,
                           test_batches=max(2, args.lambda_batches // 4), deals=args.hands // 8, repeats=8)
        match = {name: way.mean(0).tolist() for name, way in match.items()}
        best = max(LAMBDAS, key=lambda lam: match[f"critic, GAE lambda {lam}"][1])
        write("lambda.json", {lesson.lambda_name: best, "match with the true direction [all, without be-more-sure]": match})

    if step("clone.pt", "   save the finished copy"):
        found = {}
        if not args.only_head:
            with open(out("lambda.json"), encoding="utf-8") as f:
                found = {lesson.lambda_name: json.load(f)[lesson.lambda_name]}
        save("clone.pt", "copy.pt", **found)

    if step("level.json", "6. is the copy as strong as the rule?"):
        result = evaluate("net:" + out("clone.pt"), f"{lesson.started_from}:{out('clone.pt')}", args.deals,
                          workers=args.workers)
        mean, low, high = result["chips"]
        write("level.json", {"clone_vs_rule": mean, "low": low, "high": high, "deals": args.deals})


if __name__ == "__main__":
    main()
