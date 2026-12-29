"""
Teach a trained discard network to answer "pass, pong or kong?" the way a fixed rule does:

    python tools/make_claim_clone.py --parent runs/r2_s0.pt --out runs/claims --workers 14
    python tools/make_claim_clone.py --parent runs/r2_s0.pt --out runs/tiny --tiny      # a minute, to test the steps

Why copy a rule first? It is the same idea as cloning before RL for the discards: PPO then starts from
the level we already have, instead of from ponging at random. PPO (ml/train_ppo.py) does the improving.

Steps:
  1. parent   copy the discard network to OUT/parent.pt. If several files are given, take the one with the
              best 10,000-deal test results (runs/dup_NAME_balanced.log and runs/dup_NAME_mixed.log)
  2. rule     which rule to copy, GreedyBot's or BalancedBot's? The parent with BalancedBot's rule plays
              duplicate deals against itself with GreedyBot's rule. The better rule is copied
  3. play     the parent plays itself with that rule. All pong/kong questions and the rule's answers are kept.
              A few questions get a random answer, so that the network also learns what the rule says in
              spots it would not get into by itself
  4. copy     train only the new claim head to give the rule's answers. The rest of the network is frozen,
              so its discards stay exactly the parent's.
              The critic practises on the same hands: it has never seen a pong/kong question before
  5. lambda   how much of what happens later should count when PPO judges a pong? Measured the same way
              as for the discards (tools/compare_baselines.py). The best value is saved in clone.pt, and
              ml/train_ppo.py uses it
  6. check    duplicate deals against the parent with the rule (level = a good copy)

Results in OUT:
  clone.pt, critic_head.pt    for ml/train_ppo.py: --init and --critic-head
  parent.pt                   the parent exactly as it was
  parent_rule.pt              the parent playing with the better rule: what training starts level with
  rule.json, copy.json, lambda.json, level.json     what steps 2, 4, 5 and 6 found (level.json comes last)
Run the same command again after a power cut: finished steps are skipped.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.decisions import KONG_CHOICE, NUM_CHOICES, PASS_CHOICE, PONG_CHOICE          # noqa: E402
from ml.model import VALUE_SCALE, load_model                                         # noqa: E402
from ml.train_ppo import all_log_probs, some_rows, train_critic                      # noqa: E402
from ml.train_reinforce import SelfPlay, choice_scores, critic_values                # noqa: E402
from tools.compare_baselines import compare                                          # noqa: E402
from tools.evaluate import evaluate                                                  # noqa: E402

FIRST_CLONE_DEAL = 8_000_000      # walls used by nothing else
TEMPERATURE = 5.0                 # the same as in the PPO runs so far; --temperature changes it
LAMBDAS = (0.95, 0.8, 0.5)        # lambda 0 is left out: it would trust the critic's very next guess completely


# ---------------------------------------------------------------------------
# Steps 1 and 2: which network, which rule
# ---------------------------------------------------------------------------
def past_score(network):
    """Average chips per hand of a network in its 10,000-deal tests, read from the test logs next to it.
    None if there are none."""
    folder, name = os.path.dirname(network), os.path.basename(network).replace(".pt", "")
    scores = []
    for table in ("balanced", "mixed"):
        path = os.path.join(folder, f"dup_{name}_{table}.log")
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                scores += [float(x) for x in re.findall(r"chips per hand vs \S+ ([+-][\d.]+)", f.read())[-1:]]
    return sum(scores) / len(scores) if len(scores) == 2 else None


def best_parent(files):
    """The network with the best test results. Missing files are left out."""
    files = [f for f in files if os.path.exists(f)]
    if not files:
        sys.exit("none of the --parent files exists")
    for f in files:
        print(f"  {f}: test score {past_score(f)}", flush=True)
    return max(files, key=lambda f: -999 if past_score(f) is None else past_score(f))


def compare_rules(parent, deals, workers):
    """Which fixed rule suits this network's discards?"""
    result = evaluate("net-balanced:" + parent, "net-greedy:" + parent, deals, workers=workers)
    mean, low, high = result["chips"]
    return {"rule": "balanced" if mean > 0 else "greedy", "balanced_vs_greedy": mean, "low": low, "high": high,
            "deals": deals}


# ---------------------------------------------------------------------------
# Steps 3 and 4: play, then copy
# ---------------------------------------------------------------------------
def play_hands(parent, rule, batches, hands, workers, device, surprise, temperature=TEMPERATURE):
    """The parent plays itself with the fixed rule. Returns (rows, returns, batch number of every row)."""
    selfplay = SelfPlay(workers)
    everything, returns, batch_of = {}, [], []
    for batch in range(batches):
        first = FIRST_CLONE_DEAL + batch * hands
        rows, chips = selfplay.play(parent, range(first, first + hands), 1, temperature, device,
                                    claims="rule", claim_rule=rule, surprise=surprise)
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
    rule = torch.nn.functional.one_hot(rows["rule"], NUM_CHOICES).float()
    others = rows["masks"].float() - rule
    return (1 - doubt) * rule + doubt * others / others.sum(1, keepdim=True)


def copy_rule(model, train, test, doubt, epochs, lr=1e-3, minibatch=1024, temperature=TEMPERATURE):
    """Train the claim head (nothing else) on pong/kong questions. Keeps the best epoch."""
    for name, weight in model.named_parameters():
        weight.requires_grad_(name.startswith("claim_head."))
    optimizer = torch.optim.Adam(model.claim_head.parameters(), lr=lr)
    target, best, best_weights = soft_answers(train, doubt), -1.0, None
    for epoch in range(1, epochs + 1):
        for pick in torch.randperm(len(target), device=target.device).split(minibatch):
            log_probs = torch.log_softmax(choice_scores(model, some_rows(train, pick)) / temperature, dim=1)
            loss = -(target[pick] * log_probs).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        agree = agreement(model, test, temperature)["all"]
        print(f"  epoch {epoch:2d}: same answer as the rule on {agree:.2%} of new questions", flush=True)
        if agree > best:
            best, best_weights = agree, {k: v.clone() for k, v in model.claim_head.state_dict().items()}
    model.claim_head.load_state_dict(best_weights)


def agreement(model, rows, temperature=TEMPERATURE):
    """Share of questions where the network's favourite answer is the rule's: overall, and split by what
    the rule says and by whose tile it is."""
    probs = all_log_probs(model, rows, temperature).exp()
    same = (probs.argmax(1) == rows["rule"]).float()
    mine = rows["giver"] == 0
    groups = {"all": torch.ones_like(mine), "rule passes": (rows["rule"] == PASS_CHOICE) & ~mine,
              "rule pongs": rows["rule"] == PONG_CHOICE, "rule kongs": (rows["rule"] == KONG_CHOICE) & ~mine,
              "my own kongs": mine}
    result = {name: same[group].mean().item() for name, group in groups.items() if group.any()}
    result["tries another answer"] = 1 - probs.gather(1, rows["rule"][:, None]).mean().item()
    return result


def load_critic(network, head_file, device):
    """The critic of ml/train_ppo.py: this network's frozen body, with the value head from another file."""
    critic = load_model(network, device, value_head=True)
    head = torch.load(head_file, map_location=device, weights_only=False)["value_head"]
    if head is not None:
        critic.value_head.load_state_dict(head)
    for name, weight in critic.named_parameters():
        weight.requires_grad_(name.startswith("value_head."))
    return critic


def explained(values, returns):
    """Explained variance: how much of the spread in chips the critic predicts (0 = nothing, 1 = all)."""
    return 1 - ((returns - values).var() / returns.var()).item()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", nargs="+", required=True, help="discard network to start from (several: the best one)")
    ap.add_argument("--critic", default="runs/balanced_clone/clone_with_critic.pt",
                    help="network whose frozen body the critic uses, as in ml/train_ppo.py")
    ap.add_argument("--rule", choices=["auto", "greedy", "balanced"], default="auto", help="auto = play to find out")
    ap.add_argument("--out", default="runs/claims")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--batches", type=int, default=40, help="batches of hands to learn from")
    ap.add_argument("--test-batches", type=int, default=4, help="batches kept apart for the check")
    ap.add_argument("--hands", type=int, default=2048, help="hands per batch")
    ap.add_argument("--surprise", type=float, default=0.1, help="share of questions with a random answer")
    ap.add_argument("--doubt", type=float, default=0.1, help="how often the copy tries another answer in PPO")
    ap.add_argument("--temperature", type=float, default=TEMPERATURE, help="use the same as for ml/train_ppo.py: the "
                    "doubt is set for this temperature")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--deals", type=int, default=10_000, help="duplicate deals per match")
    ap.add_argument("--lambda-batches", type=int, default=80, help="batches of 2,048 hands for the reference in step 5")
    ap.add_argument("--tiny", action="store_true", help="very little of everything, to test the steps")
    args = ap.parse_args(argv)
    if args.tiny:
        args.batches, args.test_batches, args.hands, args.epochs, args.deals = 2, 1, 16, 2, 4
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
        parent = best_parent(args.parent)
        # The critic this parent trained along the way is in its resume file; carry on from there.
        head, resume = None, parent.replace(".pt", "_resume.pt")
        if os.path.exists(resume):
            head = torch.load(resume, map_location="cpu", weights_only=False)["value_head"]
        torch.save({"value_head": head, "parent": parent}, out("parent_critic_head.pt"))
        shutil.copyfile(parent, out("parent.pt.unfinished"))
        os.replace(out("parent.pt.unfinished"), out("parent.pt"))
        print(f"  the parent is {parent}", flush=True)

    if step("rule.json", "2. choose the rule to copy"):
        write("rule.json", {"rule": args.rule} if args.rule != "auto"
              else compare_rules(out("parent.pt"), args.deals, args.workers))
    with open(out("rule.json"), encoding="utf-8") as f:
        rule = json.load(f)["rule"]
    if not os.path.exists(out("parent_rule.pt")):
        save("parent_rule.pt", "parent.pt", claim_rule=rule)

    if step("copy.json", f"3 and 4. play with {rule}'s rule, and copy it"):
        parent = load_model(out("parent.pt"), device, value_head=False)
        rows, returns, batch = play_hands(parent, rule, args.batches + args.test_batches, args.hands, args.workers,
                                          device, args.surprise, args.temperature)
        learn, ask = batch < args.batches, rows["rule"] >= 0       # split by batch, so by hand
        print(f"  {len(returns):,} decisions, of which {ask.sum():,} pong/kong questions "
              f"({ask.sum() / ((args.batches + args.test_batches) * args.hands):.1f} per hand)", flush=True)

        model = load_model(out("parent.pt"), device, value_head=False, claim_head=True)
        test = some_rows(rows, ask & ~learn)
        copy_rule(model, some_rows(rows, ask & learn), test, args.doubt, args.epochs, temperature=args.temperature)

        critic = load_critic(args.critic, out("parent_critic_head.pt"), device)

        def critic_report():
            values = critic_values(critic, some_rows(rows, ~learn))
            asked = ask[~learn]
            return {"discards": explained(values[~asked], returns[~learn][~asked]),
                    "questions": explained(values[asked], returns[~learn][asked])}

        before = critic_report()
        optimizer = torch.optim.Adam(critic.value_head.parameters(), lr=1e-4)
        for _ in range(3):
            train_critic(critic, optimizer, some_rows(rows, learn), returns[learn])

        save("copy.pt", "parent.pt", state_dict=model.state_dict(), value_head=False, claim_head=True, claim_rule=rule)
        torch.save({"value_head": critic.value_head.state_dict()}, out("critic_head.pt"))
        write("copy.json", {"questions": int(ask.sum()),
                            "same answer as the rule": agreement(model, test, args.temperature),
                            "critic explains, before": before, "critic explains, after": critic_report()})

    if step("lambda.json", "5. how much of what happens later should count for a pong?"):
        model = load_model(out("copy.pt"), device)
        critic = load_critic(args.critic, out("critic_head.pt"), device)
        match, _ = compare(model, critic, True, args.workers, device, args.temperature, args.lambda_batches,
                           test_batches=max(2, args.lambda_batches // 4), deals=args.hands // 8, repeats=8)
        match = {name: way.mean(0).tolist() for name, way in match.items()}
        best = max(LAMBDAS, key=lambda lam: match[f"critic, GAE lambda {lam}"][1])
        write("lambda.json", {"claim_lambda": best, "match with the true direction [all, without be-more-sure]": match})

    if step("clone.pt", "   save the finished copy"):
        with open(out("lambda.json"), encoding="utf-8") as f:
            save("clone.pt", "copy.pt", claim_lambda=json.load(f)["claim_lambda"])

    if step("level.json", "6. is the copy as strong as the rule?"):
        result = evaluate("net:" + out("clone.pt"), "net-rule:" + out("clone.pt"), args.deals, workers=args.workers)
        mean, low, high = result["chips"]
        write("level.json", {"clone_vs_rule": mean, "low": low, "high": high, "deals": args.deals})


if __name__ == "__main__":
    main()
