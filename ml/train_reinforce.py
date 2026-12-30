"""
REINFORCE: the first reinforcement learning (RL) step. A network plays against
itself and learns from the chips it wins and loses, not from GreedyBot's answers.

Two ways to start:
    # from scratch: random weights, knows nothing. Shows whether RL itself works.
    python ml/train_reinforce.py --init scratch --iterations 3000 --deals 64 --workers 14 --check-every 250 --out runs/scratch.pt
    # from the clone: already plays like GreedyBot, RL tries to improve it.
    python ml/train_reinforce.py --init bc_model.pt --iterations 600 --workers 14 --temperature 5 --lr 2e-4 --out runs/reinforce.pt

How it works, one iteration at a time:
    1. PLAY.  The network plays a few thousand hands in all 4 seats. It doesn't always
              throw its favourite tile: it picks at random, following its own
              probabilities, so it sometimes tries something else (exploration).
    2. SCORE. For every discard: advantage = chips this seat ended with - baseline.
              The baseline is "what we'd expect here", so a positive advantage
              means the hand went better than expected.
    3. LEARN. Raise the probability of discards with a positive advantage, lower the
              ones with a negative advantage:
                  loss = - average( log(probability of the discard) x advantage )
              That line is the whole REINFORCE algorithm. Each batch of hands is used
              for exactly one step, then thrown away, because it describes how the
              OLD network plays. (PPO's main trick is reusing a batch safely.)

Baselines (--baseline):
    deal    Every deal (same wall, dealer, wind) is played --repeats times. The baseline
            is the average chips the same seat got in the OTHER plays of that deal.
            The luck of the deal cancels out, as in tools/evaluate.py.
    critic  The value head's guess from what the seat can see. Only the value head
            is trained here; the rest of the critic stays the frozen clone.
    none    No baseline: raw chips.
    A baseline never changes what is learned on average, it only removes noise.

Starting from scratch there is no clone to stay close to, so instead of the safety rope
below, --entropy-weight gives a small reward for staying unsure (entropy = how spread
out the probabilities are). It stops the network settling on one habit too early.

Safety rope (clone only): --kl-weight adds a penalty for drifting away from the clone (KL
    divergence: 0 = identical probabilities, bigger = more different).

--temperature: the clone is almost 100% sure of every tile, so it would never try
    anything new. Dividing its scores by a temperature above 1 makes the
    probabilities less extreme. Its favourite tile stays the same, and the bot
    always throws its favourite when it plays for real (NetworkBot).

Wins, kongs and pongs follow GreedyBot's fixed rules; the network only decides discards. (The
self-play below can also ask a network about pongs, kongs and chows, if it has the heads for it:
ml/train_ppo.py does.)
"""

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.network_bot import CHOW_RULES                    # noqa: E402
from engine.tiles import NUM_TILE_TYPES                    # noqa: E402
from ml.decisions import PASS_CHOICE, WITHOUT_CHOW         # noqa: E402
from ml.encode import NUM_PLANES                           # noqa: E402
from ml.model import VALUE_SCALE, build_model, load_model  # noqa: E402
from ml.packed import questions_as_tensors, unpack_states  # noqa: E402
from ml.tables import NetSeat, Tables                      # noqa: E402
from tools.evaluate import deal_setup, evaluate            # noqa: E402

FIRST_TRAIN_DEAL = 10_000_000      # training walls: never used for cloning, checks or the final test
FIRST_CHECK_DEAL = 6_000_000       # walls for the checks during training (final test: 5,000,000)


def choice_scores(network, rows):
    """The network's scores for some rows of self-play: one per choice in rows["masks"]. That is 34 tiles,
    37 choices if the rows also hold pong/kong questions, or all 40 of ml/decisions.py with chows."""
    states = unpack_states(rows["states"])
    if "tile" in rows:
        return network.all_scores(states, rows["masks"], rows["tile"], rows["giver"])
    return network(states, rows["masks"])


# ---------------------------------------------------------------------------
# Step 1: play. Worker processes run the games (ml/tables.py); this process runs the network.
# ---------------------------------------------------------------------------
class SelfPlay:
    """Plays many hands at once with the current network in all 4 seats."""

    def __init__(self, workers):
        """workers: CPU cores to use, one process each. 0 = play inside this process: slower, but it
        needs the least memory (for tests and small trials)."""
        self.tables = Tables(workers)

    def play(self, model, deals, repeats, temperature, device, seats=None, claims=None, claim_rule="greedy",
             surprise=0.0, chows=None, chow_rule="never", rule_every=1, meanwhile=None, every_log_prob=False, dangers=False):
        """Returns one row per answer of the network: states (packed), masks, actions, log_prob, sure, game, seat;
        and chips [deals * repeats, 4]. Game number = deal index * repeats + repeat.
        log_prob: the logarithm of how likely the network was to pick this answer. sure: how likely it was to pick its
        favourite, from 0 to 1. (Both are left out if it copies a rule.) every_log_prob: also log_probs, the same logarithm
        for every answer it could have given [rows, choices].
        dangers: also a column dangers [rows, 34]: the tai that somebody would have won with on each tile, if it had been thrown then
        (0 = nobody). That is hindsight, only for judging the answers. Never give it to the network.
        seats: optional {game number: 4 names} to put opponent bots in some seats: "net" or a bot's
        name. Rows only come from the network's seats.

        claims: who answers the pong/kong questions?
            None       the fixed rule of the bot `claim_rule`. The network only discards, one row per discard
            "rule"     that fixed rule too, but its questions and answers also become rows, so that
                       a network can learn to copy them (tools/make_claim_clone.py). A share of the
                       questions, `surprise`, gets a random answer instead, so that the rows also
                       show what the rule says in spots it would never get into by itself
            "network"  the network itself (it needs a claim head)
        chows: who answers when a chow is possible? ("rule" and "network" only together with claims="network")
            None       the fixed rule `chow_rule`, if the player doesn't want a pong or a kong. No rows about chows
            "rule"     that fixed rule too, but its questions and answers also become rows, so that a network can
                       learn to copy them (tools/make_claim_clone.py --chow). For a share `surprise` of these
                       questions chance decides
            "network"  the network itself (it needs a chow head)
        With claims "rule" and "network", masks and actions cover the choices of ml/decisions.py (37, or
        40 with chows), and the rows also have tile, giver, and rule: what the fixed rules would answer
        (-1 for a discard). With chows="rule" that is the answer to copy: the network's own favourite if that
        is a pong or a kong, otherwise the chow rule's.
        rule_every: working out what the fixed rules would answer takes a fifth of the playing time. If nobody has
        to copy them, some of the hands are enough: 9 = every ninth hand. In the other hands rule is always -1.
        meanwhile: other work to get on with while the workers play (see Tables.play)."""
        if chows and claims != "network":
            raise ValueError('chows only work with claims="network": it is one question')
        if rule_every > 1 and "rule" in (claims, chows):
            raise ValueError("to copy the fixed rule, its answers are needed in every hand")
        chow_bot = CHOW_RULES[chow_rule]
        network = NetSeat(asked=claims is not None, rule=None if chows == "rule" else claim_rule,
                          chows=chows is not None, chow_rule=chow_bot and chow_bot.name, dangers=dangers)
        quiet = network._replace(tell_rule=False)
        seats, hands = seats or {}, []
        for d, deal in enumerate(deals):
            for number in range(d * repeats, (d + 1) * repeats):
                names = seats.get(number) or ["net"] * 4
                player = network if number % rule_every == 0 else quiet
                hands.append((number, deal_setup(deal), [player if name == "net" else name for name in names]))
        rows = {}

        def answer(batch):
            """Pick the network's answers to a batch of questions, and keep the questions and answers as rows."""
            q = questions_as_tensors(batch, device)
            new = {"states": q["states"], "masks": q["allowed"], "game": q["hand"], "seat": q["seat"]}
            if dangers:
                new["dangers"] = q["dangers"]
            if claims is None:                                 # only discards: 34 choices are enough
                new["masks"] = new["masks"][:, :NUM_TILE_TYPES]
            else:
                new.update(tile=q["tile"], giver=q["giver"], rule=q["rule"])
                if not chows:
                    new["masks"] = new["masks"][:, :WITHOUT_CHOW]
            with torch.no_grad():
                if claims == "rule":                           # the network only throws tiles
                    scores = model(unpack_states(new["states"]), new["masks"][:, :NUM_TILE_TYPES])
                elif chows == "rule":                          # the network isn't asked about chows
                    scores = choice_scores(model, dict(new, masks=new["masks"][:, :WITHOUT_CHOW]))
                else:
                    scores = choice_scores(model, new)
                probs = torch.softmax(scores / temperature, dim=1)
            actions = torch.multinomial(probs, 1)[:, 0]        # pick an answer at random, by probability
            if claims == "rule" or chows == "rule":
                random_answer = torch.multinomial(new["masks"].float(), 1)[:, 0]
                keep = torch.rand(len(actions), device=device) >= surprise
                if claims == "rule":
                    asked, copied = new["rule"] >= 0, new["rule"]
                else:
                    asked = new["masks"][:, WITHOUT_CHOW:].any(dim=1)
                    copied = torch.where(actions == PASS_CHOICE, new["rule"], actions)
                    favourite = scores.argmax(dim=1)           # its own pong or kong comes before a chow
                    new["rule"] = torch.where((new["rule"] >= 0) & (favourite != PASS_CHOICE), favourite, new["rule"])
                actions = torch.where(asked, torch.where(keep, copied, random_answer), actions)
            else:
                new["log_prob"] = probs.gather(1, actions[:, None])[:, 0].log()
                if every_log_prob:
                    new["log_probs"] = F.log_softmax(scores / temperature, dim=1)
                new["sure"] = probs.max(dim=1).values
            new["actions"] = actions
            for name, column in new.items():
                rows.setdefault(name, []).append(column)
            return actions.tolist()

        results = self.tables.play(hands, answer, meanwhile=meanwhile)
        chips = torch.tensor([results[number].deltas for number in range(len(hands))], dtype=torch.float32)
        return {name: torch.cat(columns) for name, columns in rows.items()}, chips.to(device)

    def close(self):
        self.tables.close()


# ---------------------------------------------------------------------------
# Step 2: score. How much better than expected did each hand go?
# ---------------------------------------------------------------------------
def same_deal_baseline(chips, repeats):
    """chips [deals * repeats, 4] -> for every game and seat, the average chips of that
    seat in the OTHER plays of the same deal. Its own play is left out: otherwise
    a lucky play would raise its own baseline."""
    grouped = chips.view(-1, repeats, 4)
    others = (grouped.sum(dim=1, keepdim=True) - grouped) / (repeats - 1)
    return others.reshape(-1, 4)


# ---------------------------------------------------------------------------
# Step 3: learn. One REINFORCE step on one batch of hands.
# ---------------------------------------------------------------------------
def reinforce_step(model, clone, optimizer, rows, returns, advantage, temperature,
                   kl_weight, train_critic, chunk=8192, entropy_weight=0.0):
    """returns and advantage are per discard, in chips / VALUE_SCALE. The batch is too big
    for the GPU in one go, so gradients are added up chunk by chunk, then one step is taken.
    clone is None when training from scratch: then there is no KL penalty."""
    n = len(rows["actions"])
    optimizer.zero_grad()
    stats = {"kl": 0.0, "entropy": 0.0, "changed": 0.0}
    for start in range(0, n, chunk):
        part = slice(start, start + chunk)
        states, masks = unpack_states(rows["states"][part]), rows["masks"][part]
        log_probs = F.log_softmax(model(states, masks) / temperature, dim=1)
        chosen = log_probs.gather(1, rows["actions"][part][:, None])[:, 0]
        policy_loss = -(chosen * advantage[part]).sum() / n                 # <- REINFORCE
        entropy = -(log_probs.exp() * log_probs).sum() / n                   # how unsure it is
        loss = policy_loss - entropy_weight * entropy
        if clone is not None:
            with torch.set_grad_enabled(train_critic):
                clone_logits, value = clone.forward_with_value(states, masks, want_value=train_critic)
            clone_log_probs = F.log_softmax(clone_logits.detach() / temperature, dim=1)
            kl = (log_probs.exp() * (log_probs - clone_log_probs)).sum() / n  # distance from the clone
            loss = loss + kl_weight * kl
            if train_critic:
                loss = loss + F.mse_loss(value, returns[part], reduction="sum") / n
            stats["kl"] += kl.item()
            stats["changed"] += (log_probs.argmax(1) != clone_logits.argmax(1)).sum().item() / n
        loss.backward()
        stats["entropy"] += entropy.item()
    stats["grad"] = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    optimizer.step()
    return stats


def critic_values(clone, rows, chunk=32768):
    """The critic's guess (chips / VALUE_SCALE) for every row."""
    with torch.no_grad():
        return torch.cat([clone.forward_with_value(unpack_states(s), m[:, :NUM_TILE_TYPES])[1]
                          for s, m in zip(rows["states"].split(chunk), rows["masks"].split(chunk))])


def main():
    ap = argparse.ArgumentParser(description="REINFORCE self-play training (see the top of this file)")
    ap.add_argument("--init", default="bc_model.pt", help="clone to start from, or 'scratch' for random weights")
    ap.add_argument("--model", default="suitgrid", help="network type for --init scratch")
    ap.add_argument("--out", default="runs/reinforce.pt")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--deals", type=int, default=256, help="different deals per iteration")
    ap.add_argument("--repeats", type=int, default=8, help="times each deal is played")
    ap.add_argument("--baseline", choices=["deal", "critic", "none"], default="deal")
    ap.add_argument("--temperature", type=float, help="default: 3 from a clone, 1 from scratch")
    ap.add_argument("--lr", type=float, help="default: 1e-5 from a clone, 3e-4 from scratch")
    ap.add_argument("--entropy-weight", type=float, help="default: 0 from a clone, 0.01 from scratch")
    ap.add_argument("--kl-weight", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-every", type=int, default=0,
                    help="every N iterations, save and play duplicate deals vs GreedyBot (0 = never)")
    ap.add_argument("--check-deals", type=int, default=2000)
    args = ap.parse_args()
    if args.baseline == "deal" and args.repeats < 2:
        ap.error("--baseline deal needs --repeats of at least 2")
    scratch = args.init == "scratch"
    if scratch and args.baseline == "critic":
        ap.error("--baseline critic needs a clone with a trained value head")
    for name, from_clone, from_scratch in [("temperature", 3.0, 1.0), ("lr", 1e-5, 3e-4),
                                           ("entropy_weight", 0.0, 0.01)]:
        if getattr(args, name) is None:
            setattr(args, name, from_scratch if scratch else from_clone)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # eval() mode also while learning: dropout off, so the network that is graded is
    # exactly the network that played.
    train_critic = args.baseline == "critic"
    if scratch:
        model, clone = build_model(args.model, NUM_PLANES).to(device).eval(), None
        checkpoint = {"num_planes": NUM_PLANES, "model_type": args.model}
    else:
        model = load_model(args.init, device)
        clone = load_model(args.init, device, value_head=True)
        for name, weight in clone.named_parameters():          # only the critic's value head may learn
            weight.requires_grad_(name.startswith("value_head."))
        model.value_head = None                                # the player is just the discard part
        checkpoint = torch.load(args.init, map_location="cpu")
    groups = [{"params": list(model.parameters()), "lr": args.lr}]
    if train_critic:
        groups.append({"params": list(clone.value_head.parameters()), "lr": 1e-4})
    optimizer = torch.optim.Adam(groups)

    def save(path, iteration):
        new = dict(checkpoint, state_dict=model.state_dict(), value_head=False,
                   reinforce={"iteration": iteration, **vars(args)})
        torch.save(new, path)

    def note(**record):
        """Add one line to the history file (runs/NAME.jsonl), for drawing learning curves."""
        with open(args.out.replace(".pt", ".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def check(iteration):
        """Save the network, then play duplicate deals with it against 3 GreedyBots."""
        path = args.out.replace(".pt", f"_{iteration}.pt")
        save(path, iteration)
        result = evaluate("net", "greedy", args.check_deals, FIRST_CHECK_DEAL, args.workers, path)
        mean, low, high = result["chips"]
        note(iteration=iteration, chips=mean, low=low, high=high, win_rate=result["win_rate"],
             deal_in_rate=result["deal_in_rate"], agreement=result["agreement"][0])
        print(f"  check after {iteration} iterations: {mean:+.3f} chips per hand vs GreedyBot "
              f"(95% CI {low:+.3f} to {high:+.3f}), won {result['win_rate']:.1%}, "
              f"same discard as GreedyBot {result['agreement'][0]:.1%}", flush=True)

    print(f"REINFORCE from {args.init} on {device}: {args.deals} deals x {args.repeats} plays per "
          f"iteration, baseline {args.baseline}, temperature {args.temperature}, lr {args.lr}", flush=True)
    selfplay = SelfPlay(args.workers)
    open(args.out.replace(".pt", ".jsonl"), "w").close()       # start a fresh history file
    if scratch and args.check_every:
        check(0)                                               # how bad is an untrained network?
    next_deal = FIRST_TRAIN_DEAL + args.seed * 10_000_000
    for iteration in range(1, args.iterations + 1):
        start = time.time()
        deals = range(next_deal, next_deal + args.deals)
        next_deal += args.deals
        rows, chips = selfplay.play(model, deals, args.repeats, args.temperature, device)
        play_time = time.time() - start

        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        if args.baseline == "deal":
            expected = same_deal_baseline(chips, args.repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
        elif args.baseline == "critic":
            expected = critic_values(clone, rows)
        else:
            expected = torch.zeros_like(returns)
        advantage = returns - expected
        stats = reinforce_step(model, clone, optimizer, rows, returns, advantage,
                               args.temperature, args.kl_weight, train_critic,
                               entropy_weight=args.entropy_weight)
        note(iteration=iteration, draws=(chips == 0).all(dim=1).float().mean().item(),
             discards_per_hand=len(returns) / len(chips), entropy=stats["entropy"])
        if iteration % 10 == 0 or iteration <= 3:
            # "noise left": spread of the advantages compared to raw chips (lower = better baseline)
            print(f"iter {iteration:4d}  {chips.shape[0] / play_time:4.0f} hands/s  "
                  f"{time.time() - start:4.1f}s  noise left {(advantage.var() / returns.var()).item():4.0%}  "
                  f"draws {(chips == 0).all(dim=1).float().mean().item():4.1%}  "
                  f"entropy {stats['entropy']:.3f}  KL {stats['kl']:.4f}  "
                  f"favourite changed {stats['changed']:.2%}  grad {stats['grad']:.3f}", flush=True)
        if args.check_every and iteration % args.check_every == 0:
            check(iteration)
    save(args.out, args.iterations)
    selfplay.close()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
