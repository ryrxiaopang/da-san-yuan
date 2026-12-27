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
import multiprocessing
import os
import sys
import threading
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.network_bot import CHOW_RULES                    # noqa: E402
from engine.game import Game                               # noqa: E402
from engine.tiles import NUM_TILE_TYPES                    # noqa: E402
from engine.view import view_for                           # noqa: E402
from ml.decisions import (PASS_CHOICE, WITHOUT_CHOW, FixedRules, fixed_move, move,  # noqa: E402
                          questions, rule_choice)
from ml.encode import NUM_PLANES, encode                   # noqa: E402
from ml.model import VALUE_SCALE, build_model, load_model  # noqa: E402
from ml.packed import pack_states, unpack_states           # noqa: E402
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
# Step 1: play. Worker processes run the games; the main process runs the network.
# ---------------------------------------------------------------------------
def advance(game, rule, opponents=None, ask_claims=False, ask_chows=False):
    """Play on until the network has to answer something. Returns (that seat's view, its
    questions, see ml/decisions.py), or None if the hand is over.
    ask_claims: False = the bot `rule` answers the pong/kong questions, the network only discards.
    ask_chows: False = nobody ever chows.
    opponents: {seat: bot} for seats played by a rule-based bot instead of the network
    (that bot makes all of its seat's moves)."""
    while not game.is_over():
        seat = game.to_act()
        view = view_for(game, seat)
        if opponents and seat in opponents:
            game.apply(seat, opponents[seat].choose_action(view))
            continue
        action = fixed_move(view, ask_chows)
        todo = questions(view, ask_chows) if action is None else []
        while action is None and todo[0].is_claim() and not ask_claims:
            action = move(view, todo[0], rule_choice(rule, view, todo[0]))
            todo = todo[1:]
        if action is None:
            return view, todo
        game.apply(seat, action)
    return None


def play_worker(conn):
    """One CPU core. Gets (games to play, ask_claims, ask_chows, name of the bot with the fixed pong/kong
    rule or None, name of the fixed chow rule). Plays those games side by side: sends the main process one
    question per game, all at once, and gets the answers back. When every game is over it sends the chips.
    A game to play is (game number, deal, seats). seats: None (the network in all 4 seats) or 4 names,
    "net" or an opponent bot's name."""
    from tools.evaluate import make_bot
    if threading.current_thread() is threading.main_thread():  # its own process, not SelfPlay(workers=0)
        torch.set_num_threads(1)
    bots = {}                                                  # one copy of each rule-based bot per worker

    def bot(name):
        if name not in bots:
            bots[name] = make_bot(name, None)
        return bots[name]

    while (job := conn.recv()) is not None:
        to_play, ask_claims, ask_chows, claim_rule, chow_rule = job
        rule = FixedRules(claim_rule and bot(claim_rule), CHOW_RULES[chow_rule] and CHOW_RULES[chow_rule]())
        games = {number: Game(**deal_setup(deal)) for number, deal, _ in to_play}
        opponents = {number: {seat: bot(name) for seat, name in enumerate(seats or []) if name != "net"}
                     for number, _, seats in to_play}
        waiting = {number: advance(game, rule, opponents[number], ask_claims, ask_chows)
                   for number, game in games.items()}
        while True:
            waiting = {number: w for number, w in waiting.items() if w is not None}
            if not waiting:
                break
            asked = [(number, view, todo[0]) for number, (view, todo) in waiting.items()]
            conn.send((pack_states(torch.stack([encode(view)[0] for _, view, _ in asked])).numpy(),
                       torch.tensor([q.allowed for _, _, q in asked]).numpy(),
                       [number for number, _, _ in asked], [view.seat for _, view, _ in asked],
                       [q.tile for _, _, q in asked], [q.giver for _, _, q in asked],
                       [rule_choice(rule, view, q) if q.is_claim() else -1 for _, view, q in asked]))
            for (number, view, question), choice in zip(asked, conn.recv()):
                action = move(view, question, choice)
                if action is None:                             # "no kong": on to this seat's next question
                    waiting[number] = (view, waiting[number][1][1:])
                else:
                    games[number].apply(view.seat, action)
                    waiting[number] = advance(games[number], rule, opponents[number], ask_claims, ask_chows)
        conn.send({number: game.result.deltas for number, game in games.items()})


class SelfPlay:
    """Plays many hands at once with the current network in all 4 seats."""

    def __init__(self, workers):
        """workers: CPU cores to use, one process each. 0 = play inside this process: slower, but it
        needs only one copy of PyTorch in memory (for tests and small trials)."""
        self.conns, self.helpers = [], []
        for _ in range(max(workers, 1)):
            ours, theirs = multiprocessing.Pipe()
            kind = multiprocessing.Process if workers else threading.Thread
            helper = kind(target=play_worker, args=(theirs,), daemon=True)
            helper.start()
            self.conns.append(ours)
            self.helpers.append(helper)

    def play(self, model, deals, repeats, temperature, device, seats=None, claims=None, claim_rule="greedy",
             surprise=0.0, chows=None, chow_rule="never"):
        """Returns one row per answer of the network: states (packed), masks, actions, game, seat;
        and chips [deals * repeats, 4]. Game number = deal index * repeats + repeat.
        seats: optional {game number: 4 names} to put opponent bots in some seats
        (see play_worker); rows only come from the network's seats.

        claims: who answers the pong/kong questions?
            None       the fixed rule of the bot `claim_rule`. The network only discards, one row per discard
            "rule"     that fixed rule too, but its questions and answers also become rows, so that
                       a network can learn to copy them (tools/make_claim_clone.py). A share of the
                       questions, `surprise`, gets a random answer instead, so that the rows also
                       show what the rule says in spots it would never get into by itself
            "network"  the network itself (it needs a claim head)
        chows: who answers when a chow is possible? (Only together with claims="network".)
            None       nobody is asked: no chows
            "rule"     the network says whether it would rather pong or kong. If not, the fixed chow rule
                       `chow_rule` decides (or, for a share `surprise` of these questions, chance). The
                       rows are for copying that rule (tools/make_claim_clone.py --chow)
            "network"  the network itself (it needs a chow head)
        With claims "rule" and "network", masks and actions cover the choices of ml/decisions.py (37, or
        40 with chows), and the rows also have tile, giver, and rule: what the fixed rules would answer
        (-1 for a discard). With chows="rule" that is the answer to copy: the network's own favourite if that
        is a pong or a kong, otherwise the chow rule's."""
        if chows and claims != "network":
            raise ValueError('chows only work with claims="network": it is one question')
        seats = seats or {}
        jobs = [(d * repeats + r, deal, seats.get(d * repeats + r))
                for d, deal in enumerate(deals) for r in range(repeats)]
        active = []
        for i, conn in enumerate(self.conns):
            conn.send((jobs[i::len(self.conns)], claims is not None, chows is not None,
                       None if chows == "rule" else claim_rule, chow_rule))
            active.append(conn)
        rows = {}
        chips = torch.zeros(len(jobs), 4)
        while active:
            messages = [(conn, conn.recv()) for conn in active]
            for conn, message in messages:
                if isinstance(message, dict):                  # this worker's games are finished
                    active.remove(conn)
                    for number, deltas in message.items():
                        chips[number] = torch.tensor(deltas, dtype=torch.float32)
            asks = [(conn, m) for conn, m in messages if not isinstance(m, dict)]
            if not asks:
                continue
            batch = {"states": torch.cat([torch.from_numpy(m[0]) for _, m in asks]),
                     "masks": torch.cat([torch.from_numpy(m[1]) for _, m in asks])}
            for i, name in enumerate(("game", "seat", "tile", "giver", "rule"), start=2):
                batch[name] = torch.tensor([x for _, m in asks for x in m[i]])
            batch = {name: column.to(device) for name, column in batch.items()}
            if claims is None:                                 # only discards: 34 choices are enough
                batch["masks"] = batch["masks"][:, :NUM_TILE_TYPES]
                del batch["tile"], batch["giver"], batch["rule"]
            elif not chows:
                batch["masks"] = batch["masks"][:, :WITHOUT_CHOW]
            with torch.no_grad():
                if claims == "rule":                           # the network only throws tiles
                    scores = model(unpack_states(batch["states"]), batch["masks"][:, :NUM_TILE_TYPES])
                elif chows == "rule":                          # the network isn't asked about chows
                    scores = choice_scores(model, dict(batch, masks=batch["masks"][:, :WITHOUT_CHOW]))
                else:
                    scores = choice_scores(model, batch)
                probs = torch.softmax(scores / temperature, dim=1)
            actions = torch.multinomial(probs, 1)[:, 0]        # pick an answer at random, by probability
            if claims == "rule" or chows == "rule":
                random_answer = torch.multinomial(batch["masks"].float(), 1)[:, 0]
                keep = torch.rand(len(actions), device=device) >= surprise
                if claims == "rule":
                    asked, answer = batch["rule"] >= 0, batch["rule"]
                else:
                    asked = batch["masks"][:, WITHOUT_CHOW:].any(dim=1)
                    answer = torch.where(actions == PASS_CHOICE, batch["rule"], actions)
                    favourite = scores.argmax(dim=1)           # its own pong or kong comes before a chow
                    batch["rule"] = torch.where((batch["rule"] >= 0) & (favourite != PASS_CHOICE), favourite,
                                                batch["rule"])
                actions = torch.where(asked, torch.where(keep, answer, random_answer), actions)
            batch["actions"] = actions
            answers, start = actions.tolist(), 0
            for conn, m in asks:
                conn.send(answers[start:start + len(m[2])])
                start += len(m[2])
            for name, column in batch.items():
                rows.setdefault(name, []).append(column)
        return {name: torch.cat(columns) for name, columns in rows.items()}, chips.to(device)

    def close(self):
        for conn in self.conns:
            conn.send(None)
        for helper in self.helpers:
            helper.join()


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
