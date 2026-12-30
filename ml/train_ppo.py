"""
PPO (proximal policy optimization): REINFORCE plus safety limits, so every batch of
hands can be learned from several times instead of once.

    python ml/train_ppo.py --init bc_model.pt --iterations 300 --workers 14 --check-every 100 --out runs/ppo.pt

Read ml/train_reinforce.py first: the self-play, the fixed rules for wins/kongs/pongs, the
temperature, the same-deal baseline and the KL rope to the clone are the same and are imported
from there. What PPO changes is only the LEARN step:

    REINFORCE  one small step per batch, then the batch is thrown away.
    PPO        cuts the batch into mini-batches and goes through it --epochs times, so
               it takes many steps per batch.

Why that needs a limit: the batch shows how the OLD network plays. After a few steps the
network has changed, and the old hands say less and less about it. PPO therefore looks at
    ratio = new probability of the discard / old probability of the discard
and stops rewarding a change once the ratio leaves 1 - clip .. 1 + clip (0.8 to 1.2). If a
discard was good, making it 20% more likely is worth something; making it 5 times more
likely on the evidence of the same few hands is not. A second brake: if the network has moved too
far from the old one on average (--target-kl), the rest of the epochs are skipped.

Advantages (--baseline), "how much better than expected did it go?":
    deal    chips - average chips of the same seat in the other plays of the same deal
            (unbiased, removes the luck of the deal; see train_reinforce.py)
    critic  GAE (generalized advantage estimation). The value head guesses the chips at every
            discard. A discard gets credit for how the guess changed right after it, plus
            a shrinking share (--gae-lambda per step) of the later changes.
            lambda 1 = final chips - guess (noisy, but not fooled by a bad critic),
            lambda 0 = only the next change (calm, but only as good as the critic).

The critic is a network of its own. What it learns from, how it judges the answers, and the options that make its judgement better
(--train-critic, --critic-results, --danger, --every-answer and so on) are explained in ml/critic.py.

A calm bot. Every lesson moves the network a bit in the right direction and a bit in a random one, because of the luck in its hands. Over
many rounds the random moves partly cancel out. --calm-network 0.97 uses that: the bot that is saved is the average of the network over the
rounds so far, and the last 33 rounds or so count most (in every round the average keeps 97%). The network that learns goes on as
usual. It is saved too, as NAME_last.pt. To train on: --init NAME_last.pt --calm-start NAME.pt, so that both go on where they were.

Pongs and kongs: if the starting network has a claim head (made by tools/make_claim_clone.py), it is
also asked "pass, pong or kong?" (ml/decisions.py), and those answers are learned in exactly the
same way as the discards: same clip, same rope, same advantages. Without a claim head pongs and kongs
follow a fixed rule, as before. The log compares its answers with that rule's.
Chows: the same again, if the starting network also has a chow head (tools/make_claim_clone.py --chow).
Without one they follow the fixed rule in the network's file ("never", or BalancedChowBot's rule).

Power cuts: every --resume-every iterations the whole training state (network, critic, both
optimizers, which deals come next, random numbers) is saved to runs/NAME_resume.pt. Run the same
command again with --resume and it carries on from there.
"""

import argparse
import copy
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.critic import Critic, chow_questions, claim_questions, in_parts, move_towards, some_rows      # noqa: E402
from ml.decisions import PASS_CHOICE                       # noqa: E402
from ml.model import VALUE_SCALE, load_model               # noqa: E402
from ml.train_reinforce import (FIRST_CHECK_DEAL, FIRST_TRAIN_DEAL, SelfPlay,  # noqa: E402
                                choice_scores, same_deal_baseline)
from tools.evaluate import evaluate                        # noqa: E402

# The 16-bit numbers of --short-numbers. There are two kinds. bfloat16 is easier to use, but it rounds ten times more
# coarsely, and that showed in the lessons. float16 is as fast and gives nearly the same lessons as 32-bit numbers.
SHORT_NUMBERS = torch.float16
# The log compares the network's pongs, kongs and chows with the fixed rule's. Working out the rule's answers takes a fifth of
# the playing time, so only every ninth hand has them. (Not every eighth: half of 14 workers would get all of those.)
RULE_EVERY = 9


def scale_advantage(advantage, normalize=False, cap=0.0):
    """Optional clean-up of a batch of advantages before learning from them.
    normalize: shift and scale to average 0 and spread (standard deviation) 1, so that --kl-weight and
               --entropy-weight mean the same whether this batch had big or small hands.
    cap:       pull advantages beyond this many standard deviations back to that limit, so that a few
               very big hands (or very unlucky ones) can't decide the whole lesson. 0 = off."""
    mean, spread = advantage.mean(), advantage.std().clamp(min=1e-6)
    if cap:
        advantage = advantage.clamp(mean - cap * spread, mean + cap * spread)
    if normalize:
        advantage = (advantage - advantage.mean()) / advantage.std().clamp(min=1e-6)
    return advantage


def clipped_objective(new_log_prob, old_log_prob, advantage, clip):
    """PPO's score per discard (higher = better). Taking the smaller of the two means a change
    beyond the clip range earns nothing extra, but undoing a bad change always counts."""
    ratio = (new_log_prob - old_log_prob).exp()
    return torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def share(yes_or_no):
    """How often it is True, from 0 to 1 (0 if there is nothing to count)."""
    return yes_or_no.float().mean().item() if len(yes_or_no) else 0.0


def all_log_probs(network, rows, temperature):
    """Log probability of every choice for every row, without learning."""
    return in_parts(lambda part: F.log_softmax(choice_scores(network, some_rows(rows, part)) / temperature, dim=1), len(rows["actions"]))


def ppo_update(model, clone, optimizer, rows, advantage, temperature, epochs=3, minibatch=8192, clip=0.2, target_kl=0.01,
               kl_weight=0.02, entropy_weight=0.0, sample=8192, old=None, useful=None):
    """Learn from one batch of hands. Returns numbers for the log. They come from a sample of the rows, spread
    evenly over the batch: measuring all of them would take longer than learning from them.
    advantage: one number per row, for the answer that was played. Or a table [N, choices] with one for every answer
        (Critic.score in ml/critic.py).
    old: the logarithm of how likely each answer was when it was played (with a table: of every answer). If it isn't given, it is
        worked out here.
    useful: True for the rows to learn from, False for those to skip (default: learn from all)."""
    n = len(rows["actions"])
    chosen, every_answer = rows["actions"][:, None], advantage.dim() == 2
    if old is None:
        old = all_log_probs(model, rows, temperature)
        old = old if every_answer else old.gather(1, chosen)[:, 0]
    some = torch.arange(0, n, max(1, n // sample), device=old.device)
    some_of = some_rows(rows, some)
    old_all = all_log_probs(model, some_of, temperature)                                # before the lesson
    clone_all = all_log_probs(clone, rows if kl_weight else some_of, temperature)       # the rope needs every row
    # float16 can't hold very small numbers. So the loss is made bigger for the way back, and the result smaller again.
    # If a number gets too big that way, the scaler leaves this step out and makes the loss less big from then on.
    short = getattr(model, "body_type", None) == torch.float16
    scaler = torch.amp.GradScaler(old.device.type, init_scale=4096, enabled=short)
    steps, grad, left_out = 0, 0.0, 0
    for epoch in range(1, epochs + 1):
        for pick in torch.randperm(n, device=old.device).split(minibatch):
            count = len(pick)
            if useful is not None:
                pick = pick[useful[pick]]
            log_probs = F.log_softmax(choice_scores(model, some_rows(rows, pick)) / temperature, dim=1)
            if every_answer:
                judged = advantage[pick] != 0                  # (0 for answers that are forbidden or too unlikely)
                gain = clipped_objective(log_probs[judged], old[pick][judged], advantage[pick][judged], clip)
            else:
                gain = clipped_objective(log_probs.gather(1, chosen[pick])[:, 0], old[pick], advantage[pick], clip)
            loss = -gain.sum() / count
            if kl_weight:
                loss = loss + kl_weight * (log_probs.exp() * (log_probs - clone_all[pick])).sum() / count
            if entropy_weight:
                loss = loss + entropy_weight * (log_probs.exp() * log_probs).sum() / count
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            size = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)             # size before clipping
            too_big = ~size.isfinite()
            grad, left_out = grad + size.masked_fill(too_big, 0), left_out + too_big.int()
            scaler.step(optimizer)
            scaler.update()
            steps += 1
        # How far has the lesson moved it? Too far = stop using this batch.
        now = all_log_probs(model, some_of, temperature)
        kl_old = (old_all.exp() * (old_all - now)).sum(1).mean().item()
        if kl_old > target_kl:
            break
    if kl_weight:
        clone_all = clone_all[some]
    played = old.gather(1, chosen)[:, 0] if every_answer else old
    ratio = (now.gather(1, chosen[some])[:, 0] - played[some]).exp()
    kl, unsure = (now.exp() * (now - clone_all)).sum(1), -(now.exp() * now).sum(1)
    changed = (now.argmax(1) != clone_all.argmax(1)).float()
    stats = {"epochs": epoch, "steps": steps, "left_out": int(left_out), "kl_old": kl_old, "grad": float(grad) / steps,
             "clipped": ((ratio - 1).abs() > clip).float().mean().item(),
             "kl": kl.mean().item(), "entropy": unsure.mean().item(), "changed": changed.mean().item()}
    def about(ask):
        """The same numbers for some of the questions only. "takes" = how often it doesn't pass."""
        favourite, rule = now[ask].argmax(1), some_of["rule"][ask]
        known = rule >= 0                                      # only some hands have the rule's answers (RULE_EVERY)
        return {"claims": ask.float().mean().item(), "claims_kl": kl[ask].mean().item(),
                "claims_entropy": unsure[ask].mean().item(), "claims_changed": changed[ask].mean().item(),
                "claims_moved": (old_all.exp() * (old_all - now)).sum(1)[ask].mean().item(),
                "takes": share(favourite != PASS_CHOICE), "rule_takes": share(rule[known] != PASS_CHOICE),
                "unlike_rule": share((favourite != rule)[known])}

    if "tile" in rows:
        chow = chow_questions(some_of)
        pong = claim_questions(some_of) & ~chow
        if pong.any():
            stats.update(about(pong))
        if chow.any():
            stats["chow"] = about(chow)
    return stats


def in_words(numbers):
    """The numbers of one round for the log."""
    first, lines = [], []
    if "steps" in numbers:                                     # the network has learned (not only the critic)
        first.append(f"steps {numbers['steps']:3d}  moved {numbers['kl_old']:.5f}  clipped {numbers['clipped']:.2%}  "
                     f"entropy {numbers['entropy']:.3f}  KL to clone {numbers['kl']:.4f}  "
                     f"favourite changed {numbers['changed']:.2%}")
    if "critic_explains" in numbers:
        first.append(f"critic explains {numbers['critic_explains']:.2%}")
    if "sees_danger" in numbers:
        first.append(f"sees danger {numbers['sees_danger']:.2%}")
    for kind, s in (("pong/kong", numbers), ("chow", numbers.get("chow", {}))):
        if "takes" in s:
            lines.append(f"           {kind} questions: {s['claims']:.1%} of the rows  "
                         f"takes {s['takes']:.1%} (the rule {s['rule_takes']:.1%})  "
                         f"unlike the rule {s['unlike_rule']:.1%}  KL to clone {s['claims_kl']:.4f}  "
                         f"entropy {s['claims_entropy']:.3f}")
    return "\n".join(["  ".join(first)] + lines)


def choose_seats(game_count, opponents, share, rng):
    """Which games get opponent bots, and where. In a share of the games the network keeps 2
    random seats and the other 2 go to random bots from `opponents`; the rest is plain self-play.
    Returns {game number: 4 seat names} for the games with bots."""
    seats = {}
    for number in range(game_count):
        if opponents and rng.random() < share:
            names = ["net", "net"] + [rng.choice(opponents) for _ in range(2)]
            rng.shuffle(names)
            seats[number] = tuple(names)
    return seats


def save_resume(path, state):
    """Write to a temporary file first, then swap it in: a power cut while writing can't
    leave a half-written resume file behind."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PPO self-play training (see the top of this file)")
    ap.add_argument("--init", default="bc_model.pt", help="network to start from; also the anchor of the KL rope")
    ap.add_argument("--critic", help="network whose frozen body + value head is the critic (default: --init). "
                    "Needed when --init has no value head, e.g. when carrying on from an earlier PPO bot")
    ap.add_argument("--critic-head", help="resume file of an earlier PPO run: start from the value head it trained (and from "
                    "the rest of its critic, if that was learning too)")
    ap.add_argument("--train-critic", type=float, default=0.0, metavar="SHARE",
                    help="the whole critic learns, from this share of every batch (0.25 = a random quarter of the rows). "
                    "Default 0: only its value head learns, from all rows. This and the next options are explained in ml/critic.py")
    ap.add_argument("--critic-lr", type=float, default=1e-4, help="learning rate of the critic")
    ap.add_argument("--critic-lambda", type=float, default=1.0, help="1 (default): the critic learns from the chips at the end. "
                    "Lower: more and more from its own guesses at the next questions. That is less noisy")
    ap.add_argument("--critic-results", action="store_true", help="the critic guesses how likely each result is, not only the average. "
                    "Needs --train-critic")
    ap.add_argument("--calm-critic", type=float, default=0.0, metavar="SHARE", help="a calm copy of the critic judges the answers. Every "
                    "round it keeps this share of its weights (0.9 = 90%%) and takes the rest from the critic that learns. Needs --train-critic")
    ap.add_argument("--critic-after", type=float, default=0.0, metavar="SHARE",
                    help="for this share of its rows the critic learns from the table right after the answer. Needs --train-critic")
    ap.add_argument("--luck", type=float, default=1.0, metavar="SHARE", help="how much of what happened after an answer counts for that "
                    "answer. Below 1 the critic needs --critic-after")
    ap.add_argument("--every-answer", action="store_true", help="the critic judges every answer that the network might give, not only the "
                    "one that was played. Needs --critic-after")
    ap.add_argument("--danger", action="store_true", help="the critic also learns how dangerous every tile is, and its guess takes the place "
                    "of the luck whether somebody wins on a thrown tile. Needs --train-critic and an equalviews critic")
    ap.add_argument("--only-critic", action="store_true",
                    help="the network plays, but only the critic learns: to get a new critic ready")
    ap.add_argument("--out", default="runs/ppo.pt")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--deals", type=int, default=256, help="different deals per iteration")
    ap.add_argument("--repeats", type=int, default=8, help="times each deal is played")
    ap.add_argument("--baseline", choices=["deal", "critic"], default="deal")
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--claim-lambda", type=float, help="a different lambda for the pong/kong questions (default: "
                    "the one tools/make_claim_clone.py saved in --init, otherwise --gae-lambda)")
    ap.add_argument("--chow-lambda", type=float, help="the same for the questions where a chow is possible (default: "
                    "the one tools/make_claim_clone.py --chow saved in --init, otherwise --claim-lambda)")
    ap.add_argument("--only-claims", action="store_true",
                    help="freeze everything except the claim head and chow head: the discards stay exactly as they are")
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--claim-lr", type=float, help="a different learning rate for the claim head and the chow head "
                    "(default: --lr). Only 1 row in 10 is a pong/kong question, so at the same rate they learn more "
                    "slowly than the rest")
    ap.add_argument("--epochs", type=int, default=3, help="passes over each batch")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--skip-sure", type=float, default=1.0,
                    help="don't learn from answers where the network was surer of its favourite than this. 0.99 = 99%%: that "
                    "leaves out more than half of all answers, and about 1%% of what there is to learn. Default 1: learn "
                    "from every answer. Only without a KL rope and entropy bonus, because those need all of them")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--entropy-weight", type=float, default=0.0)
    ap.add_argument("--normalize-advantage", action="store_true", help="scale every batch of advantages to spread 1")
    ap.add_argument("--advantage-cap", type=float, default=0.0,
                    help="limit advantages to this many standard deviations from the average (0 = no limit)")
    ap.add_argument("--kl-weight", type=float, default=0.02, help="safety rope to the clone")
    ap.add_argument("--opponents", default="", help="rule-based bots that also sit at the training "
                    "table, e.g. balanced,hightai,defensive (default: only self-play)")
    ap.add_argument("--opponent-share", type=float, default=0.5, help="share of games with opponent bots")
    ap.add_argument("--short-numbers", action="store_true",
                    help="the body of the network calculates with 16-bit numbers while it learns: faster on a graphics "
                    "card. The weights, the playing and the saved network keep the normal 32-bit numbers")
    ap.add_argument("--calm-network", type=float, default=0.0, metavar="SHARE",
                    help="save the average of the network over the rounds. In every round the average keeps at most this share: 0.97 = "
                    "about the last 33 rounds count (see the top of this file)")
    ap.add_argument("--calm-start", metavar="FILE", help="go on with the average of an earlier run (its NAME.pt). Then --init is the "
                    "NAME_last.pt of that run. Default: a new average starts")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-every", type=int, default=0,
                    help="every N iterations, save and play duplicate deals (0 = never)")
    ap.add_argument("--check-deals", type=int, default=2000)
    ap.add_argument("--check-vs", default="greedy", help="opponents in the checks, as in tools/evaluate.py --vs")
    ap.add_argument("--resume-every", type=int, default=10, help="save everything needed to resume every N iterations")
    ap.add_argument("--resume", action="store_true", help="carry on from runs/NAME_resume.pt if it exists")
    args = ap.parse_args(argv)
    if args.baseline == "deal" and args.repeats < 2:
        ap.error("--baseline deal needs --repeats of at least 2")
    if args.skip_sure < 1 and (args.kl_weight or args.entropy_weight):
        ap.error("--skip-sure needs --kl-weight 0 and --entropy-weight 0")
    if args.baseline == "deal" and (args.train_critic or args.only_critic):
        ap.error("--train-critic and --only-critic need --baseline critic")
    if (args.critic_results or args.calm_critic) and not args.train_critic:
        ap.error("--critic-results and --calm-critic need --train-critic")
    if args.critic_after and not args.train_critic:
        ap.error("--critic-after needs --train-critic: a frozen critic can't learn to read those tables")
    if (args.luck < 1 or args.every_answer) and not args.critic_after:
        ap.error("--luck and --every-answer need --critic-after")
    if args.every_answer and (args.normalize_advantage or args.advantage_cap):
        ap.error("--every-answer doesn't work with --normalize-advantage or --advantage-cap")
    if args.danger and not args.train_critic:
        ap.error("--danger needs --train-critic")
    if args.danger and (args.opponents or args.normalize_advantage or args.advantage_cap):
        ap.error("--danger doesn't work with --opponents (HighTaiBot doesn't always win when it may), --normalize-advantage or --advantage-cap")
    if args.calm_start and not args.calm_network:
        ap.error("--calm-start needs --calm-network")
    if args.baseline == "deal" and args.opponents:
        ap.error("--baseline deal compares plays of the same deal, which differ once bots sit in different seats")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # eval() mode also while learning: dropout off, so the network that is graded is
    # exactly the network that played.
    model = load_model(args.init, device)
    model.value_head = None                                    # the player is just the discard part
    claims = "network" if getattr(model, "claim_head", None) is not None else None    # who decides pongs and kongs?
    chows = "network" if getattr(model, "chow_head", None) is not None else None      # ... and chows?
    if args.only_claims:
        if claims is None:
            ap.error("--only-claims needs a network with a claim head (tools/make_claim_clone.py)")
        for name, weight in model.named_parameters():
            weight.requires_grad_(name.startswith(("claim_head.", "chow_head.")))
    # Two helpers. The anchor: the starting network, which the KL rope pulls towards. It never changes.
    # The critic: a network with a value head that keeps learning (ml/critic.py).
    clone = load_model(args.init, device)
    critic = load_model(args.critic or args.init, device, value_head="results" if args.critic_results else True)
    if args.danger:
        if not hasattr(critic, "add_danger_head"):
            ap.error("--danger only works with an equalviews critic")
        critic.add_danger_head()
    # A copy of the network plays the hands. It gets the new weights before every round. The copy always has the normal 32-bit
    # numbers: while playing, it only gets a few hundred questions at a time, and for so few the 16-bit numbers are slower.
    player = load_model(args.init, device)
    player.value_head = None
    if args.short_numbers:
        if not hasattr(model, "body_type"):
            ap.error("--short-numbers only works with a suitgrid network")
        for network in (model, clone, critic):
            network.body_type = SHORT_NUMBERS
            # Store all numbers of one tile next to each other. A graphics card likes that together with 16-bit numbers.
            network.to(memory_format=torch.channels_last)
    for weight in clone.parameters():
        weight.requires_grad_(False)
    critic = Critic(critic, args.train_critic, args.critic_lr, args.critic_lambda, args.critic_after, args.calm_critic)
    if args.critic_head:
        critic.go_on_from(torch.load(args.critic_head, map_location=device, weights_only=False))
    calm = copy.deepcopy(model).requires_grad_(False) if args.calm_network else None       # the bot that is saved
    if args.calm_start:
        calm.load_state_dict(torch.load(args.calm_start, map_location=device)["state_dict"])
    groups = [{"params": [w for name, w in model.named_parameters()
                          if w.requires_grad and name.startswith(("claim_head.", "chow_head.")) == is_claim_head],
               "lr": lr} for is_claim_head, lr in ((False, args.lr), (True, args.claim_lr or args.lr))]
    optimizer = torch.optim.Adam([group for group in groups if group["params"]])
    checkpoint = torch.load(args.init, map_location="cpu")
    if args.claim_lambda is None:
        args.claim_lambda = checkpoint.get("claim_lambda", args.gae_lambda)
    if args.chow_lambda is None:
        args.chow_lambda = checkpoint.get("chow_lambda", args.claim_lambda)
    history = args.out.replace(".pt", ".jsonl")

    def save(path, iteration, network=None):
        """The bot as it is now: the calm average if there is one, or the network that is given."""
        torch.save(dict(checkpoint, state_dict=(network or calm or model).state_dict(), value_head=False,
                        ppo={"iteration": iteration, **vars(args)}), path)

    def note(**record):
        with open(history, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def check(iteration):
        """Save the network, then play duplicate deals with it (against 3 GreedyBots by default)."""
        path = args.out.replace(".pt", f"_{iteration}.pt")
        save(path, iteration)
        result = evaluate("net", args.check_vs, args.check_deals, FIRST_CHECK_DEAL, args.workers, path)
        mean, low, high = result["chips"]
        note(iteration=iteration, chips=mean, low=low, high=high, win_rate=result["win_rate"],
             deal_in_rate=result["deal_in_rate"], agreement=result["agreement"][0])
        print(f"  check after {iteration} iterations: {mean:+.3f} chips per hand vs {args.check_vs} "
              f"(95% CI {low:+.3f} to {high:+.3f}), won {result['win_rate']:.1%}, "
              f"same discard as GreedyBot {result['agreement'][0]:.1%}", flush=True)

    print(f"PPO from {args.init} on {device}: {args.deals} deals x {args.repeats} plays per iteration, "
          f"baseline {args.baseline}, temperature {args.temperature}, lr {args.lr}, up to {args.epochs} "
          f"epochs, seed {args.seed}, pongs and kongs decided by "
          f"{f'the network (lambda {args.claim_lambda})' if claims else f'the fixed rule ({model.claim_rule})'}, "
          f"chows by {f'the network (lambda {args.chow_lambda})' if chows else f'the fixed rule ({model.chow_rule})'}",
          flush=True)
    resume_path = args.out.replace(".pt", "_resume.pt")
    first, next_deal = 1, FIRST_TRAIN_DEAL + args.seed * 10_000_000
    if args.resume and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        critic.go_on_from(state, same_run=True)
        if args.calm_network:
            calm.load_state_dict(state["calm"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        first, next_deal = state["iteration"] + 1, state["next_deal"]
        # Forget history lines written after that save: those iterations are played again.
        with open(history, encoding="utf-8") as f:
            kept = [line for line in f if json.loads(line)["iteration"] < first]
        with open(history, "w", encoding="utf-8") as f:
            f.writelines(kept)
        print(f"Resuming from {resume_path}: carrying on at iteration {first}", flush=True)
    else:
        open(history, "w").close()                             # start a fresh history file
    selfplay = SelfPlay(args.workers)

    def play(iteration):
        """The hands of this iteration, played by the network as it is now. Returns (rows, chips)."""
        nonlocal next_deal
        deals = range(next_deal, next_deal + args.deals)
        next_deal += args.deals
        # The same seats for the same iteration after a resume: the choice only depends on seed + iteration.
        seats = choose_seats(args.deals * args.repeats, [o for o in args.opponents.split(",") if o],
                             args.opponent_share, random.Random(args.seed * 1_000_003 + iteration))
        player.load_state_dict(model.state_dict())
        return selfplay.play(player, deals, args.repeats, args.temperature, device, seats, claims, model.claim_rule,
                             chows=chows, chow_rule=model.chow_rule, rule_every=RULE_EVERY,
                             every_log_prob=args.every_answer or args.danger, dangers=args.danger)

    def lesson(rows, chips):
        """Everything after the playing: score the answers and learn from them. Returns the numbers for the log."""
        played, sure = rows.pop("log_prob"), rows.pop("sure")
        useful = sure <= args.skip_sure if args.skip_sure < 1 else None
        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        if args.baseline == "deal":
            advantage = returns - same_deal_baseline(chips, args.repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
            numbers = {"advantage_spread": advantage.std().item()}
        else:
            view = critic.look(rows)
            advantage, numbers = critic.score(rows, view, returns, (args.gae_lambda, args.claim_lambda, args.chow_lambda),
                                              args.luck, args.every_answer, useful)
            played = rows.pop("log_probs", played)             # if the advantages are a table: how likely was every answer?
            critic.learn(rows, view, returns)
        if advantage.dim() == 1:
            advantage = scale_advantage(advantage, args.normalize_advantage, args.advantage_cap)
        if not args.only_critic:
            numbers.update(ppo_update(model, clone, optimizer, rows, advantage, args.temperature, args.epochs, args.minibatch, args.clip,
                                      args.target_kl, args.kl_weight, args.entropy_weight, old=played, useful=useful))
        return numbers

    for iteration in range(first, args.iterations + 1):
        start = time.time()
        rows, chips = play(iteration)
        play_time = time.time() - start
        numbers = lesson(rows, chips)
        if args.calm_network:                                  # a new average starts as the plain average of all rounds so far
            move_towards(calm, model, args.calm_network if args.calm_start else min(args.calm_network, (iteration - 1) / iteration))
        note(iteration=iteration, seconds=time.time() - start, **numbers)
        if iteration % 10 == 0 or iteration <= 3:
            print(f"iter {iteration:4d}  play {play_time:4.1f}s  all {time.time() - start:4.1f}s  {in_words(numbers)}", flush=True)
        if args.check_every and iteration % args.check_every == 0:
            check(iteration)
        if args.resume_every and (iteration % args.resume_every == 0 or iteration == args.iterations):
            save_resume(resume_path, {
                "iteration": iteration, "next_deal": next_deal, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "calm": calm.state_dict() if args.calm_network else None,
                **critic.state(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None})
    if args.calm_network:
        save(args.out.replace(".pt", "_last.pt"), args.iterations, model)
    save(args.out, args.iterations)
    selfplay.close()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
