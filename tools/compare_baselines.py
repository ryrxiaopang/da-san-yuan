"""
Which way of scoring discards (baseline) gives RL the clearest learning direction?

    python tools/compare_baselines.py --model bc_model.pt --workers 14
    python tools/compare_baselines.py --model runs/claims/clone.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/claims/critic_head.pt --claims --workers 14
                                                 (the same question for pongs and kongs)
    python tools/compare_baselines.py --model runs/bot.pt --critic old.pt new.pt --critic-head old_resume.pt new_resume.pt --everything --short-numbers --skip-sure 0.99 --workers 14
                                                 (which of two critics is the better judge? If one of them was trained with --danger, its danger lessons are
                                                 compared too. All of that is explained in ml/critic.py)

The learning direction (the gradient) from one batch of hands is mostly noise. So:
    1. Play a LOT of hands and average their directions, using the same-deal baseline, which is
       right on average. This is the reference: close to the true direction.
    2. Play some normal-sized batches of other hands. Score each batch in every way, and measure how
       well its direction matches the reference (cosine: 1 = same direction, 0 = unrelated).
The highest average match wins. Nothing is trained and nothing is saved.

A second column leaves out the "be more sure of yourself" direction. While training, the network
throws odd tiles on purpose (temperature), and those are usually bad, so every way of scoring says
"stick to your favourite more". True, but useless: in a real game the bot always throws its
favourite anyway. What can improve its play is the rest of the direction.

--claims looks at the pong/kong questions only (ml/decisions.py), and only at the direction for the claim head.
--chows does the same for the questions where a chow is possible, and the chow head.
--everything looks at all questions together and at the whole network, as ml/train_ppo.py does when it trains a network with
a claim head.
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.critic import Critic, chow_questions, critic_like, gae, some_rows        # noqa: E402
from ml.model import VALUE_SCALE, load_model                                    # noqa: E402
from ml.train_ppo import RULE_EVERY, SHORT_NUMBERS                              # noqa: E402
from ml.train_reinforce import SelfPlay, choice_scores, same_deal_baseline       # noqa: E402

FIRST_DEAL = 900_000_000      # walls used by nothing else
LAMBDAS = (1.0, 0.95, 0.8, 0.5, 0.0)


def learning_weights(model):
    return [w for w in model.parameters() if w.requires_grad]


def direction(model, rows, advantages, temperature, chunk=8192, scale=0.2):
    """One gradient (as a single long row of numbers) per way of scoring: one advantage per row, or a table with one for every
    answer (Critic.score). scale makes them all shorter: only the direction counts here, and 16-bit numbers (--short-numbers)
    can't hold numbers above 65,504."""
    totals = [0.0] * len(advantages)
    for start in range(0, len(rows["actions"]), chunk):
        part = slice(start, start + chunk)
        log_probs = F.log_softmax(choice_scores(model, some_rows(rows, part)) / temperature, dim=1)
        chosen = log_probs.gather(1, rows["actions"][part][:, None])[:, 0]
        for i, advantage in enumerate(advantages):
            lesson = chosen * advantage[part] if advantage.dim() == 1 else log_probs * advantage[part]
            grads = torch.autograd.grad(scale * lesson.sum(), learning_weights(model),
                                        retain_graph=i + 1 < len(advantages))
            totals[i] = totals[i] + torch.cat([g.flatten() for g in grads])
    return totals


def surer_direction(model, rows, temperature, chunk=8192, scale=0.2):
    """The gradient that makes the network more sure of itself everywhere (lower entropy)."""
    total = 0.0
    for start in range(0, len(rows["actions"]), chunk):
        log_probs = F.log_softmax(choice_scores(model, some_rows(rows, slice(start, start + chunk))) / temperature, dim=1)
        grads = torch.autograd.grad(scale * (log_probs.exp() * log_probs).sum(), learning_weights(model))
        total = total + torch.cat([g.flatten() for g in grads])
    return total


def leave_out(direction, unwanted):
    """What is left of a direction after removing its part along `unwanted`."""
    return direction - (direction @ unwanted) / (unwanted @ unwanted) * unwanted


def compare(model, critic, head, workers, device, temperature=5.0, reference_batches=100, test_batches=20,
            deals=256, repeats=8, lambdas=LAMBDAS, skip_sure=1.0, player=None):
    """critic: a network with a value head, or several of them: {name: network}.
    head: None = the discards (and the whole network). "claim_head" or "chow_head" = that head and its questions.
        "everything" = all questions and the whole network, for a network with a claim head.
    skip_sure: leave out the answers where the network was surer than this, as ml/train_ppo.py does.
    player: a copy of the network that plays the hands (default: the network itself).
    Returns {way of scoring: tensor [test batches, 2]} with the two matches explained at the top of the
    file, and the match of the reference itself with "be more sure"."""
    critics = {name: Critic(network, train=1) for name, network in (critic if isinstance(critic, dict) else {"critic": critic}).items()}
    danger = any(getattr(critic.network, "danger_head", None) is not None for critic in critics.values())
    for name, weight in model.named_parameters():
        weight.requires_grad_(head in (None, "everything") or name.startswith(head + "."))
    chows = "network" if head and getattr(model, "chow_head", None) is not None else None
    selfplay = SelfPlay(workers)

    def batch(number, ways_of_scoring):
        """Play one batch. Returns its rows and one advantage per row and way of scoring."""
        first = FIRST_DEAL + number * deals
        rows, chips = selfplay.play(player or model, range(first, first + deals), repeats, temperature, device,
                                    claims="network" if head else None, claim_rule=model.claim_rule,
                                    chows=chows, chow_rule=model.chow_rule,
                                    rule_every=RULE_EVERY if head == "everything" else 1,
                                    every_log_prob=danger, dangers=danger)
        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        same_deal = same_deal_baseline(chips, repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
        ways = ways_of_scoring(rows, returns, returns - same_deal)
        # Only now choose the rows: a critic's score also needs the ones in between.
        ask = rows["sure"] <= skip_sure
        if head in ("claim_head", "chow_head"):
            chow = chow_questions(rows)
            ask &= chow if head == "chow_head" else (rows["rule"] >= 0) & ~chow
        return some_rows(rows, ask), {name: way[ask] for name, way in ways.items()}

    reference, surer = 0.0, 0.0
    for number in range(reference_batches):
        rows, ways = batch(number, lambda rows, returns, same_deal: {"same deal": same_deal})
        reference = reference + direction(model, rows, [ways["same deal"]], temperature)[0]
        if number < 20:
            surer = surer + surer_direction(model, rows, temperature)
    rest = leave_out(reference, surer)

    def every_way(rows, returns, same_deal):
        ways = {"raw chips": returns, "same deal": same_deal}
        for name, critic in critics.items():
            view = critic.look(rows)
            for lam in lambdas:
                ways[f"{name}, GAE lambda {lam}"] = gae(rows, view["values"], returns, lam)
                if "dangers" in view:
                    ways[f"{name}, {lam}, danger"] = critic.score(rows, view, returns, 3 * [lam])[0]
                    ways[f"{name}, {lam}, danger, luck x 0.25, every answer"] = critic.score(rows, view, returns, 3 * [lam], 0.25, True)[0]
        return ways

    match = {}
    for number in range(reference_batches, reference_batches + test_batches):
        rows, ways = batch(number, every_way)
        for name, grad in zip(ways, direction(model, rows, list(ways.values()), temperature)):
            match.setdefault(name, []).append(
                [F.cosine_similarity(grad, reference, dim=0).item(),
                 F.cosine_similarity(leave_out(grad, surer), rest, dim=0).item()])
    selfplay.close()
    return ({name: torch.tensor(values) for name, values in match.items()},
            F.cosine_similarity(reference, surer, dim=0).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bc_model.pt")
    ap.add_argument("--critic", nargs="+", help="network whose body + value head is the critic (default: --model). With several "
                    "networks they are compared with each other")
    ap.add_argument("--critic-head", nargs="+", help="file with a further trained value head, as in ml/train_ppo.py. With several "
                    "critics: one file for each, in the same order")
    ap.add_argument("--claims", action="store_const", const="claim_head", dest="head",
                    help="score the pong/kong answers instead of the discards")
    ap.add_argument("--chows", action="store_const", const="chow_head", dest="head", help="the same for the chow answers")
    ap.add_argument("--everything", action="store_const", const="everything", dest="head",
                    help="all questions and the whole network (which needs a claim head)")
    ap.add_argument("--lambdas", type=float, nargs="+", default=LAMBDAS)
    ap.add_argument("--skip-sure", type=float, default=1.0, help="leave out answers where the network was surer than this")
    ap.add_argument("--short-numbers", action="store_true", help="16-bit numbers, as in ml/train_ppo.py: faster on a graphics card")
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--reference-batches", type=int, default=100)
    ap.add_argument("--test-batches", type=int, default=20)
    ap.add_argument("--deals", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, device, value_head=False, claim_head=None if args.head else False,
                       chow_head=None if args.head else False)
    needed = "claim_head" if args.head == "everything" else args.head
    if needed and getattr(model, needed, None) is None:
        ap.error(f"this network has no {needed} (tools/make_claim_clone.py makes one)")
    files = args.critic or [args.model]
    heads = args.critic_head or [None] * len(files)
    if len(heads) != len(files):
        ap.error("--critic-head needs one file for each --critic")
    critics = {}
    for file, head_file in zip(files, heads):
        critic = (critic_like(file, torch.load(head_file, map_location=device, weights_only=False), device) if head_file
                  else load_model(file, device, value_head=True))
        name = "critic" if len(files) == 1 else os.path.basename(head_file or file).replace("_resume.pt", "").replace(".pt", "")
        critics[name] = critic
    player = None
    if args.short_numbers:                                     # as in ml/train_ppo.py: only a copy plays with 32-bit numbers
        player = load_model(args.model, device, value_head=False, claim_head=None if args.head else False,
                            chow_head=None if args.head else False)
        for network in (model, *critics.values()):
            network.body_type = SHORT_NUMBERS
            network.to(memory_format=torch.channels_last)
    match, sure = compare(model, critics, args.head, args.workers, device, args.temperature, args.reference_batches,
                          args.test_batches, args.deals, args.repeats, args.lambdas, args.skip_sure, player)

    hands = args.deals * args.repeats
    about = {None: "discards", "claim_head": "pongs and kongs", "chow_head": "chows", "everything": "all questions"}[args.head]
    print(f"{args.model}, {about}, temperature {args.temperature}: "
          f"reference from {args.reference_batches * hands:,} hands, "
          f"{args.test_batches} test batches of {hands:,} hands")
    print(f"  the reference itself matches 'be more sure' {sure:+.3f}")
    width = max(len(name) for name in match)
    print(f"  {'':<{width}} {'match':>16}   {'without be-more-sure':>20}")
    for name, values in match.items():
        mean, margin = values.mean(0), 1.96 * values.std(0) / len(values) ** 0.5
        print(f"  {name:<{width}} {mean[0]:+.3f} +/- {margin[0]:.3f}   {mean[1]:+.3f} +/- {margin[1]:.3f}")


if __name__ == "__main__":
    main()
