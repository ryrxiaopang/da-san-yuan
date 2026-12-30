"""
Which way of scoring discards (baseline) gives RL the clearest learning direction?

    python tools/compare_baselines.py --model bc_model.pt --workers 14
    python tools/compare_baselines.py --model runs/claims/clone.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/claims/critic_head.pt --claims --workers 14
                                                 (the same question for pongs and kongs)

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
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import VALUE_SCALE, load_model                                    # noqa: E402
from ml.train_ppo import chow_questions, gae, some_rows                         # noqa: E402
from ml.train_reinforce import SelfPlay, choice_scores, critic_values, same_deal_baseline  # noqa: E402

FIRST_DEAL = 900_000_000      # walls used by nothing else
LAMBDAS = (1.0, 0.95, 0.8, 0.5, 0.0)


def learning_weights(model):
    return [w for w in model.parameters() if w.requires_grad]


def direction(model, rows, advantages, temperature, chunk=8192):
    """One gradient (as a single long row of numbers) per way of scoring."""
    totals = [0.0] * len(advantages)
    for start in range(0, len(rows["actions"]), chunk):
        part = slice(start, start + chunk)
        log_probs = F.log_softmax(choice_scores(model, some_rows(rows, part)) / temperature, dim=1)
        chosen = log_probs.gather(1, rows["actions"][part][:, None])[:, 0]
        for i, advantage in enumerate(advantages):
            grads = torch.autograd.grad((chosen * advantage[part]).sum(), learning_weights(model),
                                        retain_graph=i + 1 < len(advantages))
            totals[i] = totals[i] + torch.cat([g.flatten() for g in grads])
    return totals


def surer_direction(model, rows, temperature, chunk=8192):
    """The gradient that makes the network more sure of itself everywhere (lower entropy)."""
    total = 0.0
    for start in range(0, len(rows["actions"]), chunk):
        log_probs = F.log_softmax(choice_scores(model, some_rows(rows, slice(start, start + chunk))) / temperature, dim=1)
        grads = torch.autograd.grad((log_probs.exp() * log_probs).sum(), learning_weights(model))
        total = total + torch.cat([g.flatten() for g in grads])
    return total


def leave_out(direction, unwanted):
    """What is left of a direction after removing its part along `unwanted`."""
    return direction - (direction @ unwanted) / (unwanted @ unwanted) * unwanted


def compare(model, critic, head, workers, device, temperature=5.0, reference_batches=100, test_batches=20,
            deals=256, repeats=8):
    """head: None = the discards (and the whole network). "claim_head" or "chow_head" = that head and its questions.
    Returns {way of scoring: tensor [test batches, 2]} with the two matches explained at the top of the
    file, and the match of the reference itself with "be more sure"."""
    for name, weight in model.named_parameters():
        weight.requires_grad_(head is None or name.startswith(head + "."))
    chows = "network" if head and getattr(model, "chow_head", None) is not None else None
    selfplay = SelfPlay(workers)

    def batch(number, ways_of_scoring):
        """Play one batch. Returns its rows and one advantage per row and way of scoring."""
        first = FIRST_DEAL + number * deals
        rows, chips = selfplay.play(model, range(first, first + deals), repeats, temperature, device,
                                    claims="network" if head else None, claim_rule=model.claim_rule,
                                    chows=chows, chow_rule=model.chow_rule)
        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        same_deal = same_deal_baseline(chips, repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
        ways = ways_of_scoring(rows, returns, returns - same_deal)
        if head:                                      # only now: a critic's score also needs the discards in between
            chow = chow_questions(rows)
            ask = chow if head == "chow_head" else (rows["rule"] >= 0) & ~chow
            rows, ways = some_rows(rows, ask), {name: way[ask] for name, way in ways.items()}
        return rows, ways

    reference, surer = 0.0, 0.0
    for number in range(reference_batches):
        rows, ways = batch(number, lambda rows, returns, same_deal: {"same deal": same_deal})
        reference = reference + direction(model, rows, [ways["same deal"]], temperature)[0]
        if number < 20:
            surer = surer + surer_direction(model, rows, temperature)
    rest = leave_out(reference, surer)

    def every_way(rows, returns, same_deal):
        values = critic_values(critic, rows)
        return {"raw chips": returns, "same deal": same_deal,
                **{f"critic, GAE lambda {lam}": gae(rows, values, returns, lam) for lam in LAMBDAS}}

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
    ap.add_argument("--critic", help="network whose body + value head is the critic (default: --model)")
    ap.add_argument("--critic-head", help="file with a further trained value head, as in ml/train_ppo.py")
    ap.add_argument("--claims", action="store_const", const="claim_head", dest="head",
                    help="score the pong/kong answers instead of the discards")
    ap.add_argument("--chows", action="store_const", const="chow_head", dest="head", help="the same for the chow answers")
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
    if args.head and getattr(model, args.head, None) is None:
        ap.error(f"this network has no {args.head} (tools/make_claim_clone.py makes one)")
    critic = load_model(args.critic or args.model, device, value_head=True)
    if args.critic_head:
        critic.value_head.load_state_dict(torch.load(args.critic_head, map_location=device,
                                                     weights_only=False)["value_head"])
    match, sure = compare(model, critic, args.head, args.workers, device, args.temperature,
                          args.reference_batches, args.test_batches, args.deals, args.repeats)

    hands = args.deals * args.repeats
    about = {None: "discards", "claim_head": "pongs and kongs", "chow_head": "chows"}[args.head]
    print(f"{args.model}, {about}, temperature {args.temperature}: "
          f"reference from {args.reference_batches * hands:,} hands, "
          f"{args.test_batches} test batches of {hands:,} hands")
    print(f"  the reference itself matches 'be more sure' {sure:+.3f}")
    print(f"  {'':<24} {'match':>16}   {'without be-more-sure':>20}")
    for name, values in match.items():
        mean, margin = values.mean(0), 1.96 * values.std(0) / len(values) ** 0.5
        print(f"  {name:<24} {mean[0]:+.3f} +/- {margin[0]:.3f}   {mean[1]:+.3f} +/- {margin[1]:.3f}")


if __name__ == "__main__":
    main()
