"""
Which way of scoring discards (baseline) gives RL the clearest learning direction?

    python tools/compare_baselines.py --model bc_model.pt --workers 14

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
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import VALUE_SCALE, load_model                                    # noqa: E402
from ml.packed import unpack_states                                             # noqa: E402
from ml.train_ppo import gae                                                    # noqa: E402
from ml.train_reinforce import SelfPlay, critic_values, same_deal_baseline      # noqa: E402

FIRST_DEAL = 900_000_000      # walls used by nothing else


def direction(model, rows, advantages, temperature, chunk=8192):
    """One gradient (as a single long row of numbers) per way of scoring."""
    totals = [0.0] * len(advantages)
    for start in range(0, len(rows["actions"]), chunk):
        part = slice(start, start + chunk)
        log_probs = F.log_softmax(model(unpack_states(rows["states"][part]), rows["masks"][part]) / temperature, dim=1)
        chosen = log_probs.gather(1, rows["actions"][part][:, None])[:, 0]
        for i, advantage in enumerate(advantages):
            grads = torch.autograd.grad((chosen * advantage[part]).sum(), list(model.parameters()),
                                        retain_graph=i + 1 < len(advantages))
            totals[i] = totals[i] + torch.cat([g.flatten() for g in grads])
    return totals


def surer_direction(model, rows, temperature, chunk=8192):
    """The gradient that makes the network more sure of itself everywhere (lower entropy)."""
    total = 0.0
    for states, masks in zip(rows["states"].split(chunk), rows["masks"].split(chunk)):
        log_probs = F.log_softmax(model(unpack_states(states), masks) / temperature, dim=1)
        grads = torch.autograd.grad((log_probs.exp() * log_probs).sum(), list(model.parameters()))
        total = total + torch.cat([g.flatten() for g in grads])
    return total


def leave_out(direction, unwanted):
    """What is left of a direction after removing its part along `unwanted`."""
    return direction - (direction @ unwanted) / (unwanted @ unwanted) * unwanted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bc_model.pt")
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--reference-batches", type=int, default=100)
    ap.add_argument("--test-batches", type=int, default=20)
    ap.add_argument("--deals", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.model, device)
    model.value_head = None
    critic = load_model(args.model, device, value_head=True)
    selfplay = SelfPlay(args.workers)

    def batch(number):
        first = FIRST_DEAL + number * args.deals
        rows, chips = selfplay.play(model, range(first, first + args.deals), args.repeats, args.temperature, device)
        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        same_deal = same_deal_baseline(chips, args.repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
        return rows, returns, returns - same_deal

    reference, surer = 0.0, 0.0
    for number in range(args.reference_batches):
        rows, _, deal_advantage = batch(number)
        reference = reference + direction(model, rows, [deal_advantage], args.temperature)[0]
        if number < 20:
            surer = surer + surer_direction(model, rows, args.temperature)
    rest = leave_out(reference, surer)

    match = {}
    for number in range(args.reference_batches, args.reference_batches + args.test_batches):
        rows, returns, deal_advantage = batch(number)
        values = critic_values(critic, rows)
        ways = {"raw chips": returns, "same deal": deal_advantage}
        for lam in (1.0, 0.95, 0.8, 0.5, 0.0):
            ways[f"critic, GAE lambda {lam}"] = gae(rows, values, returns, lam)
        for name, grad in zip(ways, direction(model, rows, list(ways.values()), args.temperature)):
            match.setdefault(name, []).append(
                [F.cosine_similarity(grad, reference, dim=0).item(),
                 F.cosine_similarity(leave_out(grad, surer), rest, dim=0).item()])
    selfplay.close()

    hands = args.deals * args.repeats
    print(f"{args.model}, temperature {args.temperature}: reference from {args.reference_batches * hands:,} hands, "
          f"{args.test_batches} test batches of {hands:,} hands")
    print(f"  the reference itself matches 'be more sure' {F.cosine_similarity(reference, surer, dim=0).item():+.3f}")
    print(f"  {'':<24} {'match':>16}   {'without be-more-sure':>20}")
    for name, values in match.items():
        values = torch.tensor(values)
        mean, margin = values.mean(0), 1.96 * values.std(0) / len(values) ** 0.5
        print(f"  {name:<24} {mean[0]:+.3f} +/- {margin[0]:.3f}   {mean[1]:+.3f} +/- {margin[1]:.3f}")


if __name__ == "__main__":
    main()
