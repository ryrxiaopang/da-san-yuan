"""
Is the clone's score real? Checks that the held-out agreement is not luck or a leak.

1. Leak check: no test hand is in the training files (different hand numbers,
   hence different shuffled walls), and how many test positions also appear,
   exactly, somewhere in training.
2. Baselines: what you'd score with no learning at all
     - random legal discard (expected score, worked out exactly)
     - an untrained network (random weights, same architecture)
3. Margin of error: a 95% confidence interval for each model's agreement,
   by "bootstrap over hands": re-draw the 5,000 test hands with replacement
   1,000 times and see how much the score moves. Rows from the same hand are
   kept together, because they are not independent.

Run:
  python tools/verify_bc.py --train datasets/greedy_20k.pt datasets/greedy_20k_part*.pt \
      --test datasets/greedy_test5k.pt --models runs/data100k_drop10.pt
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.model import build_model, load_model   # noqa: E402
from ml.packed import load_packed, unpack_states  # noqa: E402


def row_hashes(packed):
    """One 64-bit fingerprint per row, so rows can be compared quickly."""
    weights = torch.randint(-2**62, 2**62, (packed.shape[1],),
                            generator=torch.Generator().manual_seed(123))
    return (packed.long() * weights).sum(dim=1)


def predictions(model, states, masks, device):
    out = []
    with torch.no_grad():
        for i in range(0, len(masks), 8192):
            s = unpack_states(states[i:i + 8192].to(device))
            out.append(model(s, masks[i:i + 8192].to(device)).argmax(dim=1).cpu())
    return torch.cat(out)


def bootstrap_interval(correct, game_id, draws=1000):
    """95% interval for the agreement, resampling whole hands."""
    games, inverse = torch.unique(game_id, return_inverse=True)
    right = torch.zeros(len(games)).index_add_(0, inverse, correct.float())
    total = torch.zeros(len(games)).index_add_(0, inverse, torch.ones(len(correct)))
    gen = torch.Generator().manual_seed(0)
    scores = []
    for _ in range(draws):
        pick = torch.randint(0, len(games), (len(games),), generator=gen)
        scores.append((right[pick].sum() / total[pick].sum()).item())
    scores = torch.tensor(scores)
    return scores.quantile(0.025).item(), scores.quantile(0.975).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--models", nargs="*", default=[])
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_states, test_masks, test_labels, test_games = load_packed(args.test)
    test_hash = row_hashes(test_states)

    # ---- 1. leak check
    print("1. Leak check")
    train_games, seen_in_train = [], torch.zeros(len(test_labels), dtype=torch.bool)
    for path in args.train:
        states, _, _, games = load_packed(path)
        train_games.append(games.unique())
        seen_in_train |= torch.isin(test_hash, row_hashes(states))
        del states
    train_games = torch.cat(train_games)
    shared = torch.isin(test_games.unique(), train_games).sum().item()
    print(f"   training hands {train_games.numel():,} (numbers {train_games.min():,}-{train_games.max():,}), "
          f"test hands {test_games.unique().numel():,} "
          f"(numbers {test_games.min():,}-{test_games.max():,})")
    print(f"   test hands that are also training hands: {shared}")
    print(f"   test positions that also appear exactly in training: "
          f"{seen_in_train.sum().item():,} of {len(test_labels):,} ({seen_in_train.float().mean():.2%})")

    # ---- 2. baselines
    print("\n2. Baselines (no learning)")
    legal = test_masks.sum(dim=1).float()
    print(f"   random legal discard:   {(1 / legal).mean():.2%} (expected)")
    torch.manual_seed(0)
    untrained = build_model("suitgrid", 49).to(device).eval()
    correct = predictions(untrained, test_states, test_masks, device) == test_labels
    print(f"   untrained network:      {correct.float().mean():.2%}")

    # ---- 3. trained models with a margin of error
    print("\n3. Trained models, 95% confidence interval (bootstrap over test hands)")
    for path in args.models:
        model = load_model(path, device)
        correct = predictions(model, test_states, test_masks, device) == test_labels
        low, high = bootstrap_interval(correct, test_games)
        seen = correct[seen_in_train].float().mean().item() if seen_in_train.any() else float("nan")
        unseen = correct[~seen_in_train].float().mean().item()
        print(f"   {path}: {correct.float().mean():.2%}  (95% CI {low:.2%} - {high:.2%})  "
              f"on positions never seen in training: {unseen:.2%}")


if __name__ == "__main__":
    main()
