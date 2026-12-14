"""
Where does the cloned network disagree with GreedyBot, and how bad is it?

For a sample of held-out discards (same test split as ml/train_bc.py), compare
the network's tile with GreedyBot's tile using GreedyBot's own yardsticks:
  shanten after the discard (lower = closer to ready), then useful tiles
  (more = more ways to improve).

Each disagreement falls in one bucket:
  same quality  - same shanten and same useful tiles: only the tie-break
                  (lowest tile number) differs. Harmless in play.
  fewer useful  - same shanten, but fewer tiles that would help next draw.
  worse shanten - the hand moves further from ready. A real mistake.

Run:  python tools/analyze_bc.py datasets/greedy_20k.pt runs/resnet_drop30.pt --test-fraction 0.25
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.shanten import shanten, useful_tiles   # noqa: E402
from ml.model import load_model                    # noqa: E402
from ml.train_bc import load_data, split_by_game   # noqa: E402


def quality(hand, my_meld_counts, n_melds, tile):
    """GreedyBot's score for throwing `tile`: (shanten after, -useful tiles)."""
    counts = list(hand)
    counts[tile] -= 1
    available = [4 - counts[t] - my_meld_counts[t] for t in range(34)]
    useful, _ = useful_tiles(counts, n_melds, available)
    return shanten(counts, n_melds), -useful


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("model")
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--sample", type=int, default=20000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    states, masks, labels, game_id = load_data(args.data)
    _, (states, masks, labels) = split_by_game(states, masks, labels, game_id, args.test_fraction)
    rows = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0))[:args.sample]
    states, masks, labels = states[rows], masks[rows], labels[rows]

    model = load_model(args.model, device)
    with torch.no_grad():
        picks = torch.cat([model(states[i:i + 4096].to(device).float(), masks[i:i + 4096].to(device)).argmax(1).cpu()
                           for i in range(0, len(labels), 4096)])

    buckets = {"match": 0, "same quality": 0, "fewer useful": 0, "worse shanten": 0}
    for state, label, pick in zip(states, labels.tolist(), picks.tolist()):
        if pick == label:
            buckets["match"] += 1
            continue
        hand = state[0:4].float().sum(0).long().tolist()            # lines 0-3 -> copies held
        my_meld_counts = state[20:24].float().sum(0).long().tolist()  # my exposed melds
        n_melds = (14 - sum(hand)) // 3                              # each meld takes 3 from the hand
        greedy_q = quality(hand, my_meld_counts, n_melds, label)
        net_q = quality(hand, my_meld_counts, n_melds, pick)
        if net_q == greedy_q:
            buckets["same quality"] += 1
        elif net_q[0] == greedy_q[0]:
            buckets["fewer useful"] += 1
        else:
            buckets["worse shanten"] += 1

    n = len(labels)
    print(f"\n{n:,} held-out discards checked")
    for name, count in buckets.items():
        print(f"  {name:14s} {count:7,}  {count / n:6.2%}")
    print(f"  as good as greedy (match + same quality): "
          f"{(buckets['match'] + buckets['same quality']) / n:.2%}")


if __name__ == "__main__":
    main()
