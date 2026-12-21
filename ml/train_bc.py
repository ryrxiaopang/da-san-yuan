"""
Behavioral cloning for Singapore mahjong discards, trained on games recorded
from your 4 greedy bots.

Run it with:   python ml/train_bc.py greedy_games.pt
Options:       python ml/train_bc.py greedy_games.pt --epochs 20 --test-fraction 0.1
Best so far:   python ml/train_bc.py datasets/greedy_20k.pt --model suitgrid --dropout 0.1 --test-fraction 0.25
Several files: python ml/train_bc.py datasets/a.pt datasets/b.pt --test-data datasets/test.pt
               (every hand in the training files is used for training, and the
               separate --test-data file is used only for testing)
Needs:         pip install torch   (a CUDA build of torch to train on the GPU)

The networks themselves live in ml/model.py ("mlp" = DiscardNet, "resnet" =
DiscardResNet, "suitgrid" = SuitGridResNet). --dropout, --channels, --blocks and
--no-table-summary only apply to "suitgrid".

Value head (critic), for RL: with --value-weight 0.5 the network also learns to
guess the chips this seat will win or lose in the hand (the "points" column),
from the same position. The two losses are added: discard loss + 0.5 x value
loss. The value loss is the mean squared error (MSE: the average of
(guess - real)^2). It is reported as "explained variance": 0% = no better than
always guessing the average, 100% = perfect. Most of a hand's result is luck
that can't be seen yet, so expect a low number early in the hand.
    python ml/train_bc.py datasets/greedy_20k.pt --model suitgrid --dropout 0.1 \
        --test-fraction 0.25 --value-weight 0.5 --out bc_model_ac.pt

Value head on its own (what worked best, Winter Week 2): training both heads
together from scratch made the critic memorise the 15,000 training hands and
cost the discard head some accuracy. Instead, take a finished clone, freeze it,
and train only a new value head on much more data:
    python ml/train_bc.py datasets/greedy_20k_part1.pt datasets/greedy_20k_part2.pt \
        --test-data datasets/greedy_test5k.pt --init bc_model.pt --value-only \
        --epochs 4 --out bc_model_ac.pt
The discard head is then exactly the clone's (same choices, same accuracy).

Dropout: while training, each feature is set to 0 with probability --dropout, so
the network can't lean on any single one and has to learn patterns that also
hold on hands it has never seen. It switches itself off when testing or playing.

---------------------------------------------------------------------------
EXPECTED DATA FILE (what your collection script should save with torch.save)
---------------------------------------------------------------------------
A dict with four entries, one row per discard made by any of the 4 bots:

    "states"   shape (N, P, 34)  the input grid for that decision, from the
                                 discarding bot's own point of view.
                                 P = number of feature lines (e.g. 48).
                                 Lines 0-3 must be the hand (have >=1..>=4);
                                 the rest can be anything, in a fixed order.
                                 Saving as torch.float16 halves the file size.
    "masks"    shape (N, 34)     True/1 where that tile was legal to discard
    "labels"   shape (N,)        the tile the bot actually discarded, 0..33
    "game_id"  shape (N,)        which game the row came from (0, 1, 2, ...)

Tile numbering: 0-8 = 1m..9m, 9-17 = 1p..9p, 18-26 = 1s..9s,
                27-33 = E, S, W, N, Red, Green, White.
---------------------------------------------------------------------------
"""

import argparse
import os
import random
import sys
import time

import torch
import torch.nn as nn

# Let this script find ml/model.py when run as "python ml/train_bc.py".
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import MODELS, VALUE_SCALE, build_model, load_model  # noqa: E402
from ml.packed import load_packed, load_points, unpack_states  # noqa: E402

NUM_TILE_TYPES = 34
TILE_NAMES = (
    [f"{n}m" for n in range(1, 10)]
    + [f"{n}p" for n in range(1, 10)]
    + [f"{n}s" for n in range(1, 10)]
    + ["E", "S", "W", "N", "Rd", "Gr", "Wh"]
)


# ---------------------------------------------------------------------------
# Step 1: load the recorded games and check they make sense
# ---------------------------------------------------------------------------
def load_data(path):
    data = torch.load(path)
    states = torch.as_tensor(data["states"])
    masks = torch.as_tensor(data["masks"]).bool()
    labels = torch.as_tensor(data["labels"]).long()
    game_id = torch.as_tensor(data["game_id"]).long()

    n = len(labels)
    assert states.shape[0] == masks.shape[0] == game_id.shape[0] == n, \
        "states, masks, labels and game_id must all have the same number of rows"
    assert states.shape[2] == NUM_TILE_TYPES, "states must be (N, P, 34)"
    assert masks.shape[1] == NUM_TILE_TYPES, "masks must be (N, 34)"

    # Sanity check: the bot must only ever discard a tile that was legal.
    # If this fails, there's a bug in your engine or collection script.
    illegal = (~masks[torch.arange(n), labels]).sum().item()
    if illegal:
        raise ValueError(f"{illegal} rows discard a tile the mask says is illegal")

    print(f"Loaded {n:,} decisions from {game_id.unique().numel():,} games, "
          f"{states.shape[1]} feature lines each")
    return states, masks, labels, game_id


def split_by_game(states, masks, labels, game_id, test_fraction, seed=0, max_train_games=None,
                  values=None):
    """Put whole games into either training or testing, never both.
    max_train_games: train on only this many of the training games (to see how
    accuracy grows with more data). The test games stay exactly the same."""
    games = game_id.unique().tolist()
    random.Random(seed).shuffle(games)
    n_test = max(1, int(len(games) * test_fraction))
    test_games = torch.tensor(games[:n_test])
    train_games = torch.tensor(games[n_test:n_test + max_train_games] if max_train_games
                               else games[n_test:])
    is_test = torch.isin(game_id, test_games)
    is_train = torch.isin(game_id, train_games)

    if values is None:
        values = torch.zeros(len(labels))
    train = (states[is_train], masks[is_train], labels[is_train], values[is_train])
    test = (states[is_test], masks[is_test], labels[is_test], values[is_test])
    print(f"Training on {len(train[2]):,} decisions from {len(train_games):,} games, "
          f"testing on {len(test[2]):,} ({n_test:,} games held out)")
    return train, test


# ---------------------------------------------------------------------------
# Step 2: the neural network -> see ml/model.py
# ---------------------------------------------------------------------------


def batches(data, batch_size, shuffle):
    """Yield (state, mask, label, value) batches. The data already sits on the GPU
    (if there is one), so making a batch is just picking rows: much faster
    than copying from normal memory for every batch. States are stored packed
    (ml/packed.py) and unpacked back into the 49 x 34 grid batch by batch."""
    states, masks, labels, values = data
    order = torch.randperm(len(labels), device=labels.device) if shuffle \
        else torch.arange(len(labels), device=labels.device)
    for start in range(0, len(labels), batch_size):
        rows = order[start:start + batch_size]
        yield unpack_states(states[rows]), masks[rows], labels[rows], values[rows]


# ---------------------------------------------------------------------------
# Step 3: training
# ---------------------------------------------------------------------------
def evaluate(model, data, with_value=False):
    """Top-1: network's favourite tile matches the bot.
       Top-3: the bot's tile is among the network's three favourites.
       With the value head, also the value error (MSE, in (chips/16)^2) and the
       explained variance: 1 - MSE / (MSE of always guessing the average)."""
    model.eval()
    top1 = top3 = total = 0
    sq_err = 0.0
    targets = []
    with torch.no_grad():
        for state, mask, label, target in batches(data, 4096, shuffle=False):
            logits, value = model.forward_with_value(state, mask, want_value=with_value)
            top1 += (logits.argmax(dim=1) == label).sum().item()
            top3 += (logits.topk(3, dim=1).indices == label[:, None]).any(dim=1).sum().item()
            total += len(label)
            if with_value:
                sq_err += ((value - target) ** 2).sum().item()
                targets.append(target)
    model.train()
    result = {"top1": top1 / total, "top3": top3 / total}
    if with_value:
        mse = sq_err / total
        result["value_mse"] = mse
        result["explained"] = 1 - mse / torch.cat(targets).var().item()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="+", help="file(s) saved by data/collect_data.py")
    parser.add_argument("--test-data", default=None,
                        help="separate file used only for testing (then --test-fraction is ignored)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--out", default="bc_model.pt")
    parser.add_argument("--model", default="mlp", choices=sorted(MODELS),
                        help="mlp (DiscardNet), resnet (DiscardResNet) or suitgrid (SuitGridResNet)")
    parser.add_argument("--max-train-games", type=int, default=None,
                        help="train on only this many games (learning-curve experiments)")
    parser.add_argument("--channels", type=int, default=128, help="suitgrid: width")
    parser.add_argument("--blocks", type=int, default=6, help="suitgrid: depth (residual blocks)")
    parser.add_argument("--no-table-summary", action="store_true",
                        help="suitgrid: leave out the whole-table summary in each block")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed for the starting weights and batch order")
    parser.add_argument("--shuffle-labels", action="store_true",
                        help="sanity check: scramble which discard goes with which hand. "
                             "A network that really learns should then do no better than guessing.")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="chance each feature is zeroed while training, e.g. 0.3")
    parser.add_argument("--init", default=None,
                        help="start from this saved model (its type and size are used; "
                             "--model, --channels, --blocks and --dropout are ignored)")
    parser.add_argument("--value-only", action="store_true",
                        help="with --init: freeze the network and train only a (new) value head")
    parser.add_argument("--value-weight", type=float, default=0.0,
                        help="add a value head (critic) trained on chips per hand; its loss is "
                             "multiplied by this (e.g. 0.5). 0 = discard head only")
    args = parser.parse_args()
    if args.value_only:
        if not args.init:
            parser.error("--value-only needs --init (the clone to add a value head to)")
        args.value_weight = args.value_weight or 1.0

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load every file with its grids packed into 205 bytes each (ml/packed.py),
    # so even 100,000+ hands fit on the GPU.
    files = [load_packed(path) for path in args.data]
    states, masks, labels, game_id = (torch.cat(parts) for parts in zip(*files))
    del files
    with_value = args.value_weight > 0
    # Value target: the chips this row's seat won or lost in the hand, divided by
    # VALUE_SCALE so it is roughly between -1 and +1 (networks learn best with small numbers).
    values = torch.zeros(len(labels))
    if with_value:
        points = [load_points(path) for path in args.data]
        if any(p is None for p in points):
            raise SystemExit("--value-weight needs data files with a 'points' column (re-collect them)")
        values = torch.cat(points) / VALUE_SCALE
    num_planes = 49
    print(f"Loaded {len(labels):,} decisions from {game_id.unique().numel():,} games")
    if args.test_data:
        test_points = load_points(args.test_data) if with_value else None
        test_data = load_packed(args.test_data)[:3]
        test_data = (*test_data, test_points / VALUE_SCALE if with_value else torch.zeros(len(test_data[2])))
        n_train = args.max_train_games or game_id.unique().numel()
        keep = torch.isin(game_id, game_id.unique()[torch.randperm(game_id.unique().numel(),
                          generator=torch.Generator().manual_seed(0))[:n_train]])
        train_data = (states[keep], masks[keep], labels[keep], values[keep])
        print(f"Training on {len(train_data[2]):,} decisions from {n_train:,} games, "
              f"testing on {len(test_data[2]):,} from {args.test_data}")
    else:
        train_data, test_data = split_by_game(states, masks, labels, game_id, args.test_fraction,
                                              max_train_games=args.max_train_games, values=values)
    del states, masks, labels, game_id, values
    if args.shuffle_labels:
        # Give every training row the discard from a random other row, but only
        # among tiles that row can legally throw (so the mask stays correct):
        # pick a random legal tile for each row. The test set is left untouched.
        states_t, masks_t, labels_t, values_t = train_data
        random_scores = torch.rand(masks_t.shape).masked_fill(~masks_t, -1.0)
        train_data = (states_t, masks_t, random_scores.argmax(dim=1), values_t)
        print("SANITY CHECK: training labels replaced by random legal tiles")
    # Move everything to the GPU once (about 0.2 KB per decision when packed).
    train_data = tuple(t.to(device) for t in train_data)
    test_data = tuple(t.to(device) for t in test_data)
    num_batches = -(-len(train_data[2]) // args.batch_size)

    size = ({"channels": args.channels, "blocks": args.blocks,
             "table_summary": not args.no_table_summary}
            if args.model == "suitgrid" else {})
    if args.init:
        # Start from a saved model. Its own type, size and dropout win over the flags.
        checkpoint = torch.load(args.init, map_location="cpu")
        args.model = checkpoint.get("model_type", "mlp")
        args.dropout = checkpoint.get("dropout", 0.0)
        size = checkpoint.get("size", {})
        model = load_model(args.init, device, value_head=with_value)
        if args.value_only:
            # A fresh value head; everything else stays exactly as it was.
            model.value_head = build_model(args.model, num_planes, value_head=True,
                                           **size).value_head.to(device)
        print(f"Starting from {args.init}")
    else:
        model = build_model(args.model, num_planes, args.dropout, value_head=with_value, **size).to(device)
    n_weights = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} {size}, dropout {args.dropout}, {n_weights:,} weights, on {device}"
          + (f", value head (loss weight {args.value_weight})" if with_value else ""))
    trainable = model.parameters()
    if args.value_only:
        for p in model.parameters():
            p.requires_grad_(False)                  # freeze the clone ...
        for p in model.value_head.parameters():
            p.requires_grad_(True)                   # ... except the value head
        trainable = model.value_head.parameters()
        print("Training the value head only; the discard network is frozen")

    def training_mode():
        """Dropout on while training, except in a frozen clone (its features must not
        change from batch to batch while the value head learns to read them)."""
        model.train()
        if args.value_only:
            model.eval()
    optimizer = torch.optim.Adam(trainable, lr=args.lr)
    # Learning-rate schedule: start at --lr and glide down to ~0 by the last
    # epoch ("cosine annealing"). Big steps early, fine-tuning steps at the end.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    value_loss_fn = nn.MSELoss()

    best_top1 = 0.0
    best_explained = -float("inf")
    for epoch in range(1, args.epochs + 1):
        training_mode()
        epoch_start = time.time()
        total_loss = total_value_loss = 0.0
        correct = 0
        for state, mask, label, target in batches(train_data, args.batch_size, shuffle=True):
            logits, value = model.forward_with_value(state, mask, want_value=with_value)  # 1. predict
            loss = loss_fn(logits, label)        # 2. how wrong vs the greedy bot?
            if with_value:                       #    ... plus how wrong the chips guess was
                value_loss = value_loss_fn(value, target)
                loss = (value_loss if args.value_only
                        else loss + args.value_weight * value_loss)
                total_value_loss += value_loss.item()
            optimizer.zero_grad()
            loss.backward()                      # 3. work out the nudge
            optimizer.step()                     # 4. apply it
            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == label).sum().item()
        scheduler.step()

        train_top1 = correct / len(train_data[2])
        result = evaluate(model, test_data, with_value)
        top1, top3 = result["top1"], result["top3"]
        note = ""
        # Keep the best version seen so far, judged on the held-out games: by discard
        # accuracy, or (when only the value head learns) by explained variance.
        improved = (result["explained"] > best_explained) if args.value_only else (top1 > best_top1)
        if improved:
            best_top1 = top1
            best_explained = result.get("explained", best_explained)
            torch.save({"state_dict": model.state_dict(), "num_planes": num_planes,
                        "model_type": args.model, "dropout": args.dropout, "size": size,
                        "value_head": with_value, "value_scale": VALUE_SCALE}, args.out)
            note = "  <- saved"
        # "train" = agreement on games it learns from (with dropout on);
        # "test" = agreement on held-out games it never saw. A big gap between
        # them means the network is memorising instead of learning (overfitting).
        value_note = (f"  value: train MSE {total_value_loss / num_batches:.3f}, test MSE "
                      f"{result['value_mse']:.3f}, explains {result['explained']:.1%}"
                      if with_value else "")
        print(f"epoch {epoch:2d}  loss {total_loss / num_batches:.3f}  "
              f"train {train_top1:.2%}  test {top1:.2%}  (top-3 {top3:.1%}){value_note}  "
              f"{time.time() - epoch_start:.0f}s{note}", flush=True)

    print(f"\nBest test accuracy {best_top1:.2%}, model saved to {args.out}")

    # Show one decision from a held-out game.
    checkpoint = torch.load(args.out)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    state, mask, label = unpack_states(test_data[0][:1])[0], test_data[1][0], test_data[2][0]
    hand_counts = state[:4].float().sum(dim=0).long()   # lines 0-3 = hand
    hand = [TILE_NAMES[t] for t in range(NUM_TILE_TYPES) for _ in range(hand_counts[t])]
    with torch.no_grad():
        probs = torch.softmax(model(state[None].to(device).float(), mask[None].to(device)), dim=1)[0]
    top = probs.topk(3)
    print("\nExample hand:", " ".join(hand))
    print("Greedy bot discarded:", TILE_NAMES[label])
    print("Network's top 3:", ", ".join(
        f"{TILE_NAMES[i]} {p:.0%}" for p, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == "__main__":
    main()
