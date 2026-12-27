"""
Train the hand reader: a network that guesses the other players' hands (see ml/read_hands.py).

    python ml/train_reader.py --bot runs/bppo_s0.pt --hands 20000 --workers 14 --out runs/reader.pt

This is supervised learning, like cloning GreedyBot: every example comes with the right answer.
  1. COLLECT  The bot plays against itself. At some of the discards we write down what the table
              looked like and what the other three players really held.
  2. TRAIN    Take an example, show the network a random part of the hidden hand (0 to 12 tiles)
              and let it guess one of the missing tiles. Its guess is a chance for every tile;
              learning makes the chance of the tiles that were really there higher.

The true hands are only used as answers here. When the reader is used, it never sees them.

How good is it? The "surprise" (the loss) is compared with dealing at random on hands that were
kept apart. Lower is better: a surprise that is 0.2 lower means the right tile got a chance that
is about 1.2 times higher (e^0.2), for every tile that is filled in.

Stopping is no problem: run the same command again and it carries on from the last finished pass.
(It keeps what it needs for that next to --out, in *_data.pt and *_resume.pt. Delete those two
files to start from zero, for example for a new bot.)
"""

import argparse
import multiprocessing
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bots.greedy_bot import GreedyBot                      # noqa: E402
from engine.game import Action, Game                       # noqa: E402
from engine.imagine import unseen_tiles                    # noqa: E402
from engine.tiles import NUM_TILE_TYPES                    # noqa: E402
from ml.encode import encode_many                          # noqa: E402
from ml.model import build_model, load_model               # noqa: E402
from ml.packed import pack_states, unpack_states           # noqa: E402
from ml.read_hands import (READER_PLANES, SCALE, likes_short_numbers, network_scores,  # noqa: E402
                           opponents_chairs, reader_chances, reader_input)
from ml.train_reinforce import advance                     # noqa: E402
from tools.evaluate import deal_setup                      # noqa: E402

FIRST_DEAL = 700_000_000           # walls for the reader: never used for anything else
SIDE_BY_SIDE = 256                 # hands played at the same time


# ---------------------------------------------------------------------------
# Step 1: collect
# ---------------------------------------------------------------------------
def examples_from(game, view):
    """Three examples, one for each opponent of the player who is about to discard."""
    grids, timing = opponents_chairs(view)
    left = torch.tensor(unseen_tiles(view)[0])
    answers, lefts = [], []
    for k in (1, 2, 3):
        hand = game.players[(view.seat + k) % 4].hand_tiles()
        answers.append(hand + [-1] * (13 - len(hand)))
        lefts.append(left.clone())
        for tile in hand:                                   # gone for the players filled in later
            left[tile] -= 1
    return pack_states(grids), timing, torch.tensor(answers, dtype=torch.int8), torch.stack(lefts).to(torch.uint8)


def collect(job):
    """Play some hands with the bot in all 4 seats and keep a random share of the positions."""
    bot_path, first_deal, hands, keep = job
    torch.set_num_threads(1)
    network, rules = load_model(bot_path), GreedyBot()
    chooser = torch.Generator().manual_seed(first_deal)
    rows = []
    for start in range(first_deal, first_deal + hands, SIDE_BY_SIDE):
        games = [Game(**deal_setup(deal)) for deal in range(start, min(start + SIDE_BY_SIDE, first_deal + hands))]
        waiting = [(game, advance(game, rules)) for game in games]
        while waiting := [(game, view) for game, view in waiting if view is not None]:
            for (game, view), chance in zip(waiting, torch.rand(len(waiting), generator=chooser).tolist()):
                if chance < keep:
                    rows.append(examples_from(game, view))
            tiles = network_scores(network, *encode_many([view for _, view in waiting])).argmax(dim=1).tolist()
            for (game, view), tile in zip(waiting, tiles):
                game.apply(view.seat, Action("discard", tile))
            waiting = [(game, advance(game, rules)) for game, _ in waiting]
    return [torch.cat(column) for column in zip(*rows)]


def collect_all(bot_path, first_deal, hands, keep, workers):
    block = max(1, -(-hands // (workers * 4)))              # small blocks, so all cores finish together
    jobs = [(bot_path, first_deal + s, min(block, hands - s), keep) for s in range(0, hands, block)]
    if workers == 1:
        parts = [collect(job) for job in jobs]
    else:
        with multiprocessing.Pool(workers) as pool:
            parts = pool.map(collect, jobs, chunksize=1)
    return [torch.cat(column) for column in zip(*parts)]


# ---------------------------------------------------------------------------
# Step 2: train
# ---------------------------------------------------------------------------
def make_question(grids, timing, answers, left, generator=None):
    """
    Fill in a random part of each hidden hand and ask for the rest.
    Returns (states, possible tiles, copies left, chance each tile should get).
    """
    n = len(answers)
    present = answers >= 0
    size = present.sum(dim=1)
    shown = (torch.rand(n, device=answers.device, generator=generator) * size).long()       # 0 to size - 1 tiles
    # Shuffle each hand (empty places last); the first `shown` tiles are filled in, the rest is the question.
    order = torch.rand(answers.shape, device=answers.device, generator=generator).masked_fill(~present, 2.0)
    place = order.argsort(dim=1).argsort(dim=1)
    tiles = answers.long().clamp(min=0)

    def count(which):
        return torch.zeros(n, NUM_TILE_TYPES, device=answers.device).scatter_add_(1, tiles, which.float())

    hands = count(present & (place < shown[:, None]))
    missing = count(present & (place >= shown[:, None]))
    left = left - hands
    states, possible = reader_input(grids, timing, hands, left)
    states[:, -1] = ((size - shown) / SCALE)[:, None]
    return states, possible, left, missing / missing.sum(dim=1, keepdim=True)


def surprise(log_chance, wanted):
    """The loss (cross-entropy): how surprised the network is by the tiles that were really there."""
    return -(wanted * log_chance.clamp(min=-50)).sum(dim=1)


def check(model, data, device, chunk=4096):
    """Average surprise on hands the network never saw: (reader, dealing at random)."""
    ours, chance = 0.0, 0.0
    same_questions = torch.Generator(device).manual_seed(0)
    for start in range(0, len(data[0]), chunk):
        packed, timing, answers, left = [column[start:start + chunk].to(device) for column in data]
        states, possible, left, wanted = make_question(unpack_states(packed), timing, answers, left, same_questions)
        with torch.no_grad():
            scores = model(states, possible)
        ours += surprise(reader_chances(scores, left), wanted).sum().item()
        chance += surprise(reader_chances(torch.zeros_like(scores), left), wanted).sum().item()
    return ours / len(data[0]), chance / len(data[0])


def save_safely(content, path):
    """Write to a second file first, so a crash halfway can't ruin the last good one."""
    torch.save(content, path + ".part")
    os.replace(path + ".part", path)


def load_if_same(path, settings, device="cpu"):
    """Load a file of an earlier run, but only if that run had the same settings."""
    saved = torch.load(path, map_location=device)
    if saved["settings"] != settings:
        sys.exit(f"{path} was made with other settings:\n  {saved['settings']}\nnot\n  {settings}\n"
                 f"Delete it to start again, or choose another --out.")
    return saved


def main(command=None):
    ap = argparse.ArgumentParser(description="Train the hand reader (see the top of this file)")
    ap.add_argument("--bot", default="runs/bppo_s0.pt", help="the network whose hands it learns to read")
    ap.add_argument("--hands", type=int, default=20000, help="hands of self-play to learn from")
    ap.add_argument("--test-hands", type=int, default=1000, help="extra hands, only for checking")
    ap.add_argument("--keep", type=float, default=0.33, help="share of the discards to keep (neighbours are nearly the same)")
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--passes", type=int, default=10, help="how many times to go through all examples")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=1, help="CPU cores for step 1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/reader.pt")
    args = ap.parse_args(command)

    name = os.path.splitext(args.out)[0]
    data_file, resume_file = name + "_data.pt", name + "_resume.pt"
    collecting = {"bot": args.bot, "hands": args.hands, "test_hands": args.test_hands, "keep": args.keep}
    if os.path.exists(data_file):
        saved = load_if_same(data_file, collecting)
    else:
        start = time.time()
        saved = {"settings": collecting,
                 "train": collect_all(args.bot, FIRST_DEAL, args.hands, args.keep, args.workers),
                 "test": collect_all(args.bot, FIRST_DEAL + 50_000_000, args.test_hands, args.keep, args.workers)}
        save_safely(saved, data_file)
        print(f"Collected {len(saved['train'][0]):,} examples from {args.hands:,} hands in {time.time() - start:.0f}s", flush=True)
    train, test = saved["train"], saved["test"]

    torch.manual_seed(0)
    size = {"channels": args.channels, "blocks": args.blocks}
    model = build_model("suitgrid", READER_PLANES, **size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.passes * (len(train[0]) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps + 1, pct_start=0.1)
    first_pass = 1
    training = {**collecting, **size, "passes": args.passes, "batch": args.batch, "lr": args.lr}
    if os.path.exists(resume_file):
        resume = load_if_same(resume_file, training, args.device)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["schedule"])
        first_pass = resume["passes_done"] + 1

    chip = torch.device(args.device).type                   # "cuda" or "cpu"
    for number in range(first_pass, args.passes + 1):
        start, total = time.time(), 0.0
        order = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(number))
        batches = order[:len(order) // args.batch * args.batch].view(-1, args.batch)
        for picked in batches:
            packed, timing, answers, left = [column[picked].to(args.device) for column in train]
            states, possible, left, wanted = make_question(unpack_states(packed), timing, answers, left)
            with torch.autocast(chip, torch.bfloat16, enabled=likes_short_numbers(chip)):
                scores = model(states, possible)
            loss = surprise(reader_chances(scores.float(), left), wanted).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        ours, chance = check(model, test, args.device)
        print(f"pass {number:2d}/{args.passes}  surprise: training {total / len(batches):.4f}  "
              f"new hands {ours:.4f}  dealing at random {chance:.4f}  ({time.time() - start:.0f}s)", flush=True)
        save_safely({"state_dict": model.state_dict(), "num_planes": READER_PLANES, "model_type": "suitgrid",
                     "size": size, "reads": args.bot, "surprise": ours, "surprise_random": chance}, args.out)
        save_safely({"settings": training, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "schedule": schedule.state_dict(), "passes_done": number}, resume_file)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
