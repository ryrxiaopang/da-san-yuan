"""
Collect training data: 4 copies of a rule-based teacher bot (GreedyBot unless you say
otherwise) play hands of Singapore mahjong, and every discard is saved as one row in the
format ml/train_bc.py expects.

Run it with:   python data/collect_data.py --games 5000 --out greedy_games.pt
Faster:        python data/collect_data.py --games 20000 --workers 14 --out datasets/greedy_20k.pt
               (14 copies of the game run at once, one per CPU core; same data
               for the same --games, --seed and --workers)
More data:     python data/collect_data.py --games 20000 --workers 14 --first-game-id 20000 --out datasets/greedy_20k_part1.pt
               (each hand's wall is shuffled from its number, so a new range of
               numbers gives new hands, and the files can be trained on together)
Other teacher: python data/collect_data.py --teacher balanced_discards --games 20000 --workers 14 --out datasets/balanced_20k.pt
Then:          python ml/train_bc.py greedy_games.pt
Needs:         pip install -r requirements.txt

"Games" here means hands: each hand is one game_id. Hands are played one after
another with the dealer rule (engine.game.TableState), so every seat wind and
every round wind appears in the data.

What is saved (one row per discard, from the discarding bot's own point of view):
    game_id  (N,)          which hand the row came from (train/test are split by this)
    states   (N, 49, 34)   the input grid, float16 (see ml/encode.py)
    masks    (N, 34)       True where that tile was legal to discard
    labels   (N,)          the tile the teacher discarded, 0-33
    seat     (N,)          extras for debugging and RL; train_bc.py ignores them
    turn     (N,)
    won      (N,)          True if this seat won the hand
    points   (N,)          points this seat won or lost in the hand
"""

import argparse
import multiprocessing
import os
import sys
import time

import torch

# Let this script find the engine/, bots/ and ml/ folders when run from anywhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bots.greedy_bot import GreedyBot          # noqa: E402
from bots.plan_bot import BalancedDiscardBot   # noqa: E402
from engine.game import Game, TableState       # noqa: E402
from engine.view import view_for               # noqa: E402
from ml.encode import encode                   # noqa: E402

TEACHERS = {b.name: b for b in (GreedyBot, BalancedDiscardBot)}


CHUNK = 20_000   # pack grids into blocks this size as we go, to keep memory use down


def collect(num_games, seed=0, progress_every=500, first_game_id=0, teacher="greedy"):
    """Play `num_games` hands and return the rows as a dict of tensors.
    Hands are numbered first_game_id, first_game_id + 1, ... so that several
    workers can each play their own block of hands without clashing ids."""
    bots = [TEACHERS[teacher]() for _ in range(4)]
    rows = {"game_id": [], "seat": [], "turn": [], "states": [], "masks": [], "labels": []}
    packed_states, packed_masks = [], []     # finished blocks of CHUNK rows
    won, points = [], []
    table = TableState()
    hands_won = 0
    start = time.time()

    for game_id in range(first_game_id, first_game_id + num_games):
        game = Game(dealer=table.dealer, prevailing=table.prevailing, seed=seed * 10_000_000 + game_id)
        first_row = len(rows["labels"])

        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            action = bots[seat].choose_action(view)

            if action.kind == "discard":
                state, mask = encode(view)
                # Sanity check: the mask must match the engine's list of legal discards.
                legal_discards = {a.tile for a in view.legal if a.kind == "discard"}
                assert legal_discards == {t for t in range(34) if mask[t]}, "mask doesn't match the engine"
                rows["game_id"].append(game_id)
                rows["seat"].append(seat)
                rows["turn"].append(game.turns)
                rows["states"].append(state)
                rows["masks"].append(mask)
                rows["labels"].append(action.tile)

            game.apply(seat, action)

        # Thousands of separate small tensors use much more memory than one block,
        # so every CHUNK rows the grids are packed into a single tensor.
        if len(rows["states"]) >= CHUNK:
            packed_states.append(torch.stack(rows["states"]))
            packed_masks.append(torch.stack(rows["masks"]))
            rows["states"], rows["masks"] = [], []

        # The hand is over: now we know who won and the points, so tag this hand's rows.
        result = game.result
        for seat in rows["seat"][first_row:]:
            won.append(result.winner == seat)
            points.append(result.deltas[seat])
        hands_won += result.winner is not None
        table.next_hand(result, game.any_kong())

        done = game_id - first_game_id + 1
        if done % progress_every == 0:
            rate = done / (time.time() - start)
            print(f"[hands from {first_game_id:,}] {done:,} hands, {len(rows['labels']):,} discards so far "
                  f"({rate:.1f} hands/s)", flush=True)

    if rows["states"]:
        packed_states.append(torch.stack(rows["states"]))
        packed_masks.append(torch.stack(rows["masks"]))
    data = {
        "game_id": torch.tensor(rows["game_id"]),
        "states": torch.cat(packed_states),
        "masks": torch.cat(packed_masks),
        "labels": torch.tensor(rows["labels"]),
        "seat": torch.tensor(rows["seat"]),
        "turn": torch.tensor(rows["turn"]),
        "won": torch.tensor(won),
        "points": torch.tensor(points),
    }
    return data, hands_won


def _worker(job):
    """Run by each worker process: play one block of hands."""
    num_games, seed, first_game_id, teacher = job
    return collect(num_games, seed, first_game_id=first_game_id, teacher=teacher)


def collect_parallel(num_games, seed, workers, first_game_id=0, teacher="greedy"):
    """Split the hands into equal blocks, play the blocks at the same time on
    separate CPU cores, then join the rows back together in order."""
    if workers <= 1:
        return collect(num_games, seed, first_game_id=first_game_id, teacher=teacher)
    block = -(-num_games // workers)          # hands per worker, rounded up
    jobs = [(min(block, num_games - start), seed, first_game_id + start, teacher)
            for start in range(0, num_games, block)]
    with multiprocessing.Pool(len(jobs)) as pool:
        results = pool.map(_worker, jobs)
    data = {key: torch.cat([r[0][key] for r in results]) for key in results[0][0]}
    return data, sum(r[1] for r in results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=5000, help="number of hands to play")
    parser.add_argument("--out", default="greedy_games.pt")
    parser.add_argument("--seed", type=int, default=0, help="same seed = exactly the same data")
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU cores to use; each plays its own block of hands")
    parser.add_argument("--first-game-id", type=int, default=0,
                        help="number of the first hand; give each new file its own range "
                             "(e.g. 20000 after a 20,000-hand file) so files can be combined")
    parser.add_argument("--teacher", default="greedy", choices=sorted(TEACHERS),
                        help="the bot that plays all 4 seats, and whose discards the network will copy")
    args = parser.parse_args()

    start = time.time()
    data, hands_won = collect_parallel(args.games, args.seed, args.workers, args.first_game_id,
                                       args.teacher)
    torch.save(data, args.out)
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"Saved {len(data['labels']):,} discards from {args.games:,} hands to {args.out} "
          f"({size_mb:.0f} MB) in {(time.time() - start) / 60:.1f} min. "
          f"{hands_won / args.games:.0%} of hands ended in a win.")


if __name__ == "__main__":
    main()
