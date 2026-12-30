"""
Train the hint network: what is every discard worth, answered at once (for the hint button of the web demo).

    python ml/train_hints.py --bot net:runs/claims_s0.pt --hands 100000 --workers 14 --out runs/hints.pt

ml/discard_values.py answers the same question by playing hundreds of hands to the end, every time it is asked. That takes
many seconds on a fast PC. The hint network does this work beforehand, so later one look at the table is enough.

  1. COLLECT  The bot plays against itself. At some discards we stop, throw every tile of the hand once, and play each of
              these hands to the end with the real hidden tiles. How they ended is written down.
  2. TRAIN    The network sees what the player saw, and learns to say how the hand ends after each discard.

One such ending is mostly luck, and the network can't see the hidden tiles that caused it. So the best it can do is to
say the AVERAGE over everything that could be hidden, and that is exactly what we want to know. (The hidden tiles are only
used to make the answers. No hand reader is needed, and so none of its errors get in.)

People don't play like the bot, so the network must also know hands in which a player threw something odd. Therefore we also stop at
some later moments in the hands that were played out: the same player, after a random discard.

Stopping is no problem: run the same command again and it carries on. It keeps what it needs for that next to --out, in
*_data_0.pt, *_data_1.pt, ... Delete those to start from zero, for example for a new bot.
"""

import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.game import Action, Game                       # noqa: E402
from engine.imagine import imagined_game                   # noqa: E402
from engine.tiles import NUM_TILE_TYPES                    # noqa: E402
from ml.decisions import questions                         # noqa: E402
from ml.discard_values import DEALT_IN, NOBODY, PAID, WON, what_happened  # noqa: E402
from ml.encode import NUM_PLANES, encode_bytes             # noqa: E402
from ml.hints import SWAPS, TILE_LINES                     # noqa: E402
from ml.model import HINT_NETS, HINTS, MAX_TAI, VALUE_SCALE, EqualViewsNet  # noqa: E402
from ml.packed import NUM_BYTES, unpack_states             # noqa: E402
from ml.playouts import favourite_choices, likes_short_numbers, play_to_the_end  # noqa: E402
from ml.train_reader import load_if_same, save_safely      # noqa: E402
from tools.evaluate import deal_setup, make_bot            # noqa: E402

FIRST_DEAL = 900_000_000           # walls for the hint network: never used for anything else
FIRST_TEST_DEAL = 950_000_000
SIDE_BY_SIDE = 64                  # hands played at the same time (each one branches into about 45 playouts)
LATER_SHARE = 0.02                 # about 50 moments follow after every position, so this gives about one new position for each
NOT_IN_HAND = -1                   # in the column "ending", for tiles this player doesn't have
SHARED_WEIGHT = 0.1                # see loss_of(); 1 = the ordinary squared error


# ---------------------------------------------------------------------------
# Step 1: collect
# ---------------------------------------------------------------------------
class Position:
    """A moment in which a player is about to throw a tile: what they see, and what is really hidden."""

    def __init__(self, game, view):
        self.view = view
        self.hands = [list(game.players[(view.seat + k) % 4].hand) for k in (1, 2, 3)]
        self.wall = game.wall[game.front:game.back]


def play_out(positions, bot, rng):
    """
    Throw every tile of the hand in every position, and play on. Returns
      results: [positions, 5, 34] whole numbers, see what_happened() in ml/discard_values.py
      turns:   [positions, 34] how many more tiles this player threw in each of these hands
      next_turns: all those later moments, as (game, view): hand by hand, in the order of `turns`
      later:   a small share of those moments (LATER_SHARE) as new positions
    """
    games, start_of, moments, later = [], {}, {}, []
    for number, position in enumerate(positions):
        for tile in sorted(set(position.view.hand)):
            game = imagined_game(position.view, position.hands, position.wall)
            game.apply(position.view.seat, Action("discard", tile))
            games.append(game)
            start_of[id(game)], moments[id(game)] = (number, tile), []

    def remember(game, view):
        number, _ = start_of[id(game)]
        if view.seat == positions[number].view.seat:
            moments[id(game)].append(view)
            # The same chance for every moment. Not "one moment from every position": short hands would count too much, and in
            # those somebody was strong (see random_position() in tools/check_discard_values.py).
            if rng.random() < LATER_SHARE:
                later.append(Position(game, view))

    play_to_the_end(games, bot, at_discard=remember)
    results = torch.zeros(len(positions), 5, NUM_TILE_TYPES, dtype=torch.int8)
    turns = torch.zeros(len(positions), NUM_TILE_TYPES, dtype=torch.int8)
    results[:, 1] = NOT_IN_HAND
    for game in games:
        number, tile = start_of[id(game)]
        results[number, :, tile] = torch.tensor(what_happened(game, positions[number].view), dtype=torch.int8)
        turns[number, tile] = len(moments[id(game)])
    return results, turns, [(game, view) for game in games for view in moments[id(game)]], later


def packed_views(views):
    """What these players see, packed: [views, 205]. (Also works for an empty list.)"""
    return torch.tensor([list(encode_bytes(view)) for view in views], dtype=torch.uint8).view(-1, NUM_BYTES + 1)


def collect(job):
    """
    Play some hands with the bot in all 4 seats, and play out all discards at a random share of the moments. Returns columns:
      1-4  for every position: what the player saw (packed), the results of all discards, how many turns followed after each,
           and the bot's own favourite
      5-7  for all those later turns: what the player saw (packed), the tile the bot threw, and whether that tile was someone's
           winning tile or got ponged
    """
    bot_name, first_deal, hands, keep = job
    torch.set_num_threads(1)
    bot, rng = make_bot(bot_name, None), np.random.default_rng(first_deal)
    columns = []
    for start in range(first_deal, first_deal + hands, SIDE_BY_SIDE):
        positions = []

        def keep_some(game, view):
            if rng.random() < keep:
                positions.append(Position(game, view))

        games = [Game(**deal_setup(deal)) for deal in range(start, min(start + SIDE_BY_SIDE, first_deal + hands))]
        play_to_the_end(games, bot, at_discard=keep_some)
        for _ in range(2):                                      # the bot's own hands, then the ones with an odd discard
            if positions:
                results, turns, next_turns, later = play_out(positions, bot, rng)
                views = [position.view for position in positions]
                favourites = favourite_choices(bot, [(view, questions(view)[-1]) for view in views])
                columns.append((
                    packed_views(views), results, turns, torch.tensor(favourites),
                    packed_views([view for _, view in next_turns]),
                    torch.tensor([game.log[len(view.history)].tile for game, view in next_turns], dtype=torch.int8),
                    torch.tensor([what_happened(game, view)[3:] for game, view in next_turns], dtype=torch.int8).view(-1, 2)))
                positions = later
    return [torch.cat(column) for column in zip(*columns)]


def collect_all(bot_name, first_deal, hands, keep, workers):
    block = max(1, min(SIDE_BY_SIDE, -(-hands // workers)))
    jobs = [(bot_name, first_deal + s, min(block, hands - s), keep) for s in range(0, hands, block)]
    if workers == 1:
        parts = [collect(job) for job in jobs]
    else:
        with multiprocessing.Pool(workers) as pool:
            parts = pool.map(collect, jobs, chunksize=1)
    return [torch.cat(column) for column in zip(*parts)]


# ---------------------------------------------------------------------------
# Step 2: train
# ---------------------------------------------------------------------------
def answers_from(results):
    """What the network should have said: the numbers of HINTS for these playouts [n, 10, 34], and which tiles were in
    the hand [n, 34]. The answers of one playout are all or nothing (a win rate of 0 or 1); the average is what counts."""
    chips, ending, tai, right_away, ponged = results.float().unbind(dim=1)
    chips = chips / VALUE_SCALE
    won, dealt_in, paid, nobody = [(ending == kind).float() for kind in (WON, DEALT_IN, PAID, NOBODY)]
    return torch.stack([chips * won, chips * dealt_in, chips * paid, won, dealt_in, paid, nobody, right_away, ponged,
                        tai / MAX_TAI], dim=1), ending != NOT_IN_HAND


def swap_suits(states, answers, in_hand):
    """
    Turn every example into an equally true one: the suits change places and the numbers may be turned round, in one of the 12 ways
    of suit_swaps() in ml/hints.py. The answers stay true, so the network can learn 12 times as much from every playout.
    """
    source = SWAPS.to(states.device)[torch.randint(len(SWAPS), (len(states),))][:, None]              # [n, 1, 34]
    states = states.clone()
    states[:, :TILE_LINES] = states[:, :TILE_LINES].gather(2, source.expand(-1, TILE_LINES, -1))
    return states, answers.gather(2, source.expand(-1, answers.shape[1], -1)), in_hand.gather(1, source[:, 0])


def loss_of(numbers, answers, in_hand, shared_weight=SHARED_WEIGHT):
    """
    The squared error, averaged over the 10 numbers and the tiles in the hand. The guess with the smallest squared error
    is the average, so that is what the network learns to say.

    All discards of a position were tried with the same hidden tiles. So most of the luck is the same for all of them: it
    moves all their chips up or down together, but hardly changes which discard is better. That is why the error is split
    in two: `shared` (how far all discards together are off) counts less than `own` (what is left for each discard).
    """
    in_hand = in_hand[:, None].float()                                       # [n, 1, 34]
    tiles = in_hand.sum(dim=2)
    error = (numbers - answers) * in_hand
    shared = error.sum(dim=2) / tiles                                        # [n, 10]
    own = ((error - shared[:, :, None] * in_hand) ** 2).sum(dim=2) / tiles
    return (own + shared_weight * shared ** 2).mean()


def new_hint_net(bot, dropout):
    """Start with what the bot already knows about hands: only the last layers are new. They start at 0. The hint network is of the
    same type as the bot. Returns the network, its type and its size."""
    model = bot.model
    if isinstance(model, EqualViewsNet):                       # (this type has no dropout)
        kind, size, last_layers = "equalviews", {"channels": model.honour_tile.in_features}, ["suit_tile", "honour_tile", "suit_out", "honour_out"]
        more = {}
    else:
        kind, size, last_layers = "suitgrid", {"channels": model.stem.out_channels}, ["tile_head", "global_head.5"]
        more = {"dropout": dropout}
    size["blocks"] = len(model.blocks)
    hint_net = HINT_NETS[kind](NUM_PLANES, **size, **more)
    known = {name: weight for name, weight in model.state_dict().items()
             if name in hint_net.state_dict() and name.rpartition(".")[0] not in last_layers}
    hint_net.load_state_dict({**hint_net.state_dict(), **known})
    for name in last_layers:
        torch.nn.init.zeros_(hint_net.get_submodule(name).weight)
        torch.nn.init.zeros_(hint_net.get_submodule(name).bias)
    return hint_net, kind, size


def better_answers(hint_net, data, answers, lam, device, chunk=4096):
    """
    How a hand ends is mostly luck, and most of that luck comes long after the discard. So don't only look at the end: a discard was
    good if this player's next turns look good. `hint_net` (as far as it has learned until now) says how they look.

    Just like GAE in PPO: the answer for a discard is (1 - lam) x what the network says about the player's next turn + lam x the answer
    for that next turn, which is worked out in the same way, and so on until the end of the hand. lam = 1: only the end of the hand
    counts (honest, but full of luck). lam = 0: only the next turn counts (calm, but only as good as the network).

    Returns the answers for the positions [n, 10, 34], and for all those later turns [m, 10].
    """
    _, results, turns, _, next_seen, next_tiles, next_now = data
    said = torch.zeros(len(next_seen), len(HINTS))                               # what the network says about those later turns
    for place in torch.arange(len(next_seen)).split(chunk) if lam < 1 else ():
        with torch.no_grad(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda" or likes_short_numbers()):
            numbers = hint_net(unpack_states(next_seen[place].to(device))).float().cpu()
        said[place] = numbers.gather(2, next_tiles[place].long()[:, None, None].expand(-1, len(HINTS), 1)).squeeze(2)
    position, tile = (results[:, 1] != NOT_IN_HAND).nonzero(as_tuple=True)       # one line for every hand that was played out
    answer = answers[position, :, tile]                                          # first: how it ended
    left = turns[position, tile].long()
    first = left.cumsum(0) - left                                                # where its later turns begin
    next_answers = torch.zeros(len(next_seen), len(HINTS))
    for turn in range(int(left.max()), 0, -1):                                   # from the last turn back to the first
        there = left >= turn
        place = first[there] + turn - 1
        next_answers[place] = answer[there]
        answer[there] = (1 - lam) * said[place] + lam * answer[there]
    right_away = [HINTS.index("deal_in_now"), HINTS.index("pong_rate")]          # these are known at once, without any luck later
    next_answers[:, right_away] = next_now.float()
    better = answers.clone()
    better[position, :, tile] = answer
    better[:, right_away] = answers[:, right_away]
    return better, next_answers


def with_margin(values):
    """Average and its 95% margin."""
    return values.mean().item(), 1.96 * values.std().item() / len(values) ** 0.5


def check(hint_net, data, device, shared_weight=SHARED_WEIGHT, chunk=1024):
    """On hands the network never saw. Returns
      loss       what training tries to make small
      explained  how much of the spread in chips it can explain (0 = always says the average). Most of it is luck, so this stays small
      slope      1 = when it says "2 chips less than the bot's discard", it is really 2 chips less on average (with margin)
      gain       chips won by throwing its best discard instead of the bot's (with margin)"""
    said, losses = [], []
    for start in range(0, len(data[0]), chunk):
        states, results = [column[start:start + chunk].to(device) for column in data[:2]]
        with torch.no_grad():
            numbers = hint_net(unpack_states(states)).float()
        losses.append(loss_of(numbers, *answers_from(results), shared_weight).item() * len(states))
        said.append(numbers[:, :3].sum(dim=1).cpu() * VALUE_SCALE)
    said, real, in_hand, favourite = torch.cat(said), data[1][:, 0].float(), data[1][:, 1] != NOT_IN_HAND, data[3][:, None]
    average = real[in_hand].mean()
    explained = 1 - ((said - real)[in_hand] ** 2).mean() / ((average - real)[in_hand] ** 2).mean()
    said_gap, real_gap = [(chips.gather(1, favourite) - chips) * in_hand for chips in (said, real)]
    top, bottom = (said_gap * real_gap).sum(dim=1), (said_gap ** 2).sum(dim=1)
    slope = (top.sum() / bottom.sum()).item()
    slope_margin = 1.96 * ((top - slope * bottom) ** 2).sum().item() ** 0.5 / bottom.sum().item()
    best = said.masked_fill(~in_hand, -1e9).argmax(dim=1, keepdim=True)
    return {"loss": sum(losses) / len(real), "explained": explained.item(), "slope": (slope, slope_margin),
            "gain": with_margin((real.gather(1, best) - real.gather(1, favourite)).squeeze(1))}


def main(command=None):
    ap = argparse.ArgumentParser(description="Train the hint network (see the top of this file)")
    ap.add_argument("--bot", default="net:runs/claims_s0.pt", help="the bot that plays all hands, with the names of tools/evaluate.py")
    ap.add_argument("--start", help="start with the body of this bot instead (same names). The hint network gets the same type")
    ap.add_argument("--hands", type=int, default=100_000, help="hands of self-play to learn from (about 4 positions each)")
    ap.add_argument("--test-hands", type=int, default=2000, help="extra hands, only for checking")
    ap.add_argument("--keep", type=float, default=0.05, help="share of the discards at which we stop and try everything")
    ap.add_argument("--part", type=int, default=5000, help="save after this many hands, so a crash can't cost more")
    ap.add_argument("--passes", type=int, default=6, help="how many times to go through all positions")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=0.7, help="see better_answers()")
    ap.add_argument("--first-passes", type=int, default=2, help="passes that only look at how the hands ended")
    ap.add_argument("--refresh", type=int, default=2, help="passes before the network judges the next turns again")
    ap.add_argument("--next-turns", type=float, default=1.0, help="how many later turns to learn from, for every position")
    ap.add_argument("--shared-weight", type=float, default=SHARED_WEIGHT, help="see loss_of()")
    ap.add_argument("--swap-suits", action=argparse.BooleanOptionalAction, default=True, help="see swap_suits()")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="CPU cores for step 1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/hints.pt")
    args = ap.parse_args(command)

    name, parts = os.path.splitext(args.out)[0], []
    blocks = [("test", FIRST_TEST_DEAL, args.test_hands)] + [
        (str(i), FIRST_DEAL + first, min(args.part, args.hands - first)) for i, first in enumerate(range(0, args.hands, args.part))]
    for label, first_deal, hands in blocks:
        start, file = time.time(), f"{name}_data_{label}.pt"
        settings = {"bot": args.bot, "first_deal": first_deal, "hands": hands, "keep": args.keep}
        if not os.path.exists(file):
            columns = collect_all(args.bot, first_deal, hands, args.keep, args.workers)
            save_safely({"settings": settings, "columns": columns}, file)
            print(f"part {label}: {len(columns[0]):,} positions from {hands:,} hands in {time.time() - start:.0f}s", flush=True)
        parts.append(load_if_same(file, settings)["columns"])
    train(args, [torch.cat(column) for column in zip(*parts[1:])], test=parts[0])


def one_tile(tiles, answers):
    """The later turns in the same form as the positions: answers [n, 10, 34] and which tiles were tried. Here that is only one,
    the tile the bot threw."""
    everywhere = torch.zeros(len(tiles), len(HINTS), NUM_TILE_TYPES)
    everywhere.scatter_(2, tiles.long()[:, None, None].expand(-1, len(HINTS), 1), answers[:, :, None])
    return everywhere, torch.nn.functional.one_hot(tiles.long(), NUM_TILE_TYPES).bool()


def train(args, data, test):
    """Step 2: learn from the positions in `data`, and keep the pass that does best on the ones in `test`."""
    torch.manual_seed(args.seed)
    hint_net, kind, size = new_hint_net(make_bot(args.start or args.bot, None), args.dropout)
    hint_net.to(args.device)
    optimizer = torch.optim.AdamW(hint_net.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.passes * (len(data[0]) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps + 1, pct_start=0.1)
    best, (positions, results, _, _, next_seen, next_tiles, next_now) = None, data
    ends, in_hand = answers_from(results)
    for number in range(1, args.passes + 1):
        start, total = time.time(), 0.0
        if number == 1:                                                   # first learn from how the hands ended
            answers, next_answers = better_answers(hint_net, data, ends, 1.0, args.device)
        elif number > args.first_passes and (number - args.first_passes - 1) % args.refresh == 0:
            answers, next_answers = better_answers(hint_net.eval(), data, ends, args.lam, args.device)
        order = torch.randperm(len(positions))
        batches = order[:len(order) // args.batch * args.batch].view(-1, args.batch)
        hint_net.train()
        for picked in batches:
            some = torch.randint(len(next_seen), (int(args.batch * args.next_turns),))
            more_answers, more_tiles = one_tile(next_tiles[some], next_answers[some])
            batch = [torch.cat(columns).to(args.device) for columns in ((positions[picked], next_seen[some]),
                                                                        (answers[picked], more_answers), (in_hand[picked], more_tiles))]
            batch[0] = unpack_states(batch[0])
            if args.swap_suits and not hint_net.one_look:              # (that one can't tell the versions apart anyway)
                batch = swap_suits(*batch)
            loss = loss_of(hint_net(batch[0]), batch[1], batch[2], args.shared_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hint_net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
        found = check(hint_net.eval(), test, args.device, args.shared_weight)
        print(f"pass {number}/{args.passes}  loss: training {total / len(batches):.4f}  new hands {found['loss']:.4f}  "
              f"explains {found['explained']:.1%} of the chips  gaps: slope {found['slope'][0]:.2f} +/- {found['slope'][1]:.2f}  "
              f"its best discard instead of the bot's: {found['gain'][0]:+.2f} +/- {found['gain'][1]:.2f} chips  "
              f"({time.time() - start:.0f}s)", flush=True)
        if best is None or found["loss"] < best:             # keep the pass that does best on new hands
            best = found["loss"]
            save_safely({"state_dict": hint_net.state_dict(), "num_planes": NUM_PLANES, "model_type": kind, "size": size, "hints": HINTS,
                         "bot": args.bot, "check": found}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
