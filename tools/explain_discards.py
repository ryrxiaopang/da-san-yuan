"""
Show what every discard is worth in one position, and explain in words why.

    python tools/explain_discards.py --bot net:runs/bppo_s0.pt --reader runs/reader.pt --deal 800000012 --seat 0 --turn 6 --workers 14

The bot plays deal number --deal in all 4 seats until the player in --seat is about to make
discard number --turn. Then every discard is tried many times (see ml/discard_values.py).
--json FILE also writes the numbers and the sentences to a file, for the learning platform.
--quick runs/hints.pt asks the hint network instead of playing everything out: a little less exact, but it answers at once.

The learning platform can also call this directly from a running game:
    view = view_for(game, seat)
    values = discard_values(view, bot, reader)          # best discard first (bot: a NetworkBot)
    sentence = why(values[3], best=values[0])           # what is wrong with the 4th one?
Or at once, for a hint button: values = quick_values(view, hint_net)
"""

import argparse
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.game import Game                               # noqa: E402
from engine.tiles import hand_name, parse_tiles, tile_name  # noqa: E402
from ml.discard_values import discard_values               # noqa: E402
from ml.hints import load_hint_net, quick_values           # noqa: E402
from ml.model import load_model                            # noqa: E402
from ml.playouts import favourite_tile, play_to_the_end    # noqa: E402
from tools.evaluate import deal_setup, make_bot            # noqa: E402

PLAYERS = ["you", "next", "opposite", "previous"]
# What the margins don't cover (measured with tools/check_discard_values.py, see PROGRESS.md, 2026-12-29)
ABOUT_MARGINS = ("The +/- only covers luck. The imagined hands aren't perfect either, so the chips can be about half a chip "
                 "further off (late in a hand 1 chip), about the same for every discard. Trust the gaps more than the chips.")
ABOUT_QUICK = ("These are quick estimates by a network. The +/- covers 95% of its errors, compared with playing many hands to the end. "
               "Trust the gaps more than the chips.")


def find_position(bot, deal, seat, turn):
    """Let this bot play a deal in all 4 seats. Returns the PlayerView of `seat` when it is about to
    make its `turn`-th discard, or None if the hand ends before that."""
    views = []

    def remember(game, view):
        if view.seat == seat:
            views.append(view)

    play_to_the_end([Game(**deal_setup(deal))], bot, at_discard=remember)
    return views[turn - 1] if len(views) >= turn else None


def show_position(view):
    """The table as this player sees it, as lines of text."""
    lines = [f"Your hand:  {hand_name(view.hand)}" + (f"   (just drew {tile_name(view.drawn)})" if view.drawn is not None else ""),
             f"Seat wind {tile_name(view.seat_wind)}, round wind {tile_name(view.prevailing_wind)}, "
             f"{view.wall_left} tiles left in the wall (the hand is a draw at 15)"]
    for i, name in enumerate(PLAYERS):
        line = f"{name:9s} threw {' '.join(map(tile_name, view.discards[i])) or '-'}"
        if view.melds[i]:
            line += f"   sets: {' '.join(map(tile_name, view.melds[i]))}"
        if view.bonus[i]:
            line += f"   bonus: {' '.join(map(tile_name, view.bonus[i]))}"
        lines.append(line)
    return lines


def table_of(values):
    """The numbers as lines of text, best discard first."""
    lines = ["discard        chips          gap to the best      win   deal in  self-draw  tai when  tiles    useful  worlds",
             "                                                                   by others  winning   to ready tiles"]
    for v in values:
        gap = "best" if v.verdict == "best" else f"{-v.gap:+.2f} +/- {v.gap_margin:.2f}" + ("" if v.verdict == "clearly worse" else " ?")
        lines.append(f"{tile_name(v.tile):4s}{'*' if v.favourite else ' '} {v.chips:+6.2f} +/- {v.margin:.2f}   {gap:18s} "
                     f"{v.win_rate:5.0%}  {v.deal_in_rate:6.0%}  {v.paid_rate:8.0%}  {v.win_tai:8.1f}  {v.shanten:7d}  {v.useful:6d}  {v.worlds:6d}")
    return lines + [f"* = what the bot throws    ? = too close to call: the gap {doubt(values[0])}", about_margins(values)]


def about_margins(values):
    return ABOUT_MARGINS if values[0].worlds else ABOUT_QUICK


def doubt(value):
    """Why a small gap doesn't mean much: playing hands out needs luck, and the quick way isn't exact."""
    return "could be luck" if value.worlds else "is smaller than the errors of the quick way"


def main_reason(value, best):
    """The biggest reason why a discard brings fewer chips than the best one, in words."""
    if value.gap_won >= max(value.gap_dealt_in, value.gap_paid):
        # Fewer wins or smaller wins? Compare what each of the two costs.
        chips_per_win = best.won / best.win_rate if best.win_rate else 0
        if (best.win_rate - value.win_rate) * chips_per_win < value.gap_won / 2:
            return f"your wins are smaller ({value.win_tai:.1f} tai on average instead of {best.win_tai:.1f})"
        words = f"you win less often ({value.win_rate:.0%} of the time instead of {best.win_rate:.0%})"
        if value.shanten > best.shanten:
            words += (f". After it, your hand is {value.shanten} tile{'s' if value.shanten > 1 else ''} away from ready "
                      f"instead of {best.shanten or 'ready'}")
        elif value.shanten == best.shanten and value.useful < best.useful:
            words += f". After it, only {value.useful} unseen tiles help your hand instead of {best.useful}"
        return words
    if value.gap_dealt_in >= value.gap_paid:
        if value.deal_in_rate <= best.deal_in_rate:
            return "it costs more when you throw someone's winning tile"
        words = f"you throw someone's winning tile more often ({value.deal_in_rate:.0%} of the time instead of {best.deal_in_rate:.0%})"
        if value.deal_in_now >= 0.02 and value.deal_in_now > best.deal_in_now:
            words += f", {value.deal_in_now:.0%} of the time with this very tile"
        return words
    if value.paid_rate <= best.paid_rate:
        return "it costs more when the others win by self-draw"
    return f"the others win by self-draw more often ({value.paid_rate:.0%} of the time instead of {best.paid_rate:.0%})"


def why(value, best):
    """A plain sentence or two about one discard, compared with the best one."""
    name, less = tile_name(value.tile), f"{abs(value.gap):.1f} chips {'less' if value.gap >= 0 else 'more'}"
    if value.verdict == "best":
        return (f"Best: throw {name}. It brings {value.chips:+.1f} chips on average (+/- {value.margin:.1f}): you win "
                f"{value.win_rate:.0%} of these hands with {value.win_tai:.1f} tai on average, and throw someone's winning "
                f"tile in {value.deal_in_rate:.0%}.")
    if value.verdict == "too close to call":
        return f"{name} is too close to call: {less}, but that {doubt(value)} (+/- {value.gap_margin:.1f})."
    how_much = "clearly" if value.gap >= 1 else "a little"              # neither is luck, but a small gap stays small
    return f"{name} is {how_much} worse: {less} (+/- {value.gap_margin:.1f}). The main reason: {main_reason(value, best)}."


def as_json(view, values):
    """Everything the learning platform needs, ready for json.dump()."""
    return {
        "hand": [tile_name(t) for t in view.hand],
        "wall_left": view.wall_left,
        "about_margins": about_margins(values),
        "discards": [dict(dataclasses.asdict(v), tile=tile_name(v.tile), why=why(v, values[0])) for v in values],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", default="net:runs/bppo_s0.pt", help="the bot in all 4 seats, with the names of tools/evaluate.py: "
                                                                "net:FILE, net-balanced:FILE (with that pong rule), ...")
    ap.add_argument("--reader", default="runs/reader.pt", help="the hand reader (ml/train_reader.py), or 'none' to deal "
                                                              "the hidden tiles at random")
    ap.add_argument("--deal", type=int, default=800_000_000, help="wall number")
    ap.add_argument("--seat", type=int, default=0, help="whose discard, 0 to 3")
    ap.add_argument("--turn", type=int, default=6, help="which discard of that player: 1 = the first")
    ap.add_argument("--tiles", help='compare only these discards, for example "N 5p"')
    ap.add_argument("--worlds", type=int, default=1000, help="sets of hidden tiles to try. 4 times as many = half the margin")
    ap.add_argument("--workers", type=int, default=1, help="CPU cores to use")
    ap.add_argument("--quick", metavar="HINTS", help="answer at once with this hint network (ml/train_hints.py), without playing hands")
    ap.add_argument("--json", help="also write the result to this file")
    args = ap.parse_args()

    bot = make_bot(args.bot, None)
    view = find_position(bot, args.deal, args.seat, args.turn)
    if view is None:
        sys.exit(f"The hand ends before player {args.seat} makes discard {args.turn}. Try an earlier turn or another deal.")
    print("\n".join(show_position(view)) + "\n")
    tiles = parse_tiles(args.tiles) if args.tiles else None
    if tiles and not set(tiles) <= set(view.hand):
        sys.exit("--tiles may only name tiles that are in the hand")
    if args.quick:
        hint_net, start = load_hint_net(args.quick), time.time()
        values = quick_values(view, hint_net, favourite_tile(bot, view), tiles)
    else:
        reader, start = None if args.reader == "none" else load_model(args.reader), time.time()
        values = discard_values(view, bot, reader, args.worlds, args.workers, tiles=tiles)
    print("\n".join(table_of(values)) + "\n")
    print("\n".join(why(value, values[0]) for value in values))
    print(f"\n({time.time() - start:.1f}s)")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(as_json(view, values), f, indent=1)


if __name__ == "__main__":
    main()
