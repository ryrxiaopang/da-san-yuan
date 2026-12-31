"""
Which of two bots does better against the same players?

    python tools/evaluate.py --bot net:runs/a.pt --vs strangers --deals 20000 --workers 14 --save-deals runs/a_strangers.json
    python tools/evaluate.py --bot net:runs/b.pt --vs strangers --deals 20000 --workers 14 --save-deals runs/b_strangers.json
    python tools/compare_matches.py runs/a_strangers.json runs/b_strangers.json

Both bots got the same tiles and met the same players. So a good part of the luck is the same in both matches, and it
disappears when we look at the difference in every single deal. For two similar bots this is as precise as about three
times as many deals.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.evaluate import mean_and_ci                     # noqa: E402


def difference(a, b):
    """How many chips per hand does the bot of match `a` win more than the bot of match `b`? Returns (average, low, high) with a
    95% confidence interval. If one match has more deals, only the deals that both have count."""
    if (a["vs"], a["first_deal"]) != (b["vs"], b["first_deal"]):
        raise ValueError("these matches had other players or other deals")
    return mean_and_ci([x - y for x, y in zip(a["scores"], b["scores"])])


def main():
    if len(sys.argv) != 3:
        sys.exit("Usage: python tools/compare_matches.py MATCH_A.json MATCH_B.json")
    a, b = [json.load(open(path)) for path in sys.argv[1:]]
    for match in (a, b):
        print(f"{match['bot']} vs {match['vs']}: {len(match['scores']):,} deals, %+.3f   95%% CI %+.3f to %+.3f" % mean_and_ci(match["scores"]))
    mean, low, high = difference(a, b)
    print(f"  difference on the same deals: {mean:+.3f}   95% CI {low:+.3f} to {high:+.3f}")
    print(f"  -> {a['bot']} is {'as good as' if low <= 0 <= high else 'better than' if low > 0 else 'worse than'} {b['bot']} against {a['vs']}")


if __name__ == "__main__":
    main()
