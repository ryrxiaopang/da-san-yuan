"""
Give a bot its own sense of danger: turn an "equalviews" network into a "careful" one (CarefulNet in ml/model.py).

    python tools/make_careful.py --bot runs/long_9.pt --judge runs/long_9_resume.pt --care 400 --out runs/careful_0.pt

The bot stays the player. Its reader, that says how dangerous every tile is, is the calm critic from the resume file of a training with
--danger. If the bot is the average of a run (--calm-network), the network itself (NAME_last.pt) becomes OUT_last.pt, so that the
training can go on with both.

    new score of a tile = the player's score + care x (what throwing it costs on average, because somebody might win on it, in chips / 16)

--care: the same for every table at first. The training goes on from there: the player learns when to be more or less careful.
"""

import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import build_model                                                # noqa: E402
from ml.train_ppo import take_weights                                           # noqa: E402


def make_careful(bot, judge, care, out):
    """bot, out: files of networks. judge: the weights of a critic with a DangerHead."""
    checkpoint = torch.load(bot, map_location="cpu")
    if checkpoint.get("model_type") != "equalviews":
        raise ValueError(f'{bot} is a "{checkpoint.get("model_type")}" network, but only "equalviews" ones can get a reader')
    if not any(name.startswith("danger_head.") for name in judge):
        raise ValueError("this critic hasn't learned anything about danger (it needs a training with --danger)")
    heads = {name: checkpoint.get(name, False) for name in ("claim_head", "chow_head")}
    network = build_model("careful", checkpoint["num_planes"], **heads, **checkpoint["size"])
    missing, unexpected = network.load_state_dict(checkpoint["state_dict"], strict=False)
    assert not unexpected and all(name.startswith(("reader.", "care.")) for name in missing), (missing, unexpected)
    take_weights(network.reader, judge)
    torch.nn.init.constant_(network.care.bias, math.log(care))
    torch.save(dict(checkpoint, model_type="careful", value_head=False, state_dict=network.state_dict()), out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bot", required=True)
    ap.add_argument("--judge", required=True, help="the _resume.pt of a training with --danger")
    ap.add_argument("--care", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    saved = torch.load(args.judge, map_location="cpu", weights_only=False)
    judge = saved.get("judge") or saved["critic"]
    make_careful(args.bot, judge, args.care, args.out)
    print(f"{args.bot} can read danger now: {args.out}")
    itself = args.bot.replace(".pt", "_last.pt")
    if os.path.exists(itself):
        make_careful(itself, judge, args.care, args.out.replace(".pt", "_last.pt"))
        print(f"{itself} too: {args.out.replace('.pt', '_last.pt')}")


if __name__ == "__main__":
    main()
