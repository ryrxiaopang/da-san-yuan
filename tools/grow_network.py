"""
Make a trained "equalviews" network bigger, without changing how it plays.

    python tools/grow_network.py --start runs/long_18 --blocks 10 --out runs/big_0

A bigger network can tell more tables apart. But the weights of the small one don't fit into another network, so normally a bigger one has to
start all over again. There is a way around that: a block only adds something to what it gets from the block before it (see _EqualBlock in
ml/model.py). So a new block whose last layer is 0 adds nothing, and the bigger network gives exactly the same answers as the small one. From
there the training goes on, and the new blocks learn what they are good for.

It reads the three files that a training run with --calm-network leaves behind, and writes them again with the new blocks:
    runs/big_0.pt           the bot (the average network). It also tells train_ppo.py how big the critic is: --critic runs/big_0.pt
    runs/big_0_last.pt      the network itself, which goes on learning
    runs/big_0_resume.pt    its judge (the critic). It gets as many new blocks: --critic-head runs/big_0_resume.pt
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import EqualViewsNet, load_model             # noqa: E402


def new_blocks(num_planes, size, old, new):
    """The weights of the blocks from number `old` on, for a network that gets `new` blocks. They start like the blocks of any new network, but
    the last layer (conv2) is 0."""
    fresh = EqualViewsNet(num_planes, **dict(size, blocks=new)).state_dict()
    weights = {name: weight for name, weight in fresh.items() if name.startswith("blocks.") and int(name.split(".")[1]) >= old}
    return {name: torch.zeros_like(weight) if ".conv2." in name else weight for name, weight in weights.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="more blocks for a trained network (see the top of this file)")
    ap.add_argument("--start", required=True, help="the trained network without .pt: START.pt, START_last.pt and START_resume.pt")
    ap.add_argument("--blocks", type=int, required=True, help="how many blocks the bigger network has")
    ap.add_argument("--out", required=True, help="the name of the new files, also without .pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    bot = torch.load(args.start + ".pt", map_location="cpu")
    old = bot["size"]["blocks"]
    if bot["model_type"] != "equalviews" or args.blocks <= old:
        ap.error(f"this needs an equalviews network and more than its {old} blocks")
    # All networks get the same new blocks: the bot and the network it is the average of have to fit together
    more, size = new_blocks(bot["num_planes"], bot["size"], old, args.blocks), dict(bot["size"], blocks=args.blocks)
    for part in ("", "_last"):
        saved = torch.load(f"{args.start}{part}.pt", map_location="cpu")
        torch.save(dict(saved, size=size, state_dict={**saved["state_dict"], **more}), f"{args.out}{part}.pt")
    judge = torch.load(args.start + "_resume.pt", map_location="cpu", weights_only=False)
    if judge.get("critic") is None:
        ap.error("the critic of this run didn't learn with all of its weights (--train-critic), so it can't grow")
    torch.save({"value_head": judge["value_head"], **{name: {**judge[name], **more} for name in ("critic", "judge") if judge[name] is not None}},
               args.out + "_resume.pt")
    weights = [sum(weight.numel() for weight in load_model(path + ".pt").parameters()) for path in (args.start, args.out)]
    print(f"{old} blocks -> {args.blocks} blocks, {weights[0]:,} weights -> {weights[1]:,} weights. Saved {args.out}.pt, _last.pt and _resume.pt")


if __name__ == "__main__":
    main()
