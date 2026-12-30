"""
Teach a network that all views of a table are equal (they are explained in ml/views.py).

    python tools/teach_views.py --init runs/claims_s0.pt --out runs/claims_s0_views.pt --workers 14

A network answers differently when the suits are swapped, the numbers are turned around or the winds get other names, although
such a position is exactly as good as the real one. Here it learns to give the same answer in every view. No chips are
involved: the network is its own teacher.
    1. It plays --hands hands against itself, and every question is kept.
    2. It answers every question in 8 views: every way to turn the suits around, with random orders of the suits, winds and
       dragons. The average of its scores is the answer to copy. What is only chance is different in every view, so most of
       it cancels out.
    3. It learns to give that average when it only sees ONE view, a random one each time.
At the end it answers questions from other hands. How often does it pick the same favourite as the average of 48 views?

    python tools/teach_views.py --new-network --init runs/claims_s0.pt --out runs/claims_s0_equal.pt --hands 100000 --passes 10 --lr 1e-3 --workers 14

--new-network: a fresh network of the type "equalviews" (ml/model.py) learns the answers instead. It can't give different
answers when the suits change, because of how it is built. But it starts from nothing, so it needs more hands.
--same-honours: from now on the network (an "equalviews" one) can't tell different names of winds, dragons and flowers apart either.
More than one --init: the answer to copy is the average of all these networks. The first one plays the hands.
--critic-head: the resume file of the PPO run that made the network. Its critic is copied to OUT_resume.pt, so that the
next PPO run can carry on from OUT.pt with the same critic.
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.tiles import NUM_TILE_TYPES                                        # noqa: E402
from ml.encode import NUM_PLANES                                               # noqa: E402
from ml.model import build_model, load_model                                   # noqa: E402
from ml.packed import unpack_states                                            # noqa: E402
from ml.train_ppo import SHORT_NUMBERS                                          # noqa: E402
from ml.train_reinforce import FIRST_TRAIN_DEAL, SelfPlay                       # noqa: E402
from ml.views import (SUIT_VIEWS, all_suit_views, average_scores, eight_random_views, random_views,      # noqa: E402
                      scores_in_view)


def collect(network, selfplay, deals, temperature, device):
    """The network plays these deals against itself. Returns its questions (one row each)."""
    claims = "network" if getattr(network, "claim_head", None) is not None else None
    chows = "network" if getattr(network, "chow_head", None) is not None else None
    rows, _ = selfplay.play(network, deals, 1, temperature, device, claims=claims, claim_rule=network.claim_rule,
                            chows=chows, chow_rule=network.chow_rule, rule_every=1_000_000)
    return {name: rows[name] for name in ("states", "masks", "tile", "giver") if name in rows}


def ask(function, network, rows, pick, views):
    """function = scores_in_view or average_scores, for the rows at the places `pick`."""
    tile, giver = (rows[name][pick] if name in rows else None for name in ("tile", "giver"))
    return function(network, unpack_states(rows["states"][pick]), rows["masks"][pick], tile, giver, views)


def average_answers(network, rows, many_views=False, rows_at_once=32768):
    """The network's scores for every row, averaged over 8 views (other ones for every part of the rows), or over 48."""
    n, chunk = len(rows["states"]), rows_at_once // (SUIT_VIEWS if many_views else 8)
    with torch.no_grad():
        return torch.cat([ask(average_scores, network, rows, slice(i, i + chunk),
                              all_suit_views() if many_views else eight_random_views()) for i in range(0, n, chunk)])


def sees_all_views_the_same(network):
    return getattr(network, "same_honours", False)


def copy_answers(network, rows, answers, temperature, passes, lr, minibatch, warm_up=200):
    """Learn to give these answers in every single view. The step size rises to lr in the first steps and then shrinks to 0.
    Yields the loss of each pass: how far the network's choices are from the average's (KL divergence, 0 = the same)."""
    n, device = len(answers), answers.device
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(device.type, enabled=getattr(network, "body_type", None) == torch.float16)     # as in ml/train_ppo.py
    steps, total = 0, passes * -(-n // minibatch)
    for _ in range(passes):
        losses = []
        for pick in torch.randperm(n, device=device).split(minibatch):
            steps += 1
            optimizer.param_groups[0]["lr"] = lr * min(steps / min(warm_up, total / 10), 1 - (steps - 1) / total)
            view = torch.zeros_like(pick) if sees_all_views_the_same(network) else random_views(len(pick), device)
            mine = F.log_softmax(ask(scores_in_view, network, rows, pick, view) / temperature, dim=1)
            theirs = F.log_softmax(answers[pick] / temperature, dim=1)
            loss = F.kl_div(mine, theirs, reduction="batchmean", log_target=True)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        yield torch.stack(losses).mean().item()


def same_favourite(network, rows, answers, views=None, chunk=8192):
    """For every row: is the network's favourite also the favourite of these answers? views: a view for every row (None = as
    it is)."""
    n = len(answers)
    views = torch.zeros(n, dtype=torch.long, device=answers.device) if views is None else views
    with torch.no_grad():
        same = [ask(scores_in_view, network, rows, slice(i, i + chunk), views[i:i + chunk]).argmax(dim=1)
                == answers[i:i + chunk].argmax(dim=1) for i in range(0, n, chunk)]
    return torch.cat(same).float()


def fast_numbers(network, device):
    """For thousands of questions at a time, a graphics card is much faster with 16-bit numbers (--short-numbers in PPO)."""
    if device == "cuda" and hasattr(network, "body_type"):
        network.body_type = SHORT_NUMBERS
        network.to(memory_format=torch.channels_last)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Teach a network that all 48 views of a table are equal (see the top of this file)")
    ap.add_argument("--init", nargs="+", required=True, help="the network that has to learn it")
    ap.add_argument("--new-network", action="store_true", help='a fresh "equalviews" network learns the answers of --init')
    ap.add_argument("--same-honours", action="store_true", help='the "equalviews" network gets same_honours=True (ml/model.py)')
    ap.add_argument("--channels", type=int, default=128, help="size of the new network")
    ap.add_argument("--blocks", type=int, default=6, help="size of the new network")
    ap.add_argument("--out", required=True)
    ap.add_argument("--critic-head", help="resume file of the PPO run that made --init: its critic is copied to OUT_resume.pt")
    ap.add_argument("--hands", type=int, default=20_000)
    ap.add_argument("--test-hands", type=int, default=1_000)
    ap.add_argument("--temperature", type=float, default=8.0, help="as in ml/train_ppo.py: how often it tries other moves while it "
                    "plays, and which differences between scores count when it copies")
    ap.add_argument("--passes", type=int, default=8, help="how often it goes through all questions")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0, help="which walls it plays (another part of the walls of this seed than PPO uses)")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    teachers = [load_model(path, device) for path in args.init]
    network, checkpoint = teachers[0], torch.load(args.init[0], map_location="cpu")
    network.value_head = None
    selfplay = SelfPlay(args.workers)
    first = FIRST_TRAIN_DEAL + args.seed * 10_000_000 + 5_000_000
    try:
        rows = collect(network, selfplay, range(first, first + args.hands), args.temperature, device)
        test = collect(network, selfplay, range(first + args.hands, first + args.hands + args.test_hands), args.temperature, device)
    finally:
        selfplay.close()
    print(f"{args.hands:,} hands with {len(rows['states']):,} questions  ({time.time() - start:.0f}s)", flush=True)

    for teacher in teachers:
        fast_numbers(teacher, device)
    answers = sum(average_answers(teacher, rows) for teacher in teachers) / len(teachers)
    test_answers = sum(average_answers(teacher, test, many_views=True) for teacher in teachers) / len(teachers)
    print(f"answered all of them in 8 views  ({time.time() - start:.0f}s)", flush=True)
    views = random_views(len(test_answers), device)
    claim = test["masks"][:, NUM_TILE_TYPES:].any(dim=1)

    def report(when):
        same = same_favourite(network, test, test_answers)
        print(f"{when}: same favourite as the average of 48 views in {same.mean():.1%} of the questions from other hands "
              f"(discards {same[~claim].mean():.1%}, pongs and kongs {same[claim].mean():.1%}), and in a random view in "
              f"{same_favourite(network, test, test_answers, views).mean():.1%}  ({time.time() - start:.0f}s)", flush=True)

    report("before")
    if args.new_network or args.same_honours:
        size = {"channels": args.channels, "blocks": args.blocks} if args.new_network else checkpoint["size"]
        size = dict(size, same_honours=args.same_honours)
        old, network = network, build_model("equalviews", NUM_PLANES, claim_head=checkpoint.get("claim_head", False),
                                            chow_head=checkpoint.get("chow_head", False), **size).to(device).eval()
        if not args.new_network:
            network.load_state_dict(old.state_dict())          # the same weights, but it sees the honours in their normal order
        fast_numbers(network, device)
        checkpoint = dict(checkpoint, model_type="equalviews", size=size, dropout=0.0)
        report("the network that learns, before")
    for number, loss in enumerate(copy_answers(network, rows, answers, args.temperature, args.passes, args.lr, args.minibatch), 1):
        print(f"  pass {number:2d}: distance {loss:.4f}  ({time.time() - start:.0f}s)", flush=True)
    report("after")

    torch.save(dict(checkpoint, state_dict=network.state_dict(), value_head=False, equal_views=vars(args)), args.out)
    if args.critic_head:
        head = torch.load(args.critic_head, map_location="cpu", weights_only=False)["value_head"]
        torch.save({"value_head": head}, args.out.replace(".pt", "_resume.pt"))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
