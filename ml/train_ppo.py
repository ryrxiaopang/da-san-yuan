"""
PPO (proximal policy optimization): REINFORCE plus safety limits, so every batch of
hands can be learned from several times instead of once.

    python ml/train_ppo.py --init bc_model.pt --iterations 300 --workers 14 --check-every 100 --out runs/ppo.pt

Read ml/train_reinforce.py first: the self-play, the fixed rules for wins/kongs/pongs, the
temperature, the same-deal baseline and the KL rope to the clone are the same and are imported
from there. What PPO changes is only the LEARN step:

    REINFORCE  one small step per batch, then the batch is thrown away.
    PPO        cuts the batch into mini-batches and goes through it --epochs times, so
               it takes many steps per batch.

Why that needs a limit: the batch shows how the OLD network plays. After a few steps the
network has changed, and the old hands say less and less about it. PPO therefore looks at
    ratio = new probability of the discard / old probability of the discard
and stops rewarding a change once the ratio leaves 1 - clip .. 1 + clip (0.8 to 1.2). If a
discard was good, making it 20% more likely is worth something; making it 5 times more
likely on the evidence of the same few hands is not. A second brake: if the network has moved too
far from the old one on average (--target-kl), the rest of the epochs are skipped.

Advantages (--baseline), "how much better than expected did it go?":
    deal    chips - average chips of the same seat in the other plays of the same deal
            (unbiased, removes the luck of the deal; see train_reinforce.py)
    critic  GAE (generalized advantage estimation). The value head guesses the chips at every
            discard. A discard gets credit for how the guess changed right after it, plus
            a shrinking share (--gae-lambda per step) of the later changes.
            lambda 1 = final chips - guess (noisy, but not fooled by a bad critic),
            lambda 0 = only the next change (calm, but only as good as the critic).

The critic is a network of its own. Only its value head learns during the training, the rest (its body) stays as it
is in the file --critic. With --train-critic 0.25 the whole critic learns, from a random quarter of every batch. So it can
also learn to see things in the hand that its body never had to look for. A new critic has to learn before the player
can learn from it: with --only-critic the network just plays, and only the critic learns. The next run takes this critic
with --critic-head runs/NAME_resume.pt.

A clearer lesson. How the critic's guess changes between two questions to the same seat is mostly luck: which tile it draws, and
what the others do. With --critic-after 0.5 the critic also learns to judge the table right after an answer, before anything else
happens. The change up to that point is the work of the answer alone.
    --luck 0.25     the rest of the change only counts for a quarter. (It is right on average, so leaving out a part of it makes
                    the lesson less noisy. How much is best depends on how good the critic is. tools/compare_baselines.py shows it.)
    --every-answer  the critic looks at the table after every answer that the network gives at least once in 100 times, not only after
                    the one that was played. So the network also learns about moves that it didn't try this time.
    --critic-lambda 0.8     the critic learns from its own guess at the next questions and less from the chips at the end (the same
                    idea as --gae-lambda). That is much less noisy.
    --critic-results        the critic guesses how likely each result of the hand is (win 4 chips, pay 8 chips, ...) instead of only the
                    average. Its guess is then the average of those. That way a few very big hands don't pull it about so much.
    --calm-critic 0.9       a second, calm copy of the critic judges the answers. After every round its weights move a tenth of the way
                    towards the critic that learns. So the random jumps of single lessons cancel out.

Danger (--danger). A big part of the randomness in the lessons about discards comes from one question: does somebody win on the tile that
I throw? Only 1 throw in 75 is hit, and whether it is, depends on tiles that the bot can't see. So it takes very many hands to find out that
way which tiles are dangerous. But after a hand we can turn over everybody's tiles, and see for EVERY tile in the bot's hand whether
somebody would have won on it, and with how many tai. With this option the critic learns to guess that (DangerHead in ml/model.py), from
about ten tiles per throw instead of one. Then its guess takes the place of the luck: for the lesson it doesn't matter any more whether the
thrown tile was hit. Instead every tile in the hand counts with its guessed danger, times how likely the network was to throw it.
Nobody gets to see hidden tiles while playing, the critic doesn't either: it guesses the danger from what its seat can see. The opened hands
are only used to check its guesses afterwards, just like the chips.

A calm bot. Every lesson moves the network a bit in the right direction and a bit in a random one, because of the luck in its hands. Over
many rounds the random moves partly cancel out. --calm-network 0.97 uses that: the bot that is saved is the average of the network over the
rounds so far, and the last 33 rounds or so count most (in every round the average keeps 97%). The network that learns goes on as
usual. It is saved too, as NAME_last.pt. To train on: --init NAME_last.pt --calm-start NAME.pt, so that both go on where they were.

Pongs and kongs: if the starting network has a claim head (made by tools/make_claim_clone.py), it is
also asked "pass, pong or kong?" (ml/decisions.py), and those answers are learned in exactly the
same way as the discards: same clip, same rope, same advantages. Without a claim head pongs and kongs
follow a fixed rule, as before. The log compares its answers with that rule's.
Chows: the same again, if the starting network also has a chow head (tools/make_claim_clone.py --chow).
Without one they follow the fixed rule in the network's file ("never", or BalancedChowBot's rule).

--play-ahead saves time: the processor already plays the next hands while the graphics card still learns from the last ones. For
that, the lesson is cut into small pieces. The functions with "yield" in them work like that: they stop there, and go on when
somebody asks for the next piece. SelfPlay.play() asks for one whenever it has sent answers to the players. The price: the
next hands are played by the network from before this lesson, so they are always one lesson behind. The ratio above takes that
into account, because it compares with the network that really played.

Power cuts: every --resume-every iterations the whole training state (network, critic, both
optimizers, which deals come next, random numbers) is saved to runs/NAME_resume.pt. Run the same
command again with --resume and it carries on from there.
"""

import argparse
import copy
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.tiles import NUM_TILE_TYPES                    # noqa: E402
from ml.decisions import FIRST_CHOW, PASS_CHOICE, PONG_CHOICE      # noqa: E402
from ml.model import PRICES, RESULTS, VALUE_SCALE, load_model, parts      # noqa: E402
from ml.packed import unpack_states                        # noqa: E402
from ml.train_reinforce import (FIRST_CHECK_DEAL, FIRST_TRAIN_DEAL, SelfPlay,  # noqa: E402
                                choice_scores, critic_values, same_deal_baseline)
from tools.evaluate import evaluate                        # noqa: E402

# The 16-bit numbers of --short-numbers. There are two kinds. bfloat16 is easier to use, but it rounds ten times more
# coarsely, and that showed in the lessons. float16 is as fast and gives nearly the same lessons as 32-bit numbers.
SHORT_NUMBERS = torch.float16
# The log compares the network's pongs, kongs and chows with the fixed rule's. Working out the rule's answers takes a fifth of
# the playing time, so only every ninth hand has them. (Not every eighth: half of 14 workers would get all of those.)
RULE_EVERY = 9
# With --play-ahead: the graphics card learns from this many rows in one go (about 0.02 seconds). In that time it can't
# answer the players' questions. Much smaller pieces would cost more time to start than they take.
PIECE = 2048
LAST_DISCARD = 40                                          # the line of the input grid with the last tile thrown (ml/encode.py)


def right_after(states, answers, tiles=None, givers=None):
    """The tables right after these answers, before anybody draws or throws another tile. states: unpacked grids, [N, 49, 34]
    (they are changed). Three kinds of answers: a tile is thrown, a pass on somebody else's tile, or a pong. tiles and givers
    are only needed for the last two: which tile was on offer, and who threw it."""
    everyone = torch.arange(len(answers), device=answers.device)

    def move(tile, who, first_line, copies):
        """copies more (or fewer, if negative) of this tile in the 4 lines "have >=1, >=2, >=3, 4 copies" that start at first_line."""
        lines = first_line[:, None] + torch.arange(4, device=answers.device) if torch.is_tensor(first_line) else (
            first_line + torch.arange(4, device=answers.device).expand(len(who), 4))
        there = states[who[:, None], lines, tile[:, None]].sum(dim=1, keepdim=True) + copies
        states[who[:, None], lines, tile[:, None]] = (there >= torch.arange(1, 5, device=answers.device)).to(states.dtype)

    thrown = everyone[answers < NUM_TILE_TYPES]
    if len(thrown):
        tile = answers[thrown]
        move(tile, thrown, 0, -1)                              # out of my hand
        move(tile, thrown, 4, +1)                              # onto my pile
        states[thrown, LAST_DISCARD] = 0
        states[thrown, LAST_DISCARD, tile] = 1
    # After a pass nothing has moved, but the tile isn't on offer any more. The empty line tells the critic that.
    states[everyone[answers == PASS_CHOICE], LAST_DISCARD] = 0
    ponged = everyone[answers == PONG_CHOICE]
    if len(ponged):
        tile = tiles[ponged]
        move(tile, ponged, 0, -2)
        move(tile, ponged, 20, +3)                             # my open sets
        move(tile, ponged, 4 + 4 * givers[ponged], -1)         # it leaves the pile of the player who threw it
    return states


def shows_after(rows, answers=None):
    """True where right_after() can show the table: after a thrown tile, a pass on somebody else's tile, and a pong. (Not after a
    kong: there comes a new tile at once. And after "no kong" on my own turn the next question shows exactly the same table.)"""
    answers = rows["actions"] if answers is None else answers
    known = answers < NUM_TILE_TYPES
    if "giver" in rows:
        known = known | (((answers == PASS_CHOICE) | (answers == PONG_CHOICE)) & (rows["giver"] != 0))
    return known


def critic_guess(critic, rows, later=None):
    """The critic's guess (chips / VALUE_SCALE) for some rows. later: True for the rows where it gets to see the table right
    after the answer, instead of before."""
    states = unpack_states(rows["states"])
    if later is not None:
        some = some_rows(rows, later)
        states[later] = right_after(states[later], some["actions"], some.get("tile"), some.get("giver"))
    return critic.forward_with_value(states, rows["masks"][:, :NUM_TILE_TYPES])[1]


def after_values(critic, rows, chunk=32768):
    """Its guess right after every answer. Not a number (nan) where shows_after() says no."""
    result = torch.full((len(rows["actions"]),), float("nan"), device=rows["actions"].device)
    with torch.no_grad():
        for pick in shows_after(rows).nonzero()[:, 0].split(chunk):
            result[pick] = critic_guess(critic, some_rows(rows, pick), torch.ones_like(pick, dtype=torch.bool))
    return result


def judge_every_answer(critic, rows, values, after, advantage, log_probs, at_least=0.01, chunk=32768):
    """The critic looks at the table after EVERY answer that the network gives at least once in 100 times (at_least), not only after the
    one that was played. Returns a table [N, choices] with one advantage for each of them, times how likely the answer is. The rows of
    this table are used like N single advantages: clipped_objective() for every choice, added up.
    What happened after the answer that was played (the rest of its `advantage`) still counts for that one only. The same goes for
    the few rows where one of the answers is a kong: right_after() can't show those tables."""
    probs, chosen = log_probs.exp(), rows["actions"][:, None]
    worth = (probs >= at_least) & rows["masks"]
    shown = torch.ones_like(worth)
    if "giver" in rows:
        shown[:, PASS_CHOICE:] = False
        shown[:, [PASS_CHOICE, PONG_CHOICE]] = (rows["giver"] != 0)[:, None]
    judged = ~(worth & ~shown).any(dim=1) & after.isfinite()
    row, answer = (worth & judged[:, None]).nonzero(as_tuple=True)
    guess = torch.zeros_like(probs)
    if len(row):
        guess[row, answer] = torch.cat([after_values(critic, dict(some_rows(rows, r), actions=a), chunk)
                                        for r, a in zip(row.split(chunk), answer.split(chunk))])
    weight = probs * worth
    usual = (weight * guess).sum(dim=1, keepdim=True) / weight.sum(dim=1, keepdim=True)        # what this player gets on average
    table = weight * (guess - usual) * judged[:, None]
    rest = torch.where(judged, advantage - (after - values), advantage)
    return table.scatter_add(1, chosen, rest[:, None])


def was_hit(rows):
    """True where somebody won on the tile that was thrown. (Needs the column "dangers", see SelfPlay.play.)"""
    thrown = rows["actions"] < NUM_TILE_TYPES
    return thrown & (rows["dangers"].gather(1, (rows["actions"] * thrown)[:, None])[:, 0] > 0)


def danger_guess(critic, rows):
    """What a critic with a DangerHead expects for every tile, right after critic_guess() for the same rows: [N, 2, 34]. First what it
    costs on average to throw it, because somebody might win on it (in chips / VALUE_SCALE, so below 0). Then how likely that is."""
    chances = torch.softmax(critic.danger_head.scores, dim=2)[:, :, 1:]                        # with 1, 2, 3, 4, 5 tai
    chances = chances * rows["masks"][:, :NUM_TILE_TYPES, None]                                # only tiles that could be thrown
    return torch.stack([chances @ torch.tensor(PRICES[1:], device=chances.device), chances.sum(dim=2)], dim=1)


def danger_table(danger, values, log_probs):
    """The lesson about danger: a table [N, 34] that says for every tile how much worse than the critic's guess for the whole hand it is to
    throw it because of its danger, times how likely the network was to throw it. (Its rows are used like in judge_every_answer.)"""
    return log_probs[:, :NUM_TILE_TYPES].exp() * (danger[:, 0] - danger[:, 1] * values[:, None])


def danger_lesson(critic, rows, later=None):
    """How far off the critic's guesses about the danger were, right after critic_guess() for the same rows: cross-entropy (the usual score
    for guessed chances) for every tile that could have been thrown, added up. later: as in critic_guess(). Those rows don't count."""
    asked = rows["masks"][:, :NUM_TILE_TYPES] if later is None else rows["masks"][:, :NUM_TILE_TYPES] & ~later[:, None]
    return F.cross_entropy(critic.danger_head.scores[asked], rows["dangers"][asked].long(), reduction="sum")


def gae(rows, values, returns, lam, after=None, luck=1.0, hit=None, danger=None):
    """Advantage of every discard from the critic's guesses (see the top of this file).
    values and returns are per discard, in chips / VALUE_SCALE. (Answers to pong/kong questions are
    rows like any other: the critic also guesses the chips at that moment.)
    after: its guesses right after every answer (after_values). Then a change of the guess has two parts: what the answer did,
        and what happened until this seat's next question. The second part is mostly luck, and only a share `luck` of it counts.
    hit, danger: only with --danger. hit = True where somebody won on the thrown tile. danger = the average danger of all tiles that
        the network might have thrown (the sums of the rows of danger_table). It takes the place of the hit. Which of the tiles are the
        dangerous ones, that is what danger_table() adds to the lesson."""
    # Put the discards of one seat in one game next to each other, in playing order
    # (the rows of a game were recorded in playing order, and a stable sort keeps that).
    seat_of_game = rows["game"] * 4 + rows["seat"]
    order = torch.argsort(seat_of_game, stable=True)
    who, guess = seat_of_game[order].tolist(), values[order].tolist()
    result = returns[order].tolist()
    advantage = [0.0] * len(who)
    between = guess if after is None else after[order].tolist()
    hit, danger = (len(who) * [0] if column is None else column[order].tolist() for column in (hit, danger))
    for i in reversed(range(len(who))):
        later = i + 1 < len(who) and who[i + 1] == who[i]   # does this seat discard again later?
        coming = guess[i + 1] if later else result[i]       # if not: compare with the real chips
        known = after is not None and between[i] == between[i]                                  # (nan is not equal to itself)
        if hit[i]:                                          # what would have happened without the hit? Only the guesses can tell
            coming = between[i] if known else guess[i]
        middle = between[i] if known else coming
        change = middle - guess[i] + luck * (coming - middle) + danger[i]
        advantage[i] = change + lam * advantage[i + 1] if later else change
    out = torch.empty_like(values)
    out[order] = torch.tensor(advantage, dtype=values.dtype, device=values.device)
    return out


def advantages(rows, values, returns, discard_lambda, claim_lambda, chow_lambda, *more, **options):
    """GAE with a lambda of its own for the discards, the pong/kong questions and the chow questions."""
    result = gae(rows, values, returns, discard_lambda, *more, **options)
    if "tile" in rows:
        chow = chow_questions(rows)
        for ask, lam in ((claim_questions(rows) & ~chow, claim_lambda), (chow, chow_lambda)):
            if lam != discard_lambda and ask.any():
                result = torch.where(ask, gae(rows, values, returns, lam, *more, **options), result)
    return result


def scale_advantage(advantage, normalize=False, cap=0.0):
    """Optional clean-up of a batch of advantages before learning from them.
    normalize: shift and scale to average 0 and spread (standard deviation) 1, so that --kl-weight and
               --entropy-weight mean the same whether this batch had big or small hands.
    cap:       pull advantages beyond this many standard deviations back to that limit, so that a few
               very big hands (or very unlucky ones) can't decide the whole lesson. 0 = off."""
    mean, spread = advantage.mean(), advantage.std().clamp(min=1e-6)
    if cap:
        advantage = advantage.clamp(mean - cap * spread, mean + cap * spread)
    if normalize:
        advantage = (advantage - advantage.mean()) / advantage.std().clamp(min=1e-6)
    return advantage


def clipped_objective(new_log_prob, old_log_prob, advantage, clip):
    """PPO's score per discard (higher = better). Taking the smaller of the two means a change
    beyond the clip range earns nothing extra, but undoing a bad change always counts."""
    ratio = (new_log_prob - old_log_prob).exp()
    return torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def claim_questions(rows):
    """True for the rows with a question about a pong, a kong or a chow. (The other rows are discards: nobody can pass there.)"""
    return rows["masks"][:, PASS_CHOICE]


def chow_questions(rows):
    """True for the rows where a chow was possible (it may have been a possible pong too)."""
    return rows["masks"][:, FIRST_CHOW:].any(dim=1)


def share(yes_or_no):
    """How often it is True, from 0 to 1 (0 if there is nothing to count)."""
    return yes_or_no.float().mean().item() if len(yes_or_no) else 0.0


def some_rows(rows, pick):
    """The rows at the places in `pick` (a slice or a list of row numbers)."""
    return {name: column[pick] for name, column in rows.items()}


def whole(steps):
    """Runs a function that works in pieces (one with "yield" in it) to its end, and returns its result."""
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def in_pieces(work, count, size):
    """Calls work(slice) for `size` rows at a time until all `count` rows are done, with a stop (yield) after each
    piece. Returns the results put together."""
    done = []
    for start in range(0, count, size):
        done.append(work(slice(start, start + size)))
        yield
    return torch.cat(done)


def log_prob_steps(network, rows, temperature, size=32768):
    """Log probability of every choice for every row, without learning, in pieces of `size` rows."""
    def look(part):
        with torch.no_grad():
            return F.log_softmax(choice_scores(network, some_rows(rows, part)) / temperature, dim=1)
    return in_pieces(look, len(rows["actions"]), size)


def all_log_probs(network, rows, temperature):
    """The same in one go."""
    return whole(log_prob_steps(network, rows, temperature))


def ppo_steps(model, clone, optimizer, rows, advantage, temperature, epochs=3, minibatch=8192, clip=0.2, target_kl=0.01,
              kl_weight=0.02, entropy_weight=0.0, sample=8192, old=None, useful=None, piece=None):
    """Learn from one batch of hands, in pieces. Returns numbers for the log. They come from a sample of the rows, spread
    evenly over the batch: measuring all of them would take longer than learning from them.
    advantage: one number per row, for the answer that was played. Or a table [N, choices] with one for every answer
        (judge_every_answer).
    old: the logarithm of how likely each answer was when it was played (with a table: of every answer). If it isn't given, it is
        worked out here.
    useful: True for the rows to learn from, False for those to skip (default: learn from all).
    piece: how many rows to learn from at most before the next stop (default: a whole minibatch). It makes no difference
        for the lesson: the network only moves when the gradients of the whole minibatch are added up."""
    n = len(rows["actions"])
    chosen, every_answer = rows["actions"][:, None], advantage.dim() == 2
    look = 4 * piece if piece else 32768                      # only looking is faster than learning, so bigger pieces
    if old is None:
        old = yield from log_prob_steps(model, rows, temperature, look)
        old = old if every_answer else old.gather(1, chosen)[:, 0]
    some = torch.arange(0, n, max(1, n // sample), device=old.device)
    some_of = some_rows(rows, some)
    old_all = yield from log_prob_steps(model, some_of, temperature, look)              # before the lesson
    clone_all = yield from log_prob_steps(clone, rows if kl_weight else some_of, temperature, look)   # the rope needs every row
    # float16 can't hold very small numbers. So the loss is made bigger for the way back, and the result smaller again.
    # If a number gets too big that way, the scaler leaves this step out and makes the loss less big from then on.
    short = getattr(model, "body_type", None) == torch.float16
    scaler = torch.amp.GradScaler(old.device.type, init_scale=4096, enabled=short)
    steps, grad, left_out = 0, 0.0, 0
    for epoch in range(1, epochs + 1):
        for pick in torch.randperm(n, device=old.device).split(minibatch):
            count = len(pick)
            if useful is not None:
                pick = pick[useful[pick]]
            optimizer.zero_grad()
            for part in pick.split(piece or minibatch):
                log_probs = F.log_softmax(choice_scores(model, some_rows(rows, part)) / temperature, dim=1)
                if every_answer:
                    judged = advantage[part] != 0              # (0 for answers that are forbidden or too unlikely)
                    gain = clipped_objective(log_probs[judged], old[part][judged], advantage[part][judged], clip)
                else:
                    gain = clipped_objective(log_probs.gather(1, chosen[part])[:, 0], old[part], advantage[part], clip)
                loss = -gain.sum() / count
                if kl_weight:
                    loss = loss + kl_weight * (log_probs.exp() * (log_probs - clone_all[part])).sum() / count
                if entropy_weight:
                    loss = loss + entropy_weight * (log_probs.exp() * log_probs).sum() / count
                scaler.scale(loss).backward()
                yield                                         # the graphics card is still busy with this: a good moment to stop
            scaler.unscale_(optimizer)
            size = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)             # size before clipping
            too_big = ~size.isfinite()
            grad, left_out = grad + size.masked_fill(too_big, 0), left_out + too_big.int()
            scaler.step(optimizer)
            scaler.update()
            steps += 1
        # How far has the lesson moved it? Too far = stop using this batch.
        now = yield from log_prob_steps(model, some_of, temperature, look)
        kl_old = (old_all.exp() * (old_all - now)).sum(1).mean().item()
        if kl_old > target_kl:
            break
    if kl_weight:
        clone_all = clone_all[some]
    played = old.gather(1, chosen)[:, 0] if every_answer else old
    ratio = (now.gather(1, chosen[some])[:, 0] - played[some]).exp()
    kl, unsure = (now.exp() * (now - clone_all)).sum(1), -(now.exp() * now).sum(1)
    changed = (now.argmax(1) != clone_all.argmax(1)).float()
    stats = {"epochs": epoch, "steps": steps, "left_out": int(left_out), "kl_old": kl_old, "grad": float(grad) / steps,
             "clipped": ((ratio - 1).abs() > clip).float().mean().item(),
             "kl": kl.mean().item(), "entropy": unsure.mean().item(), "changed": changed.mean().item()}
    def about(ask):
        """The same numbers for some of the questions only. "takes" = how often it doesn't pass."""
        favourite, rule = now[ask].argmax(1), some_of["rule"][ask]
        known = rule >= 0                                      # only some hands have the rule's answers (RULE_EVERY)
        return {"claims": ask.float().mean().item(), "claims_kl": kl[ask].mean().item(),
                "claims_entropy": unsure[ask].mean().item(), "claims_changed": changed[ask].mean().item(),
                "claims_moved": (old_all.exp() * (old_all - now)).sum(1)[ask].mean().item(),
                "takes": share(favourite != PASS_CHOICE), "rule_takes": share(rule[known] != PASS_CHOICE),
                "unlike_rule": share((favourite != rule)[known])}

    if "tile" in rows:
        chow = chow_questions(some_of)
        pong = claim_questions(some_of) & ~chow
        if pong.any():
            stats.update(about(pong))
        if chow.any():
            stats["chow"] = about(chow)
    return stats


def ppo_update(*args, **options):
    """The whole lesson of ppo_steps in one go."""
    return whole(ppo_steps(*args, **options))


def in_words(numbers):
    """The numbers of one round for the log."""
    first, lines = [], []
    if "steps" in numbers:                                     # the network has learned (not only the critic)
        first.append(f"steps {numbers['steps']:3d}  moved {numbers['kl_old']:.5f}  clipped {numbers['clipped']:.2%}  "
                     f"entropy {numbers['entropy']:.3f}  KL to clone {numbers['kl']:.4f}  "
                     f"favourite changed {numbers['changed']:.2%}")
    if "critic_explains" in numbers:
        first.append(f"critic explains {numbers['critic_explains']:.2%}")
    if "sees_danger" in numbers:
        first.append(f"sees danger {numbers['sees_danger']:.2%}")
    for kind, s in (("pong/kong", numbers), ("chow", numbers.get("chow", {}))):
        if "takes" in s:
            lines.append(f"           {kind} questions: {s['claims']:.1%} of the rows  "
                         f"takes {s['takes']:.1%} (the rule {s['rule_takes']:.1%})  "
                         f"unlike the rule {s['unlike_rule']:.1%}  KL to clone {s['claims_kl']:.4f}  "
                         f"entropy {s['claims_entropy']:.3f}")
    return "\n".join(["  ".join(first)] + lines)


def critic_summaries(critic, rows):
    """What the value head gets to see for every row: the frozen body's summary of the table. The body never
    changes, so it only has to look once: the guesses and the lesson below both use these summaries."""
    seen = []
    hook = critic.value_head.register_forward_pre_hook(lambda head, inputs: seen.append(inputs[0]))
    critic_values(critic, rows)
    hook.remove()
    return torch.cat(seen)


def train_value_head(head, optimizer, summaries, returns, minibatch=8192):
    """The same lesson as train_critic, but from ready-made summaries (much faster)."""
    for pick in torch.randperm(len(returns), device=returns.device).split(minibatch):
        optimizer.zero_grad()
        F.mse_loss(head(summaries[pick])[:, 0], returns[pick]).backward()
        optimizer.step()


def results_guess(critic, rows, chunk=32768):
    """How likely a critic with a ResultsHead finds each of the 17 RESULTS, for every row: [N, 17]."""
    guesses = []
    for start in range(0, len(rows["actions"]), chunk):
        with torch.no_grad():
            critic_guess(critic, some_rows(rows, slice(start, start + chunk)))
        guesses.append(torch.softmax(critic.value_head.scores, dim=1))
    return torch.cat(guesses)


def results_target(rows, guesses, returns, lam):
    """What a critic with a ResultsHead learns from: how likely each of the 17 RESULTS is, for every row. With lam 1 that is simply what
    happened. With a smaller lam it is a mix of that and the critic's own guesses at the later questions to the same seat: the next
    one counts for 1 - lam, the one after that for (1 - lam) * lam, and so on. (On average that is values + gae(..., lam).)"""
    device = returns.device
    seat_of_game = rows["game"] * 4 + rows["seat"]
    order = torch.argsort(seat_of_game, stable=True)           # as in gae(): the questions to one seat next to each other
    who, place = seat_of_game[order], torch.arange(len(order), device=device)
    last = torch.ones_like(who, dtype=torch.bool)
    last[:-1] = who[1:] != who[:-1]
    left = place[last][last.long().cumsum(0) - last.long()] - place          # how many more questions this seat gets
    worth = torch.tensor(RESULTS, device=device) / VALUE_SCALE
    target = F.one_hot((returns[order][:, None] - worth).abs().argmin(dim=1), len(RESULTS)).to(guesses.dtype)
    guesses = guesses[order]
    if lam < 1:
        for number in range(1, int(left.max()) + 1):           # backwards through the hand, all seats at the same time
            here = (left == number).nonzero()[:, 0]
            target[here] = (1 - lam) * guesses[here + 1] + lam * target[here + 1]
    out = torch.empty_like(target)
    out[order] = target
    return out


def critic_steps(critic, optimizer, rows, returns, minibatch=8192, share=1.0, piece=None, after=0.0):
    """One pass over the batch, or over a random share of its rows, in pieces (as in ppo_steps). The optimizer has the
    weights that learn: only the value head, or the whole critic.
    returns: what it should have guessed for every row, or for a ResultsHead how likely each result is (results_target).
    after: for this share of the rows it looks at the table right after the answer (where that can be shown)."""
    scaler = torch.amp.GradScaler(returns.device.type, init_scale=4096,                   # as in ppo_update
                                  enabled=getattr(critic, "body_type", None) == torch.float16)
    order = torch.randperm(len(returns), device=returns.device)
    for pick in order[:max(1, round(share * len(order)))].split(minibatch):
        optimizer.zero_grad()
        for part in pick.split(piece or minibatch):
            some = some_rows(rows, part)
            later = shows_after(some) & (torch.rand(len(part), device=part.device) < after) if after else None
            if after and "dangers" in some:                    # after a hit there is no next table. The danger head knows about hits
                later = later & ~was_hit(some)
            value = critic_guess(critic, some, later)
            if returns.dim() == 2:
                wrong = -(returns[part] * F.log_softmax(critic.value_head.scores, dim=1)).sum()
            else:
                wrong = F.mse_loss(value, returns[part], reduction="sum")
            if "dangers" in some:
                wrong = wrong + danger_lesson(critic, some, later)
            scaler.scale(wrong / len(pick)).backward()
            yield
        scaler.step(optimizer)
        scaler.update()


def train_critic(*args, **options):
    """The whole lesson of critic_steps in one go."""
    whole(critic_steps(*args, **options))


def explained(values, returns):
    """How much of the differences between the hands the critic saw coming. 0 = no better than always guessing the average,
    1 = it knew every result. Mahjong is mostly luck, so even a good critic only gets to about 0.1."""
    return (1 - F.mse_loss(values, returns) / returns.var().clamp(min=1e-6)).item()       # (0 if every hand is a draw)


def sees_danger(danger, rows):
    """How much of the differences in danger between the tiles in the hands the critic saw coming (like explained(), for danger_guess)."""
    asked = rows["masks"][:, :NUM_TILE_TYPES]
    return explained(danger[:, 0][asked], torch.tensor(PRICES, device=danger.device)[rows["dangers"][asked].long()])


def move_towards(calm, learning, share):
    """The calm copy of a network keeps this share of its own weights, and takes the rest from the one that learns."""
    with torch.no_grad():
        for old, new in zip(calm.parameters(), learning.parameters()):
            old.lerp_(new, 1 - share)


def take_weights(critic, saved):
    """All weights from a file, without the heads that this critic doesn't have. Only these may be missing in the file: a danger head (if it
    is older than --danger: then the head starts fresh) and another kind of value head."""
    mine = set(critic.state_dict())
    missing, unexpected = critic.load_state_dict({name: weight for name, weight in saved.items() if name in mine
                                                  or not name.startswith(("danger_head.", "claim_head.", "chow_head."))}, strict=False)
    assert not unexpected and all(name.startswith(("danger_head.", "value_head.")) for name in missing), (missing, unexpected)


def take_critic(critic, saved):
    """Go on with the critic from a resume file: its value head, and its body too if the whole critic was learning. A new kind of
    value head (--critic-results) can't go on from an old one: then only the body is taken, and the head starts fresh."""
    same_kind = set(saved["value_head"]) == set(critic.value_head.state_dict())
    if same_kind:
        critic.value_head.load_state_dict(saved["value_head"])
    if saved.get("critic") is not None:
        take_weights(critic, {name: weight for name, weight in saved["critic"].items() if same_kind or not name.startswith("value_head.")})
    elif not same_kind:
        raise ValueError("this critic has another kind of value head, and the file has no body to go on from")


def choose_seats(game_count, opponents, share, rng):
    """Which games get opponent bots, and where. In a share of the games the network keeps 2
    random seats and the other 2 go to random bots from `opponents`; the rest is plain self-play.
    Returns {game number: 4 seat names} for the games with bots."""
    seats = {}
    for number in range(game_count):
        if opponents and rng.random() < share:
            names = ["net", "net"] + [rng.choice(opponents) for _ in range(2)]
            rng.shuffle(names)
            seats[number] = tuple(names)
    return seats


def save_resume(path, state):
    """Write to a temporary file first, then swap it in: a power cut while writing can't
    leave a half-written resume file behind."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="PPO self-play training (see the top of this file)")
    ap.add_argument("--init", default="bc_model.pt", help="network to start from; also the anchor of the KL rope")
    ap.add_argument("--critic", help="network whose frozen body + value head is the critic (default: --init). "
                    "Needed when --init has no value head, e.g. when carrying on from an earlier PPO bot")
    ap.add_argument("--critic-head", help="resume file of an earlier PPO run: start from the value head it trained (and from "
                    "the rest of its critic, if that was learning too)")
    ap.add_argument("--train-critic", type=float, default=0.0, metavar="SHARE",
                    help="the whole critic learns, from this share of every batch (0.25 = a random quarter of the rows). "
                    "Default 0: only its value head learns, from all rows")
    ap.add_argument("--critic-lr", type=float, default=1e-4, help="learning rate of the critic")
    ap.add_argument("--critic-lambda", type=float, default=1.0, help="1 (default): the critic learns from the chips at the end. "
                    "Lower: more and more from its own guesses at the next questions. That is less noisy")
    ap.add_argument("--critic-results", action="store_true", help="the critic guesses how likely each result is, not only the average. "
                    "Needs --train-critic")
    ap.add_argument("--calm-critic", type=float, default=0.0, metavar="SHARE", help="a calm copy of the critic judges the answers. Every "
                    "round it keeps this share of its weights (0.9 = 90%%) and takes the rest from the critic that learns. Needs --train-critic")
    ap.add_argument("--critic-after", type=float, default=0.0, metavar="SHARE",
                    help="for this share of its rows the critic learns from the table right after the answer. Needs --train-critic")
    ap.add_argument("--luck", type=float, default=1.0, metavar="SHARE", help="how much of what happened after an answer counts for that "
                    "answer (see the top of this file). Below 1 the critic needs --critic-after")
    ap.add_argument("--every-answer", action="store_true", help="the critic judges every answer that the network might give, not only the "
                    "one that was played. Needs --critic-after")
    ap.add_argument("--danger", action="store_true", help="the critic also learns how dangerous every tile is, and its guess takes the place "
                    "of the luck whether somebody wins on a thrown tile (see the top of this file). Needs --train-critic and an equalviews critic")
    ap.add_argument("--only-critic", action="store_true",
                    help="the network plays, but only the critic learns: to get a new critic ready")
    ap.add_argument("--out", default="runs/ppo.pt")
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--deals", type=int, default=256, help="different deals per iteration")
    ap.add_argument("--repeats", type=int, default=8, help="times each deal is played")
    ap.add_argument("--baseline", choices=["deal", "critic"], default="deal")
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--claim-lambda", type=float, help="a different lambda for the pong/kong questions (default: "
                    "the one tools/make_claim_clone.py saved in --init, otherwise --gae-lambda)")
    ap.add_argument("--chow-lambda", type=float, help="the same for the questions where a chow is possible (default: "
                    "the one tools/make_claim_clone.py --chow saved in --init, otherwise --claim-lambda)")
    ap.add_argument("--only-claims", action="store_true",
                    help="freeze everything except the claim head and chow head: the discards stay exactly as they are")
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--claim-lr", type=float, help="a different learning rate for the claim head and the chow head "
                    "(default: --lr). Only 1 row in 10 is a pong/kong question, so at the same rate they learn more "
                    "slowly than the rest")
    ap.add_argument("--epochs", type=int, default=3, help="passes over each batch")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--skip-sure", type=float, default=1.0,
                    help="don't learn from answers where the network was surer of its favourite than this. 0.99 = 99%%: that "
                    "leaves out more than half of all answers, and about 1%% of what there is to learn. Default 1: learn "
                    "from every answer. Only without a KL rope and entropy bonus, because those need all of them")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--entropy-weight", type=float, default=0.0)
    ap.add_argument("--normalize-advantage", action="store_true", help="scale every batch of advantages to spread 1")
    ap.add_argument("--advantage-cap", type=float, default=0.0,
                    help="limit advantages to this many standard deviations from the average (0 = no limit)")
    ap.add_argument("--kl-weight", type=float, default=0.02, help="safety rope to the clone")
    ap.add_argument("--opponents", default="", help="rule-based bots that also sit at the training "
                    "table, e.g. balanced,hightai,defensive (default: only self-play)")
    ap.add_argument("--opponent-share", type=float, default=0.5, help="share of games with opponent bots")
    ap.add_argument("--short-numbers", action="store_true",
                    help="the body of the network calculates with 16-bit numbers while it learns: faster on a graphics "
                    "card. The weights, the playing and the saved network keep the normal 32-bit numbers")
    ap.add_argument("--play-ahead", action="store_true",
                    help="play the next hands while the network still learns from the last ones: the processor and the graphics card "
                    "work at the same time (see the top of this file)")
    ap.add_argument("--calm-network", type=float, default=0.0, metavar="SHARE",
                    help="save the average of the network over the rounds. In every round the average keeps at most this share: 0.97 = "
                    "about the last 33 rounds count (see the top of this file)")
    ap.add_argument("--calm-start", metavar="FILE", help="go on with the average of an earlier run (its NAME.pt). Then --init is the "
                    "NAME_last.pt of that run. Default: a new average starts")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check-every", type=int, default=0,
                    help="every N iterations, save and play duplicate deals (0 = never)")
    ap.add_argument("--check-deals", type=int, default=2000)
    ap.add_argument("--check-vs", default="greedy", help="opponents in the checks, as in tools/evaluate.py --vs")
    ap.add_argument("--resume-every", type=int, default=10, help="save everything needed to resume every N iterations")
    ap.add_argument("--resume", action="store_true", help="carry on from runs/NAME_resume.pt if it exists")
    args = ap.parse_args(argv)
    if args.baseline == "deal" and args.repeats < 2:
        ap.error("--baseline deal needs --repeats of at least 2")
    if args.skip_sure < 1 and (args.kl_weight or args.entropy_weight):
        ap.error("--skip-sure needs --kl-weight 0 and --entropy-weight 0")
    if args.baseline == "deal" and (args.train_critic or args.only_critic):
        ap.error("--train-critic and --only-critic need --baseline critic")
    if (args.critic_results or args.calm_critic) and not args.train_critic:
        ap.error("--critic-results and --calm-critic need --train-critic")
    if args.critic_after and not args.train_critic:
        ap.error("--critic-after needs --train-critic: a frozen critic can't learn to read those tables")
    if (args.luck < 1 or args.every_answer) and not args.critic_after:
        ap.error("--luck and --every-answer need --critic-after")
    if args.every_answer and (args.normalize_advantage or args.advantage_cap):
        ap.error("--every-answer doesn't work with --normalize-advantage or --advantage-cap")
    if args.danger and not args.train_critic:
        ap.error("--danger needs --train-critic")
    if args.danger and (args.opponents or args.normalize_advantage or args.advantage_cap):
        ap.error("--danger doesn't work with --opponents (HighTaiBot doesn't always win when it may), --normalize-advantage or --advantage-cap")
    if args.calm_start and not args.calm_network:
        ap.error("--calm-start needs --calm-network")
    if args.baseline == "deal" and args.opponents:
        ap.error("--baseline deal compares plays of the same deal, which differ once bots sit in different seats")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # eval() mode also while learning: dropout off, so the network that is graded is
    # exactly the network that played.
    model = load_model(args.init, device)
    model.value_head = None                                    # the player is just the discard part
    claims = "network" if getattr(model, "claim_head", None) is not None else None    # who decides pongs and kongs?
    chows = "network" if getattr(model, "chow_head", None) is not None else None      # ... and chows?
    if args.only_claims:
        if claims is None:
            ap.error("--only-claims needs a network with a claim head (tools/make_claim_clone.py)")
        for name, weight in model.named_parameters():
            weight.requires_grad_(name.startswith(("claim_head.", "chow_head.")))
    # Two helpers. The anchor: the starting network, which the KL rope pulls towards. It never changes.
    # The critic: a network with a value head that keeps learning. Its body is frozen, except with --train-critic.
    # A "careful" network has a reader. The critic goes on from there, and the reader is its calm copy.
    clone = load_model(args.init, device)
    reader = getattr(model, "reader", None)
    if reader is None:
        critic = load_model(args.critic or args.init, device, value_head="results" if args.critic_results else True)
    else:
        if not (args.danger and args.critic_results and args.calm_critic) or args.critic:
            ap.error('a "careful" network needs --danger, --critic-results and --calm-critic, and no --critic')
        critic = copy.deepcopy(reader)
        reader.requires_grad_(False)
    if args.danger and reader is None:
        if not hasattr(critic, "add_danger_head"):
            ap.error("--danger only works with an equalviews critic")
        critic.add_danger_head()
    saved_critic = torch.load(args.critic_head, map_location=device, weights_only=False) if args.critic_head else {}
    if saved_critic:
        take_critic(critic, saved_critic)
    # A copy of the network plays the hands. It gets the new weights before every round. The copy always has the normal 32-bit
    # numbers: while playing, it only gets a few hundred questions at a time, and for so few the 16-bit numbers are slower.
    player = load_model(args.init, device)
    player.value_head = None
    if args.short_numbers:
        if not hasattr(model, "body_type"):
            ap.error("--short-numbers only works with a suitgrid network")
        for network in (model, clone, critic):
            for part in parts(network):
                part.body_type = SHORT_NUMBERS
            # Store all numbers of one tile next to each other. A graphics card likes that together with 16-bit numbers.
            network.to(memory_format=torch.channels_last)
    for weight in clone.parameters():
        weight.requires_grad_(False)
    for name, weight in critic.named_parameters():
        weight.requires_grad_(args.train_critic > 0 or name.startswith("value_head."))
    judge = critic                                             # who scores the answers: the critic itself, or its calm copy
    if args.calm_critic:
        judge = copy.deepcopy(critic).requires_grad_(False)
        if saved_critic.get("judge") is not None:
            take_weights(judge, saved_critic["judge"])
    calm = copy.deepcopy(model).requires_grad_(False) if args.calm_network else None       # the bot that is saved
    if args.calm_start:
        calm.load_state_dict(torch.load(args.calm_start, map_location=device)["state_dict"])
    groups = [{"params": [w for name, w in model.named_parameters()
                          if w.requires_grad and name.startswith(("claim_head.", "chow_head.")) == is_claim_head],
               "lr": lr} for is_claim_head, lr in ((False, args.lr), (True, args.claim_lr or args.lr))]
    optimizer = torch.optim.Adam([group for group in groups if group["params"]])
    critic_optimizer = torch.optim.Adam([w for w in critic.parameters() if w.requires_grad], lr=args.critic_lr)
    checkpoint = torch.load(args.init, map_location="cpu")
    if args.claim_lambda is None:
        args.claim_lambda = checkpoint.get("claim_lambda", args.gae_lambda)
    if args.chow_lambda is None:
        args.chow_lambda = checkpoint.get("chow_lambda", args.claim_lambda)
    history = args.out.replace(".pt", ".jsonl")

    def save(path, iteration, network=None):
        """The bot as it is now: the calm average if there is one, or the network that is given."""
        torch.save(dict(checkpoint, state_dict=(network or calm or model).state_dict(), value_head=False,
                        ppo={"iteration": iteration, **vars(args)}), path)

    def note(**record):
        with open(history, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def check(iteration):
        """Save the network, then play duplicate deals with it (against 3 GreedyBots by default)."""
        path = args.out.replace(".pt", f"_{iteration}.pt")
        save(path, iteration)
        result = evaluate("net", args.check_vs, args.check_deals, FIRST_CHECK_DEAL, args.workers, path)
        mean, low, high = result["chips"]
        note(iteration=iteration, chips=mean, low=low, high=high, win_rate=result["win_rate"],
             deal_in_rate=result["deal_in_rate"], agreement=result["agreement"][0])
        print(f"  check after {iteration} iterations: {mean:+.3f} chips per hand vs {args.check_vs} "
              f"(95% CI {low:+.3f} to {high:+.3f}), won {result['win_rate']:.1%}, "
              f"same discard as GreedyBot {result['agreement'][0]:.1%}", flush=True)

    print(f"PPO from {args.init} on {device}: {args.deals} deals x {args.repeats} plays per iteration, "
          f"baseline {args.baseline}, temperature {args.temperature}, lr {args.lr}, up to {args.epochs} "
          f"epochs, seed {args.seed}, pongs and kongs decided by "
          f"{f'the network (lambda {args.claim_lambda})' if claims else f'the fixed rule ({model.claim_rule})'}, "
          f"chows by {f'the network (lambda {args.chow_lambda})' if chows else f'the fixed rule ({model.chow_rule})'}",
          flush=True)
    resume_path = args.out.replace(".pt", "_resume.pt")
    first, next_deal = 1, FIRST_TRAIN_DEAL + args.seed * 10_000_000
    if args.resume and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        take_critic(critic, state)
        if args.calm_critic:
            judge.load_state_dict(state["judge"])
        if args.calm_network:
            calm.load_state_dict(state["calm"])
        optimizer.load_state_dict(state["optimizer"])
        critic_optimizer.load_state_dict(state["critic_optimizer"])
        torch.set_rng_state(state["rng"].cpu())
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        first, next_deal = state["iteration"] + 1, state["next_deal"]
        # Forget history lines written after that save: those iterations are played again.
        with open(history, encoding="utf-8") as f:
            kept = [line for line in f if json.loads(line)["iteration"] < first]
        with open(history, "w", encoding="utf-8") as f:
            f.writelines(kept)
        print(f"Resuming from {resume_path}: carrying on at iteration {first}", flush=True)
    else:
        open(history, "w").close()                             # start a fresh history file
    selfplay = SelfPlay(args.workers)
    piece = PIECE if args.play_ahead else None                 # without --play-ahead nobody waits, so no small pieces

    def play(iteration, meanwhile=None):
        """The hands of this iteration, played by the network as it is now. meanwhile: see Tables.play. Returns (rows, chips)."""
        nonlocal next_deal
        deals = range(next_deal, next_deal + args.deals)
        next_deal += args.deals
        # The same seats for the same iteration after a resume: the choice only depends on seed + iteration.
        seats = choose_seats(args.deals * args.repeats, [o for o in args.opponents.split(",") if o],
                             args.opponent_share, random.Random(args.seed * 1_000_003 + iteration))
        player.load_state_dict(model.state_dict())
        return selfplay.play(player, deals, args.repeats, args.temperature, device, seats, claims, model.claim_rule,
                             chows=chows, chow_rule=model.chow_rule, rule_every=RULE_EVERY, meanwhile=meanwhile,
                             every_log_prob=args.every_answer or args.danger, dangers=args.danger)

    def lesson(rows, chips, numbers):
        """Everything after the playing, in pieces: score the answers and learn from them. The numbers for the log go into `numbers`."""
        played, sure = rows.pop("log_prob"), rows.pop("sure")
        useful = sure <= args.skip_sure if args.skip_sure < 1 else None
        look = 4 * piece if piece else 32768                   # how many rows the critic looks at in one go
        returns = chips[rows["game"], rows["seat"]] / VALUE_SCALE
        if args.baseline == "deal":
            advantage = returns - same_deal_baseline(chips, args.repeats)[rows["game"], rows["seat"]] / VALUE_SCALE
        else:
            see = results_guess if args.critic_results else critic_values if args.train_critic else critic_summaries
            dangers = []

            def look_at(part):
                some = some_rows(rows, part)
                guess = see(judge, some)
                if args.danger:
                    dangers.append(danger_guess(judge, some))
                return guess
            seen = yield from in_pieces(look_at, len(returns), look)
            if args.critic_results:
                values = seen @ judge.value_head.worth
            elif args.train_critic:
                values = seen
            else:
                with torch.no_grad():
                    values = judge.value_head(seen)[:, 0]
            # The critic hasn't seen these hands yet. It only learns from them after its guesses were used.
            numbers["critic_explains"] = explained(values, returns)
            after = None
            if args.luck < 1 or args.every_answer:
                after = yield from in_pieces(lambda part: after_values(judge, some_rows(rows, part)), len(returns), look)
            hit = danger = None
            if args.danger:
                dangers, hit = torch.cat(dangers), was_hit(rows)
                numbers["sees_danger"] = sees_danger(dangers, rows)
                dangers = danger_table(dangers, values, rows["log_probs"])
                danger = dangers.sum(dim=1)
            advantage = advantages(rows, values, returns, args.gae_lambda, args.claim_lambda, args.chow_lambda, after, args.luck, hit, danger)
            numbers["advantage_spread"] = advantage.std().item()
            yield
            if args.every_answer or args.danger:
                played = rows.pop("log_probs")                 # how likely every answer was, not only the one that was played
            if args.every_answer:
                ask = torch.arange(len(returns), device=device) if useful is None else useful.nonzero()[:, 0]
                table = torch.zeros_like(played)
                for part in ask.split(look):
                    table[part] = judge_every_answer(judge, some_rows(rows, part), values[part], after[part], advantage[part], played[part])
                    yield
                advantage = table
            if args.danger:
                table = advantage if args.every_answer else torch.zeros_like(played).scatter_(1, rows["actions"][:, None], advantage[:, None])
                table[:, :NUM_TILE_TYPES] += dangers
                advantage = table
            # What the critic learns from: the chips, or (with --critic-lambda) its guess plus how much better or worse it went on.
            if args.critic_results:
                target = results_target(rows, seen, returns, args.critic_lambda)
            else:
                target = returns if args.critic_lambda == 1 else values + gae(rows, values, returns, args.critic_lambda)
            if args.train_critic:
                yield from critic_steps(critic, critic_optimizer, rows, target, share=args.train_critic, piece=piece, after=args.critic_after)
                if args.calm_critic:
                    move_towards(judge, critic, args.calm_critic)
            else:
                train_value_head(critic.value_head, critic_optimizer, seen, target)
        if advantage.dim() == 1:                               # (not for a table with every answer)
            numbers["advantage_spread"] = advantage.std().item()
            advantage = scale_advantage(advantage, args.normalize_advantage, args.advantage_cap)
        if not args.only_critic:
            stats = yield from ppo_steps(model, clone, optimizer, rows, advantage, args.temperature, args.epochs, args.minibatch, args.clip,
                                         args.target_kl, args.kl_weight, args.entropy_weight, old=played, useful=useful, piece=piece)
            numbers.update(stats)
        if reader is not None:                                 # from now on it reads the tables with what the critic has learned
            reader.load_state_dict(judge.state_dict())

    hands = None                                               # the hands for the next lesson, if they are played already
    for iteration in range(first, args.iterations + 1):
        start = time.time()
        hands = hands or play(iteration)
        numbers = {}                                           # for the log
        learning, hands = lesson(*hands, numbers), None        # (it only starts when somebody asks for the first piece)
        checking = args.check_every and iteration % args.check_every == 0
        saving = args.resume_every and (iteration % args.resume_every == 0 or iteration == args.iterations)
        # Don't play ahead before a save. Otherwise a run that is resumed would have to play these hands again, but with
        # the network from before the lesson, and that one is gone.
        if args.play_ahead and not checking and not saving and iteration < args.iterations:
            hands = play(iteration + 1, meanwhile=learning)
        play_time = time.time() - start
        whole(learning)                                        # the rest of the lesson
        if args.calm_network:                                  # a new average starts as the plain average of all rounds so far
            move_towards(calm, model, args.calm_network if args.calm_start else min(args.calm_network, (iteration - 1) / iteration))
        note(iteration=iteration, seconds=time.time() - start, **numbers)
        if iteration % 10 == 0 or iteration <= 3:
            print(f"iter {iteration:4d}  play {play_time:4.1f}s  all {time.time() - start:4.1f}s  {in_words(numbers)}", flush=True)
        if checking:
            check(iteration)
        if saving:
            save_resume(resume_path, {
                "iteration": iteration, "next_deal": next_deal, "model": model.state_dict(),
                "value_head": critic.value_head.state_dict(), "optimizer": optimizer.state_dict(),
                "critic": critic.state_dict() if args.train_critic else None,
                "judge": judge.state_dict() if args.calm_critic else None,
                "calm": calm.state_dict() if args.calm_network else None,
                "critic_optimizer": critic_optimizer.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None})
    if args.calm_network:
        save(args.out.replace(".pt", "_last.pt"), args.iterations, model)
    save(args.out, args.iterations)
    selfplay.close()
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
