"""
The critic judges the answers of the player, so that ml/train_ppo.py knows what to teach.

It is a second network. It looks at the table from one seat and guesses how many chips this hand will bring that seat. An answer (throw this
tile, pong it, pass, ...) counts as good if the guess goes up after it, and as bad if the guess goes down. The better the critic, the less luck
is left in the lessons. Like the player, it only ever sees what its seat can see. What it learns from is how the hands ended.

Without any options only its last part learns, the value head. The rest of the critic (its body) stays as it is in the file --critic. The
options make it a better judge:
    --train-critic 0.5      the whole critic learns, from half of the rows of every batch. So it can also learn to see things that its body
                            never had to look for.
    --only-critic           the network plays, and only the critic learns. A new critic has to get ready that way before the player can
                            learn from it. The next run goes on with it: --critic-head runs/NAME_resume.pt
    --critic-results        it guesses how likely each result of the hand is (win 4 chips, pay 8 chips, ...), and its guess for the chips is the
                            average of those. That way a few very big hands don't pull it about so much.
    --critic-lambda 0.8     it learns less from the chips at the end, and a part from its own guess at the next question. That is less noisy.
    --calm-critic 0.9       a second, calm copy of the critic judges the answers. After every round its weights move a tenth of the way towards
                            the critic that learns. So the random jumps of single lessons cancel out.

How much clearer the lessons get was measured with tools/compare_baselines.py. The results are in PROGRESS.md (2026-12-31).
"""

import copy

import torch
import torch.nn.functional as F

from engine.tiles import NUM_TILE_TYPES
from ml.decisions import FIRST_CHOW, PASS_CHOICE
from ml.model import RESULTS, VALUE_SCALE, ResultsHead, load_model
from ml.packed import unpack_states
from ml.train_reinforce import critic_values

CHUNK = 32768                                              # it looks at so many tables in one go


def some_rows(rows, pick):
    """The rows at the places in `pick` (a slice or a list of row numbers)."""
    return {name: column[pick] for name, column in rows.items()}


def in_parts(look, count):
    """Calls look(slice) for CHUNK rows at a time, without learning, until all `count` rows are done. Returns the results put together."""
    with torch.no_grad():
        return torch.cat([look(slice(start, start + CHUNK)) for start in range(0, count, CHUNK)])


def claim_questions(rows):
    """True for the rows with a question about a pong, a kong or a chow. (The other rows are discards: nobody can pass there.)"""
    return rows["masks"][:, PASS_CHOICE]


def chow_questions(rows):
    """True for the rows where a chow was possible (it may have been a possible pong too)."""
    return rows["masks"][:, FIRST_CHOW:].any(dim=1)


# ---------------------------------------------------------------------------
# How good was every answer?
# ---------------------------------------------------------------------------
def gae(rows, values, returns, lam):
    """Advantage of every discard from the critic's guesses (see the top of ml/train_ppo.py).
    values and returns are per discard, in chips / VALUE_SCALE. (Answers to pong/kong questions are
    rows like any other: the critic also guesses the chips at that moment.)"""
    # Put the discards of one seat in one game next to each other, in playing order
    # (the rows of a game were recorded in playing order, and a stable sort keeps that).
    seat_of_game = rows["game"] * 4 + rows["seat"]
    order = torch.argsort(seat_of_game, stable=True)
    who, guess = seat_of_game[order].tolist(), values[order].tolist()
    result = returns[order].tolist()
    advantage = [0.0] * len(who)
    for i in reversed(range(len(who))):
        if i + 1 < len(who) and who[i + 1] == who[i]:      # this seat discards again later
            advantage[i] = (guess[i + 1] - guess[i]) + lam * advantage[i + 1]
        else:                                              # its last discard: compare with the real chips
            advantage[i] = result[i] - guess[i]
    out = torch.empty_like(values)
    out[order] = torch.tensor(advantage, dtype=values.dtype, device=values.device)
    return out


def advantages(rows, values, returns, discard_lambda, claim_lambda, chow_lambda):
    """GAE with a lambda of its own for the discards, the pong/kong questions and the chow questions."""
    result = gae(rows, values, returns, discard_lambda)
    if "tile" in rows:
        chow = chow_questions(rows)
        for ask, lam in ((claim_questions(rows) & ~chow, claim_lambda), (chow, chow_lambda)):
            if lam != discard_lambda and ask.any():
                result = torch.where(ask, gae(rows, values, returns, lam), result)
    return result


def explained(values, returns):
    """How much of the differences between the hands the critic saw coming. 0 = no better than always guessing the average,
    1 = it knew every result. Mahjong is mostly luck, so even a good critic only gets to about 0.1."""
    return (1 - F.mse_loss(values, returns) / returns.var().clamp(min=1e-6)).item()       # (0 if every hand is a draw)


# ---------------------------------------------------------------------------
# What the critic learns
# ---------------------------------------------------------------------------
def critic_guess(critic, rows):
    """The critic's guess (chips / VALUE_SCALE) for some rows."""
    return critic.forward_with_value(unpack_states(rows["states"]), rows["masks"][:, :NUM_TILE_TYPES])[1]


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


def train_critic(critic, optimizer, rows, returns, minibatch=8192, share=1.0):
    """One pass over the batch, or over a random share of its rows. The optimizer has the weights that learn: only the value head, or
    the whole critic.
    returns: what it should have guessed for every row, or for a ResultsHead how likely each result is (results_target)."""
    scaler = torch.amp.GradScaler(returns.device.type, init_scale=4096,                   # as in ppo_update
                                  enabled=getattr(critic, "body_type", None) == torch.float16)
    order = torch.randperm(len(returns), device=returns.device)
    for pick in order[:max(1, round(share * len(order)))].split(minibatch):
        value = critic_guess(critic, some_rows(rows, pick))
        if returns.dim() == 2:
            wrong = -(returns[pick] * F.log_softmax(critic.value_head.scores, dim=1)).sum(dim=1).mean()
        else:
            wrong = F.mse_loss(value, returns[pick])
        optimizer.zero_grad()
        scaler.scale(wrong).backward()
        scaler.step(optimizer)
        scaler.update()


# ---------------------------------------------------------------------------
# The critic of a training run
# ---------------------------------------------------------------------------
def move_towards(calm, learning, share):
    """The calm copy of a network keeps this share of its own weights, and takes the rest from the one that learns."""
    with torch.no_grad():
        for old, new in zip(calm.parameters(), learning.parameters()):
            old.lerp_(new, 1 - share)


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


def take_weights(critic, saved):
    """All weights from a file. Only those of another kind of value head may be missing, and those that look at the order of the discards (if
    that critic couldn't see it yet)."""
    missing, unexpected = critic.load_state_dict(saved, strict=False)
    assert not unexpected and all(name.startswith(("value_head.", "order_")) for name in missing), (missing, unexpected)


def rates(network, lr, others):
    """The weights of a network that learn, in groups for the optimizer. lr: the learning rate of most of them. others: {beginnings of
    names: another learning rate for those weights (None = the same one)}."""
    learning = [(name, weight) for name, weight in network.named_parameters() if weight.requires_grad]
    groups = [{"params": [weight for name, weight in learning if not name.startswith(sum(others, ()))], "lr": lr}]
    groups += [{"params": [weight for name, weight in learning if name.startswith(names)], "lr": other or lr} for names, other in others.items()]
    return [group for group in groups if group["params"]]


def critic_like(path, saved, device="cpu"):
    """The critic from a resume file, as the one that judges the answers (its calm copy, if there was one). path: a network with the same
    body, as in --critic. It gets the same kind of value head as the critic in the file."""
    kind = "results" if any(name.startswith("layers.") for name in saved["value_head"]) else True
    order = any(name.startswith("order_") for name in saved.get("critic") or {})           # does it see when the tiles were thrown?
    critic = load_model(path, device, value_head=kind, order=order)
    take_critic(critic, saved)
    if saved.get("judge") is not None:
        take_weights(critic, saved["judge"])
    return critic


class Critic:
    """The critic of one training run.
    network: the one that learns.    judge: the one whose guesses count in the lessons. That is the same network, or its calm copy."""

    def __init__(self, network, train=0.0, lr=1e-4, lam=1.0, calm=0.0, order_lr=None):
        """network: any network with a value head (an ordinary one, or a ResultsHead).
        train: the whole network learns, from this share of the rows. 0 = only its value head learns, from all rows.
        lam, calm: --critic-lambda and --calm-critic (see the top of this file).
        order_lr: another learning rate for the weights that look at the order of the discards."""
        self.network, self.train, self.lam, self.calm = network, train, lam, calm
        for name, weight in network.named_parameters():
            weight.requires_grad_(train > 0 or name.startswith("value_head."))
        self.optimizer = torch.optim.Adam(rates(network, lr, {("order_",): order_lr}))
        self.judge = copy.deepcopy(network).requires_grad_(False) if calm else network

    def look(self, rows):
        """What the judge thinks of these tables: {"values": how many chips it expects (divided by VALUE_SCALE)}. With a ResultsHead also
        "chances": how likely each of the RESULTS is, [N, 17]."""
        judge, views = self.judge, []
        with torch.no_grad():
            if not self.train:
                summaries = critic_summaries(judge, rows)
                return {"values": judge.value_head(summaries)[:, 0], "summaries": summaries}
            for start in range(0, len(rows["actions"]), CHUNK):
                view = {"values": critic_guess(judge, some_rows(rows, slice(start, start + CHUNK)))}
                if isinstance(judge.value_head, ResultsHead):
                    view["chances"] = torch.softmax(judge.value_head.scores, dim=1)
                views.append(view)
        return {name: torch.cat([view[name] for view in views]) for name in views[0]}

    def learn(self, rows, view, returns):
        """Learn from the same hands. view: from look(). This comes after the answers were judged, so that no guess was ever made about a
        hand that the critic knows already."""
        if "chances" in view:
            target = results_target(rows, view["chances"], returns, self.lam)
        else:                                                  # its guess plus how much better or worse it went on, or simply the chips
            target = returns if self.lam == 1 else view["values"] + gae(rows, view["values"], returns, self.lam)
        if not self.train:
            train_value_head(self.network.value_head, self.optimizer, view["summaries"], target)
            return
        train_critic(self.network, self.optimizer, rows, target, share=self.train)
        if self.calm:
            move_towards(self.judge, self.network, self.calm)

    def state(self):
        """What a resume file needs to know about the critic."""
        return {"value_head": self.network.value_head.state_dict(), "critic": self.network.state_dict() if self.train else None,
                "judge": self.judge.state_dict() if self.calm else None, "critic_optimizer": self.optimizer.state_dict()}

    def go_on_from(self, saved, same_run=False):
        """Take over the critic from a resume file. same_run: the file is from this very run, so its optimizer goes on too."""
        take_critic(self.network, saved)
        if self.calm:
            self.judge.load_state_dict(self.network.state_dict())
            if saved.get("judge") is not None:
                take_weights(self.judge, saved["judge"])
        if same_run:
            self.optimizer.load_state_dict(saved["critic_optimizer"])
