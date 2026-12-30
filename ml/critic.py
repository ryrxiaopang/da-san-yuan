"""
The critic judges the answers of the player, so that ml/train_ppo.py knows what to teach.

It is a second network. It looks at the table from one seat and guesses how many chips this hand will bring that seat. An answer (throw this
tile, pong it, pass, ...) counts as good if the guess goes up after it, and as bad if the guess goes down. The better the critic, the less luck
is left in the lessons. Like the player, it only ever sees what its seat can see. What it learns from is how the hands ended.

WHAT LEARNS. Without other options that is only the value head. The rest of the critic (its body) stays as it is in the file --critic.
    --train-critic 0.5      the whole critic learns, from half of the rows of every batch. So it can also learn to see things that its body
                            never had to look for.
    --only-critic           the network plays, and only the critic learns. A new critic has to get ready that way before the player can
                            learn from it. The next run goes on with it: --critic-head runs/NAME_resume.pt
    --critic-results        it guesses how likely each result of the hand is (win 4 chips, pay 8 chips, ...), and its guess for the chips is the
                            average of those. That way a few very big hands don't pull it about so much.
    --critic-lambda 0.8     it learns less from the chips at the end, and a part from its own guess at the next question. That is less noisy.
    --calm-critic 0.9       a second, calm copy of the critic judges the answers. After every round its weights move a tenth of the way towards
                            the critic that learns. So the random jumps of single lessons cancel out.

A CLEARER LESSON. How the guess changes between two questions to the same seat is mostly luck: which tile it draws, and what the others
do. With --critic-after 0.5 the critic also learns to judge the table right after an answer, before anything else happens. The change up
to that point is the work of the answer alone.
    --luck 0.25             the rest of the change only counts for a quarter. If the critic is right, that rest is 0 on average, so leaving out
                            a part of it changes nothing about the lesson except that it gets less noisy.
    --every-answer          the critic looks at the table after every answer that the network gives at least once in 100 times, not only after
                            the one that was played. So the network also learns about moves that it didn't try this time.

DANGER (--danger). A big part of the luck in the lessons about discards comes from one question: does somebody win on the tile that I throw?
That happens to 1 throw in 75, and it depends on tiles that the bot can't see. So it takes very many hands to find out in that way which tiles
are dangerous. But after the hand we can turn over everybody's tiles, and see for EVERY tile in the bot's hand whether somebody would have
won on it, and with how many tai. With this option the critic learns to guess that (DangerHead in ml/model.py), from about ten tiles per throw
instead of one. In the lesson its guess takes the place of the luck: it doesn't matter any more whether the thrown tile was hit. Instead every
tile in the hand counts with its guessed danger, times how likely the network was to throw it.
Nobody sees hidden tiles during a hand, the critic doesn't either: it guesses the danger from what its seat can see. The opened hands are only
used afterwards to check its guesses, just like the chips.

Which of these make the lessons clearer, and how much, was measured with tools/compare_baselines.py. The results are in PROGRESS.md (2026-12-31).
"""

import copy

import torch
import torch.nn.functional as F

from engine.scoring import MAX_TAI, payments
from engine.tiles import NUM_TILE_TYPES
from ml.decisions import FIRST_CHOW, PASS_CHOICE, PONG_CHOICE
from ml.model import RESULTS, VALUE_SCALE, ResultsHead, load_model
from ml.packed import unpack_states
from ml.train_reinforce import critic_values

CHUNK = 32768                                              # it looks at so many tables in one go
LAST_DISCARD = 40                                          # the line of the input grid with the last tile thrown (ml/encode.py)
# PRICES[tai]: what a player pays for throwing the tile that wins a hand with so many tai (0 = nobody wins), in chips / VALUE_SCALE
PRICES = [0.0] + [payments(tai, winner=1, discarder=0)[0] / VALUE_SCALE for tai in range(1, MAX_TAI + 1)]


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


def gae(rows, values, returns, lam, after=None, luck=1.0, hit=None, danger=None):
    """Advantage of every discard from the critic's guesses (see the top of ml/train_ppo.py).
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


def after_values(critic, rows):
    """Its guess right after every answer. Not a number (nan) where shows_after() says no."""
    result = torch.full((len(rows["actions"]),), float("nan"), device=rows["actions"].device)
    with torch.no_grad():
        for pick in shows_after(rows).nonzero()[:, 0].split(CHUNK):
            result[pick] = critic_guess(critic, some_rows(rows, pick), torch.ones_like(pick, dtype=torch.bool))
    return result


def judge_every_answer(critic, rows, values, after, advantage, at_least=0.01):
    """The critic looks at the table after EVERY answer that the network gives at least once in 100 times (at_least), not only after the
    one that was played. Returns a table [N, choices] with one advantage for each of them, times how likely the answer is. The rows of
    this table are used like N single advantages: clipped_objective() for every choice, added up.
    What happened after the answer that was played (the rest of its `advantage`) still counts for that one only. The same goes for
    the few rows where one of the answers is a kong: right_after() can't show those tables."""
    probs, chosen = rows["log_probs"].exp(), rows["actions"][:, None]
    worth = (probs >= at_least) & rows["masks"]
    shown = torch.ones_like(worth)
    if "giver" in rows:
        shown[:, PASS_CHOICE:] = False
        shown[:, [PASS_CHOICE, PONG_CHOICE]] = (rows["giver"] != 0)[:, None]
    judged = ~(worth & ~shown).any(dim=1) & after.isfinite()
    row, answer = (worth & judged[:, None]).nonzero(as_tuple=True)
    guess = torch.zeros_like(probs)
    if len(row):
        guess[row, answer] = torch.cat([after_values(critic, dict(some_rows(rows, r), actions=a))
                                        for r, a in zip(row.split(CHUNK), answer.split(CHUNK))])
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


def train_critic(critic, optimizer, rows, returns, minibatch=8192, share=1.0, after=0.0):
    """One pass over the batch, or over a random share of its rows. The optimizer has the weights that learn: only the value head, or
    the whole critic.
    returns: what it should have guessed for every row, or for a ResultsHead how likely each result is (results_target).
    after: for this share of the rows it looks at the table right after the answer (where that can be shown)."""
    scaler = torch.amp.GradScaler(returns.device.type, init_scale=4096,                   # as in ppo_update
                                  enabled=getattr(critic, "body_type", None) == torch.float16)
    order = torch.randperm(len(returns), device=returns.device)
    for pick in order[:max(1, round(share * len(order)))].split(minibatch):
        some = some_rows(rows, pick)
        later = shows_after(some) & (torch.rand(len(pick), device=pick.device) < after) if after else None
        if after and "dangers" in some:                        # after a hit there is no next table. The danger head knows about hits
            later = later & ~was_hit(some)
        value = critic_guess(critic, some, later)
        if returns.dim() == 2:
            wrong = -(returns[pick] * F.log_softmax(critic.value_head.scores, dim=1)).sum()
        else:
            wrong = F.mse_loss(value, returns[pick], reduction="sum")
        if "dangers" in some:
            wrong = wrong + danger_lesson(critic, some, later)
        optimizer.zero_grad()
        scaler.scale(wrong / len(pick)).backward()
        scaler.step(optimizer)
        scaler.update()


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
    """All weights from a file. Only these may be missing: a danger head (the file is older than --danger: then it starts fresh) and
    another kind of value head."""
    has_danger = getattr(critic, "danger_head", None) is not None
    missing, unexpected = critic.load_state_dict({name: weight for name, weight in saved.items()
                                                  if has_danger or not name.startswith("danger_head.")}, strict=False)
    assert not unexpected and all(name.startswith(("danger_head.", "value_head.")) for name in missing), (missing, unexpected)


def critic_like(path, saved, device="cpu"):
    """The critic from a resume file, as the one that judges the answers (its calm copy, if there was one). path: a network with the same body,
    as in --critic. It gets the same heads as the critic in the file."""
    kind = "results" if any(name.startswith("layers.") for name in saved["value_head"]) else True
    critic = load_model(path, device, value_head=kind)
    if any(name.startswith("danger_head.") for name in saved.get("critic") or {}):
        critic.add_danger_head()
    take_critic(critic, saved)
    if saved.get("judge") is not None:
        take_weights(critic, saved["judge"])
    return critic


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


class Critic:
    """The critic of one training run.
    network: the one that learns.    judge: the one whose guesses count in the lessons. That is the same network, or its calm copy."""

    def __init__(self, network, train=0.0, lr=1e-4, lam=1.0, after=0.0, calm=0.0):
        """network: any network with a value head (an ordinary one, or a ResultsHead), and perhaps with a DangerHead.
        train: the whole network learns, from this share of the rows. 0 = only its value head learns, from all rows.
        lam, after, calm: --critic-lambda, --critic-after and --calm-critic (see the top of this file)."""
        self.network, self.train, self.lam, self.after, self.calm = network, train, lam, after, calm
        for name, weight in network.named_parameters():
            weight.requires_grad_(train > 0 or name.startswith("value_head."))
        self.optimizer = torch.optim.Adam([w for w in network.parameters() if w.requires_grad], lr=lr)
        self.judge = copy.deepcopy(network).requires_grad_(False) if calm else network

    def look(self, rows):
        """What the judge thinks of these tables: {"values": how many chips it expects (divided by VALUE_SCALE)}. With a ResultsHead also
        "chances": how likely each of the RESULTS is, [N, 17]. With a DangerHead also "dangers" (see danger_guess)."""
        judge, views = self.judge, []
        with torch.no_grad():
            if not self.train:
                summaries = critic_summaries(judge, rows)
                return {"values": judge.value_head(summaries)[:, 0], "summaries": summaries}
            for start in range(0, len(rows["actions"]), CHUNK):
                some = some_rows(rows, slice(start, start + CHUNK))
                view = {"values": critic_guess(judge, some)}
                if isinstance(judge.value_head, ResultsHead):
                    view["chances"] = torch.softmax(judge.value_head.scores, dim=1)
                if getattr(judge, "danger_head", None) is not None:
                    view["dangers"] = danger_guess(judge, some)
                views.append(view)
        return {name: torch.cat([view[name] for view in views]) for name in views[0]}

    def score(self, rows, view, returns, lambdas, luck=1.0, every_answer=False, useful=None):
        """How much better or worse than expected was every answer? view: from look(). lambdas: one for the discards, one for the pong/kong
        questions and one for the chow questions. luck, every_answer: see the top of this file. useful: True for the rows that somebody will
        learn from (only to save time).
        Returns one advantage per row, or with every_answer or a DangerHead a table [N, choices] with one for every answer, times how likely
        it was (see judge_every_answer). Then also some numbers for the log."""
        values, chosen = view["values"], rows["actions"][:, None]
        numbers = {"critic_explains": explained(values, returns)}
        after = after_values(self.judge, rows) if luck < 1 or every_answer else None
        hit = danger = None
        if "dangers" in view:
            numbers["sees_danger"] = sees_danger(view["dangers"], rows)
            tiles = danger_table(view["dangers"], values, rows["log_probs"])
            hit, danger = was_hit(rows), tiles.sum(dim=1)
        advantage = advantages(rows, values, returns, *lambdas, after, luck, hit, danger)
        numbers["advantage_spread"] = advantage.std().item()
        if not every_answer and danger is None:
            return advantage, numbers
        table = torch.zeros_like(rows["log_probs"])
        if every_answer:
            ask = torch.arange(len(values), device=values.device) if useful is None else useful.nonzero()[:, 0]
            for part in ask.split(CHUNK):
                table[part] = judge_every_answer(self.judge, some_rows(rows, part), values[part], after[part], advantage[part])
        else:
            table.scatter_(1, chosen, advantage[:, None])
        if danger is not None:
            table[:, :NUM_TILE_TYPES] += tiles
        return table, numbers

    def learn(self, rows, view, returns):
        """Learn from the same hands. That comes after score(), so that no guess was ever made about a hand that the critic knows already."""
        if "chances" in view:
            target = results_target(rows, view["chances"], returns, self.lam)
        else:                                                  # its guess plus how much better or worse it went on, or simply the chips
            target = returns if self.lam == 1 else view["values"] + gae(rows, view["values"], returns, self.lam)
        if not self.train:
            train_value_head(self.network.value_head, self.optimizer, view["summaries"], target)
            return
        train_critic(self.network, self.optimizer, rows, target, share=self.train, after=self.after)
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
