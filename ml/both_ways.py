"""
Play pong and kong questions out both ways, and learn from that which answers pay.

Should I pong this tile? Whether it was a good idea only shows at the end of the hand, and most of what
happens until then is luck. PPO (ml/train_ppo.py) compares hands where the bot happened to pong with other
hands where it passed, so it needs very many hands to see through the luck. But we own the game. So we can
play the same hand to the end once with each answer, and look at what each of them brings:

    1. PLAY       The bot plays against itself and always gives its favourite answer.
    2. BOTH WAYS  For every pong/kong question in those hands, and every answer the bot did NOT give, play
                  the hand again: the same wall and the same moves up to that question, then the other answer.
                  From there on the bot decides again, for all 4 players.
    3. LEARN      Guess from what the player could see how many chips each answer brings. The answer with
                  the best guess is the bot's new favourite.

One question proves little: after a pong the hand goes another way, and luck is still most of the
difference. But the average over hundreds of thousands of questions shows which kinds of pongs pay.

No peeking: the network still only sees what the player could see at that moment. How the hand ends is only
used to mark its answers, like the answer key of a test.

(In reinforcement learning books this is called "policy improvement with rollouts".)
"""

import torch

from ml.decisions import PASS_CHOICE
from ml.packed import questions_as_tensors
from ml.train_ppo import all_log_probs, some_rows
from ml.train_reinforce import choice_scores
from tools.evaluate import deal_setup


# ---------------------------------------------------------------------------
# Steps 1 and 2: play
# ---------------------------------------------------------------------------
def play_both_ways(tables, player, answers, deals, device):
    """Play these deals with this player in all 4 seats, and then every pong/kong question both ways.
    tables: Tables (ml/tables.py). player: its NetSeat.
    answers: a function that gives the player's answer to each question of a batch (columns: questions_as_tensors).

    Returns one row per pong/kong question, with the same columns as self-play (ml/train_reinforce.py), and:
    actions   the answer the player gave
    chips     [rows, 37] this player's chips at the end of the hand for every possible answer (0 = not possible)"""
    setups = [deal_setup(deal) for deal in deals]
    batches, count = [], torch.zeros(len(setups), dtype=torch.long, device=device)      # questions so far, per hand

    def first_time(batch):
        q = questions_as_tensors(batch, device)
        q["answer"], q["place"] = answers(q), count[q["hand"]]          # place 0 = the first question of its hand
        count[q["hand"]] += 1
        batches.append(q)
        return q["answer"].tolist()

    results = tables.play([(i, setup, [player] * 4) for i, setup in enumerate(setups)], first_time)
    everything = {name: torch.cat([q[name] for q in batches]) for name in batches[0]}
    # The answers of every hand in order. One column too many, so that every hand ends with a -1 ("no answer").
    given = torch.full((len(setups), int(count.max()) + 1), -1, device=device)
    given[everything["hand"], everything["place"]] = everything["answer"]

    q = some_rows(everything, everything["allowed"][:, PASS_CHOICE])    # only pong/kong questions, no discards
    line = torch.arange(len(q["hand"]), device=device)
    not_given = q["allowed"].clone()
    not_given[line, q["answer"]] = False
    which, other = not_given.nonzero(as_tuple=True)                     # question number, and the answer to try
    # What is fixed in each of the new hands: the old answers before the question, and then the other answer.
    place = q["place"][which]
    before = torch.arange(given.shape[1], device=device) < place[:, None]
    fixed = torch.where(before, given[q["hand"][which]], -1)
    fixed[torch.arange(len(which), device=device), place] = other
    count = torch.zeros(len(which), dtype=torch.long, device=device)

    def again(batch):
        q = questions_as_tensors(batch, device)
        answer = fixed[q["hand"], count[q["hand"]].clamp(max=fixed.shape[1] - 1)]
        count[q["hand"]] += 1
        free = answer < 0
        if free.any():
            answer[free] = answers(some_rows(q, free))
        return answer.tolist()

    hands = [(i, setups[hand], [player] * 4) for i, hand in enumerate(q["hand"][which].tolist())]
    other_results = tables.play(hands, again)

    def final_chips(results, count):
        return torch.tensor([results[i].deltas for i in range(count)], dtype=torch.float32, device=device).view(-1, 4)

    chips = torch.zeros(q["allowed"].shape, device=device)
    chips[line, q["answer"]] = final_chips(results, len(setups))[q["hand"], q["seat"]]
    chips[which, other] = final_chips(other_results, len(hands)).gather(1, q["seat"][which, None])[:, 0]
    return {"states": q["states"], "masks": q["allowed"], "actions": q["answer"], "tile": q["tile"],
            "giver": q["giver"], "rule": q["rule"], "game": q["hand"], "seat": q["seat"], "chips": chips}


# ---------------------------------------------------------------------------
# Step 3: learn
# ---------------------------------------------------------------------------
def learn_what_pays(model, head, rows, test, temperature=5.0, sureness=2.0, epochs=12, lr=1e-3, minibatch=4096):
    """Teach this head of the network (nothing else) what the answers bring. Afterwards its scores ARE its guess of
    the chips, compared with the other answers to the same question.
    Most of a result is luck, but luck has no pattern, and the guess with the smallest squared error is the average.
    sureness: how much more likely the better answer is when the bot tries things out in PPO, at this temperature.
        1 chip better = e^sureness times as likely (about 7 times), 2 chips = 7 x 7 times, and so on.
    test: rows from other hands. The weights with the smallest error there are kept."""
    for name, weight in model.named_parameters():
        weight.requires_grad_(name.startswith(head + "."))
    learner = getattr(model, head)
    optimizer = torch.optim.Adam(learner.parameters(), lr=lr)

    def error(log_probs, rows):
        """How far the guesses are from the results. Only differences between the answers to one question count."""
        allowed = rows["masks"]
        wrong = (log_probs / sureness - rows["chips"]) * allowed
        average = wrong.sum(1, keepdim=True) / allowed.sum(1, keepdim=True)
        return ((wrong - average) * allowed).square().sum(1).mean()

    old = all_log_probs(model, test, temperature)
    # The error of "every answer brings the same". (Or 1: in a tiny test maybe nobody ever wins a chip.)
    no_idea = error(torch.zeros_like(old), test).item() or 1
    best, best_weights = error(old, test).item(), {k: v.clone() for k, v in learner.state_dict().items()}
    print(f"  before, on hands it doesn't learn from: explains {1 - best / no_idea:+.2%} of the differences", flush=True)
    for epoch in range(1, epochs + 1):
        # Smaller and smaller steps, so that in the end the luck in a few batches can't push the weights around.
        optimizer.param_groups[0]["lr"] = lr * (1 - (epoch - 1) / epochs)
        for pick in torch.randperm(len(rows["masks"]), device=rows["masks"].device).split(minibatch):
            part = some_rows(rows, pick)
            loss = error(torch.log_softmax(choice_scores(model, part) / temperature, dim=1), part)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        new = all_log_probs(model, test, temperature)
        result, (gain, margin) = error(new, test).item(), chips_gained(test, new, old)
        print(f"  epoch {epoch:2d}: explains {1 - result / no_idea:+.2%}, its new favourites bring {gain:+.3f} "
              f"(+/- {margin:.3f}) chips per question", flush=True)
        if result < best:
            best, best_weights = result, {k: v.clone() for k, v in learner.state_dict().items()}
    learner.load_state_dict(best_weights)


def chips_gained(rows, new, old):
    """What the favourite answers of `new` bring compared with those of `old`, in chips per question, with a 95%
    margin. new, old: a number for every answer, the highest is the favourite. Questions from one hand share its luck,
    so the margin comes from the spread between whole hands."""
    chips = rows["chips"]
    gain = (chips.gather(1, new.argmax(1, keepdim=True)) - chips.gather(1, old.argmax(1, keepdim=True)))[:, 0]
    hand = torch.unique(rows["game"], return_inverse=True)[1]          # 0, 1, 2, ... without gaps
    total = torch.zeros(int(hand.max()) + 1, device=gain.device).index_add_(0, hand, gain - gain.mean())
    return gain.mean().item(), 1.96 * total.square().sum().sqrt().item() / len(gain)
