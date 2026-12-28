"""Tests for ml/both_ways.py: playing questions out both ways, and learning from it.

Run:  python -m pytest ml/test_both_ways.py -q"""

import pytest
import torch

from bots.network_bot import NetworkBot
from ml.both_ways import chips_gained, learn_what_pays, play_both_ways
from ml.decisions import PASS_CHOICE, PONG_CHOICE
from ml.encode import NUM_PLANES
from ml.model import build_model, load_model
from ml.packed import unpack_states
from ml.tables import NetSeat, Tables
from ml.train_ppo import all_log_probs, some_rows
from tools import analyze_claims

FIRST = 7_000_000                   # practice walls
TINY = {"channels": 16, "blocks": 1}


def save_network(path, **heads):
    torch.manual_seed(1)
    model = build_model("suitgrid", NUM_PLANES, **heads, **TINY)
    torch.save({"num_planes": NUM_PLANES, "model_type": "suitgrid", "size": TINY, **heads, "claim_rule": "balanced",
                "state_dict": model.state_dict()}, path)
    return str(path)


class HalfGreedy(NetworkBot):
    """An untrained network never wins a hand, and then every answer brings 0 chips. So in these tests GreedyBot picks
    the tiles to throw. The network still answers all questions about pongs and kongs."""

    def answer(self, view, question):
        return super().answer(view, question) if question.is_claim() else self.greedy.choose_discard(view)


def play(path, deals, workers=0):
    """These deals with four copies of HalfGreedy."""
    bot = NetworkBot(path)

    def answers(q):                                        # (for a discard, `rule` is the tile GreedyBot would throw)
        network = bot.favourites(unpack_states(q["states"]), q["allowed"], q["tile"], q["giver"])
        return torch.where(q["allowed"][:, PASS_CHOICE], network, q["rule"])

    tables = Tables(workers)
    rows = play_both_ways(tables, NetSeat(rule="balanced", compare=True), answers, deals, "cpu")
    tables.close()
    return rows


def test_every_answer_brings_what_the_real_game_brings(tmp_path, monkeypatch):
    """tools/analyze_claims.py does it the simple, slow way: it copies the game at every question and plays each copy
    to the end. All chips must be the same."""
    path = save_network(tmp_path / "m.pt", claim_head=True)
    rows = play(path, range(FIRST, FIRST + 12))
    order = torch.argsort(rows["game"], stable=True)                   # hand by hand, and in playing order
    monkeypatch.setattr(analyze_claims, "make_bot", lambda name, path: HalfGreedy(path))
    records = analyze_claims.study((FIRST, 12, path))
    assert len(records) == len(order) > 30
    tried = 0
    for record, i in zip(records, order.tolist()):
        assert (record["deal"] - FIRST, record["seat"]) == (rows["game"][i], rows["seat"][i])
        assert (record["network"], record["balanced"]) == (rows["actions"][i], rows["rule"][i])
        assert set(record["chips"]) == set(rows["masks"][i].nonzero()[:, 0].tolist())
        for choice, chips in record["chips"].items():
            assert chips == rows["chips"][i, choice]
        tried += len(record["chips"]) - 1
    assert tried >= len(records) and (rows["chips"][~rows["masks"]] == 0).all()
    mine = rows["chips"].gather(1, rows["actions"][:, None])           # the other answer often changes how the hand ends
    assert ((rows["chips"] != mine) & rows["masks"]).any(dim=1).float().mean() > 0.3


def test_worker_processes_give_the_same_rows(tmp_path):
    path = save_network(tmp_path / "m.pt", claim_head=True)
    alone, together = (play(path, range(FIRST + 20, FIRST + 26), workers) for workers in (0, 2))
    alone, together = (some_rows(rows, torch.argsort(rows["game"], stable=True)) for rows in (alone, together))
    assert all(torch.equal(alone[name], together[name]) for name in alone)


def lesson(tmp_path):
    """Real questions, but made-up results: ponging a tile from the next player brings 6 chips more than passing,
    ponging anybody else's tile 6 chips less. On top of that every question has its own luck, the same for all answers."""
    path = save_network(tmp_path / "m.pt", claim_head=True)
    rows = play(path, range(FIRST + 30, FIRST + 90))
    rows = some_rows(rows, rows["masks"][:, PONG_CHOICE])
    luck = torch.randn(len(rows["tile"]), generator=torch.Generator().manual_seed(0)) * 20
    rows["chips"] = rows["masks"] * luck[:, None]
    rows["chips"][:, PONG_CHOICE] += torch.where(rows["giver"] == 1, 6.0, -6.0)
    return load_model(path), rows


def test_the_head_learns_which_answers_pay(tmp_path):
    model, rows = lesson(tmp_path)
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    torch.manual_seed(0)
    learn_what_pays(model, "claim_head", rows, rows, sureness=0.5, epochs=20, lr=1e-2, minibatch=64)
    new = all_log_probs(model, rows, 5.0)
    good = rows["giver"] == 1
    assert (new.argmax(1) == torch.where(good, PONG_CHOICE, PASS_CHOICE)).float().mean() > 0.95
    # 6 chips better at sureness 0.5: now it pongs about e^3 times as often as it passes, or the other way round.
    odds = new[:, PONG_CHOICE] - new[:, PASS_CHOICE]
    assert odds[good].mean() == pytest.approx(3, abs=0.4) and odds[~good].mean() == pytest.approx(-3, abs=0.4)
    changed = {name for name, weight in model.state_dict().items() if not torch.equal(weight, before[name])}
    assert changed and all(name.startswith("claim_head.") for name in changed)


def test_nothing_changes_if_other_hands_say_the_opposite(tmp_path):
    model, rows = lesson(tmp_path)
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    learn_what_pays(model, "claim_head", rows, dict(rows, chips=-rows["chips"]), epochs=3, lr=1e-2, minibatch=64)
    assert all(torch.equal(weight, before[name]) for name, weight in model.state_dict().items())


def test_chips_gained_counts_whole_hands():
    """Hand 7: two questions where the new answer brings 3 chips more. Hand 9: one question with the same answer."""
    rows = {"chips": torch.tensor([[0., 3.], [-1., 2.], [5., 0.]]), "game": torch.tensor([7, 7, 9])}
    old, new = torch.tensor([[1., 0.]] * 3), torch.tensor([[0., 1.], [0., 1.], [1., 0.]])
    gain, margin = chips_gained(rows, new, old)
    assert gain == pytest.approx(2)                                    # (3 + 3 + 0) / 3
    assert margin == pytest.approx(1.96 * (2 ** 2 + 2 ** 2) ** 0.5 / 3)         # the hands are 1 + 1 above and 2 below
