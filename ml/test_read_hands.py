"""Tests for ml/read_hands.py and ml/train_reader.py.   Run:  python -m pytest ml/test_read_hands.py -q"""

import numpy as np
import pytest
import torch

from engine.imagine import deal_unseen, hidden_hand_sizes, imagined_game, unseen_tiles
from engine.test_imagine import discard_decisions, position
from engine.view import view_for
from ml import train_reader
from ml.encode import NUM_PLANES, encode, encode_many
from ml.model import build_model, load_model
from ml.packed import unpack_states
from ml.read_hands import READER_PLANES, network_scores, opponents_chairs, read_hands, reader_chances
from ml.train_reader import check, examples_from, make_question, surprise


def small_reader(know_nothing=False):
    torch.manual_seed(0)
    reader = build_model("suitgrid", READER_PLANES, channels=16, blocks=1).eval()
    if know_nothing:                                                  # every tile gets the same score: 0
        for weight in reader.parameters():
            torch.nn.init.zeros_(weight)
    return reader


def test_the_grid_from_an_opponents_chair_is_what_that_opponent_sees():
    for i, (game, view) in enumerate(discard_decisions(range(600, 612), wild=0.2)):
        if i % 7:
            continue
        grids, timing = opponents_chairs(view)
        for k in (1, 2, 3):
            seat = (view.seat + k) % 4
            real, _ = encode(view_for(game, seat))
            assert (grids[k - 1][:4] == 0).all()                      # the hand is left empty
            assert torch.equal(grids[k - 1][4:36], real[4:36].float())    # discards and sets
            assert torch.equal(grids[k - 1][40:], real[40:].float())      # winds, wall, bonus, dealer
            for player in range(4):
                pile = [d.tile for d in game.players[(seat + player) % 4].discards]
                for tile in range(34):
                    last = max((n + 1 for n, t in enumerate(pile) if t == tile), default=0)
                    assert timing[k - 1, player, tile] == last
            newest = max((d for p in game.players for d in p.discards), key=lambda d: d.turn, default=None)
            assert newest is None or timing[k - 1, 4, newest.tile] == 12


def test_guessed_hands_fit_the_unseen_tiles():
    rng = np.random.default_rng(0)
    for number in (0, 15, 35):                                        # early, middle and late in a hand
        _, view = position(620, number)
        hands = read_hands(view, small_reader(), 30, rng)
        assert (hands.sum(axis=2) == hidden_hand_sizes(view)).all()
        assert (hands.sum(axis=1) <= unseen_tiles(view)[0]).all()


def test_a_reader_that_knows_nothing_deals_at_random():
    """With equal scores for all tiles the reader must do the same as dealing at random: every
    opponent holds each tile in proportion to the copies that are unseen."""
    _, view = position(630, 20)
    hands = read_hands(view, small_reader(know_nothing=True), 3000, np.random.default_rng(0))
    counts = np.array(unseen_tiles(view)[0])
    for player, size in enumerate(hidden_hand_sizes(view)):
        assert np.abs(hands[:, player].mean(axis=0) - counts * size / counts.sum()).max() < 0.06


def test_no_peeking():
    """Change the hidden tiles of a real game: the player sees the same, so the guesses are the same."""
    reader = small_reader()
    for number in (5, 25, 40):
        game, view = position(640, number)
        other_game = imagined_game(view, *deal_unseen(view, np.random.default_rng(0)))
        assert other_game.players[(view.seat + 1) % 4].hand != game.players[(view.seat + 1) % 4].hand
        same_view = view_for(other_game, view.seat)
        assert np.array_equal(read_hands(view, reader, 5, np.random.default_rng(1)),
                              read_hands(same_view, reader, 5, np.random.default_rng(1)))


def test_network_scores_are_the_networks_own_scores():
    """Many grids at once, in pieces and with short numbers: the scores stay (almost) the same."""
    torch.manual_seed(0)
    network = build_model("suitgrid", NUM_PLANES, channels=16, blocks=1).eval()
    states, masks = encode_many([position(645, number)[1] for number in (3, 9, 27)])
    assert torch.allclose(network_scores(network, states, masks, chunk=2)[masks], network(states, masks)[masks], atol=0.02)


def some_examples(seeds):
    """Every 9th position of these hands, as training examples."""
    return [torch.cat(column) for column in zip(*[
        examples_from(game, view) for i, (game, view) in enumerate(discard_decisions(seeds, wild=0.1)) if i % 9 == 0])]


def test_training_questions():
    packed, timing, answers, left = some_examples(range(650, 660))
    grids = unpack_states(packed)
    states, possible, now_left, wanted = make_question(grids, timing, answers, left)
    n = len(answers)
    size = (answers >= 0).sum(dim=1)
    whole_hand = torch.zeros(n, 34).scatter_add_(1, answers.long().clamp(min=0), (answers >= 0).float())
    shown = states[:, :4].sum(dim=1)                                   # lines 0-3 count the copies filled in
    missing = (states[:, -1, 0] * 25).round()
    assert torch.allclose(shown + wanted * missing[:, None], whole_hand)      # shown + asked = the hand
    assert (shown.sum(dim=1) + missing == size).all() and (missing >= 1).all()
    assert torch.allclose(wanted.sum(dim=1), torch.ones(n))
    assert possible[wanted > 0].all()                                  # the right answers are never ruled out
    assert torch.equal(now_left, left - shown)
    assert torch.equal(states[:, 36:40].sum(dim=1), 4 - now_left)      # lines 36-39: copies that are gone


def test_examples_are_what_the_reader_gets_later():
    """Training and use must build the same input: fill in the first opponent's hand by hand."""
    game, view = position(661, 12)
    packed, timing, answers, left = examples_from(game, view)
    grids, same_timing = opponents_chairs(view)
    assert torch.allclose(unpack_states(packed), grids, atol=1e-3) and torch.equal(timing, same_timing)
    assert left[0].tolist() == unseen_tiles(view)[0]
    # The opposite player can't have what the next player holds.
    next_hand = torch.zeros(34).scatter_add_(0, answers[0][answers[0] >= 0].long(), torch.ones(int((answers[0] >= 0).sum())))
    assert torch.equal(left[1], left[0] - next_hand)


def test_the_reader_learns():
    """End to end on a tiny scale: after a few training steps, the real tiles are less of a surprise
    than with dealing at random, also on hands it has not seen. (Only a few steps: with so little
    data it soon starts to learn the examples by heart.)"""
    train, test = some_examples(range(700, 760)), some_examples(range(800, 815))
    torch.manual_seed(0)
    reader = build_model("suitgrid", READER_PLANES, channels=16, blocks=1)
    optimizer = torch.optim.Adam(reader.parameters(), lr=3e-3)
    for _ in range(50):
        picked = torch.randint(len(train[0]), (128,))
        packed, timing, answers, left = [column[picked] for column in train]
        states, possible, left, wanted = make_question(unpack_states(packed), timing, answers, left)
        loss = surprise(reader_chances(reader(states, possible), left), wanted).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ours, at_random = check(reader.eval(), test, "cpu")
    assert ours < at_random - 0.015, (ours, at_random)


def test_training_carries_on_after_a_crash(tmp_path, monkeypatch):
    """The whole command on a tiny scale. It stops in the middle of pass 2, and the same command
    then does only passes 2 and 3."""
    bot = build_model("suitgrid", 49, channels=16, blocks=1)
    torch.save({"state_dict": bot.state_dict(), "num_planes": 49, "model_type": "suitgrid",
                "size": {"channels": 16, "blocks": 1}}, tmp_path / "bot.pt")
    out = tmp_path / "reader.pt"
    command = ["--bot", str(tmp_path / "bot.pt"), "--hands", "3", "--test-hands", "2", "--channels", "16", "--blocks", "1",
               "--passes", "3", "--batch", "16", "--device", "cpu", "--out", str(out)]
    passes = []

    def check_or_crash(model, data, device):
        passes.append(len(passes) + 1)
        if passes == [1, 2]:
            raise KeyboardInterrupt                                    # as if the PC went off
        return check(model, data, device)

    monkeypatch.setattr(train_reader, "check", check_or_crash)
    with pytest.raises(KeyboardInterrupt):
        train_reader.main(command)
    train_reader.main(command)
    assert passes == [1, 2, 3, 4]                                      # pass 1, the crash, then passes 2 and 3
    _, view = position(620, 5)
    assert read_hands(view, load_model(str(out)), 2, np.random.default_rng(0)).sum() == 2 * sum(hidden_hand_sizes(view))
    with pytest.raises(SystemExit, match="other settings"):            # never mix two different runs
        train_reader.main(command + ["--lr", "0.5"])
