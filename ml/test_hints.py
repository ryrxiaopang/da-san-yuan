"""Tests for ml/train_hints.py and HintNet.   Run:  python -m pytest ml/test_hints.py -q"""

import dataclasses

import numpy as np
import pytest
import torch

from engine.game import Game
from ml import train_hints
from ml.discard_values import DEALT_IN, WON
from ml.encode import NUM_PLANES
from ml.model import HINTS, VALUE_SCALE, HintNet
from ml.packed import unpack_states
from ml.playouts import favourite_tile, input_grids, play_to_the_end
from ml.test_encode import views_from_a_hand
from ml.test_playouts import small_bot
from ml.train_hints import (NOT_IN_HAND, Position, answers_from, better_answers, check, collect, loss_of, new_hint_net,
                            play_out, swap_suits)


@pytest.fixture(scope="module")
def bot(tmp_path_factory):
    return small_bot(tmp_path_factory.mktemp("bot"), claims="network", seed=6)


def test_the_bots_own_discard_ends_like_the_real_hand(bot):
    """The playouts use the real hidden tiles. So the hand in which the player throws what the bot really threw
    must end exactly like the real hand did, for every position."""
    positions, real_games = [], []

    def keep_some(game, view):
        if view.wall_left % 7 == 0:
            positions.append(Position(game, view))
            real_games.append(game)

    play_to_the_end([Game(seed=seed, dealer=seed % 4) for seed in range(6)], bot, at_discard=keep_some)
    assert len(positions) > 20
    results, turns, next_turns, later = play_out(positions, bot, np.random.default_rng(0))
    for position, game, (chips, ending, tai, _, _) in zip(positions, real_games, results):
        view = position.view
        assert chips[favourite_tile(bot, view)] == game.result.deltas[view.seat]
        assert (ending[favourite_tile(bot, view)] == WON) == (game.result.winner == view.seat)
        assert tai[favourite_tile(bot, view)] == (game.result.score.tai if game.result.winner == view.seat else 0)
        assert [tile for tile in range(34) if ending[tile] != NOT_IN_HAND] == sorted(set(view.hand))
    # The later positions: the same player, further on in a hand that began in the same way.
    starts = {(tuple(p.view.history), p.view.seat) for p in positions}
    assert len(later) > 10
    for position in later:
        history = tuple(position.view.history)
        assert any((history[:n], position.view.seat) in starts for n in range(len(history)))
    # The later turns of every hand, in order: the same player throws one of their tiles.
    assert turns.sum() == len(next_turns) > 100 and not turns[results[:, 1] == NOT_IN_HAND].any()
    next_turns = iter(next_turns)
    for position, how_many in zip(positions, turns):
        for tile in sorted(set(position.view.hand)):
            seen_before = len(position.view.history)
            for _ in range(how_many[tile]):
                game, view = next(next_turns)
                assert view.history[len(position.view.history)].tile == tile and view.seat == position.view.seat
                assert len(view.history) > seen_before and game.log[len(view.history)].tile in view.hand
                seen_before = len(view.history)


def test_the_answers_add_up_to_the_chips():
    results = torch.zeros(1, 5, 34, dtype=torch.int8)
    results[0, 1] = NOT_IN_HAND
    results[0, :, 3] = torch.tensor([48, WON, 4, 0, 1])               # I win 48 chips with 4 tai, and the tile was ponged
    results[0, :, 7] = torch.tensor([-32, DEALT_IN, 0, 1, 0])         # this tile makes someone win 32 chips from me
    answers, in_hand = answers_from(results)
    said = {name: (answers[0, i, 3].item(), answers[0, i, 7].item()) for i, name in enumerate(HINTS)}
    nothing = {"paid": (0, 0), "paid_rate": (0, 0), "draw_rate": (0, 0)}
    assert said == nothing | {"won": (48 / VALUE_SCALE, 0), "dealt_in": (0, -32 / VALUE_SCALE), "win_rate": (1, 0),
                              "deal_in_rate": (0, 1), "deal_in_now": (0, 1), "pong_rate": (1, 0), "tai": (pytest.approx(0.8), 0)}
    assert in_hand[0].nonzero().flatten().tolist() == [3, 7]


def test_a_new_hint_net_knows_what_the_bot_knows(bot):
    """Same body, but it says 0 about everything until it is trained."""
    hint_net, _ = new_hint_net(bot, dropout=0.0)
    states = torch.rand(2, NUM_PLANES, 34)
    assert torch.equal(hint_net.blocks[0].conv1.weight, bot.model.blocks[0].conv1.weight)
    assert torch.equal(hint_net.eval()(states), torch.zeros(2, len(HINTS), 34))


def test_swapped_suits_are_the_same_hand_in_other_tiles(monkeypatch):
    """Swap the tiles of a real position by hand (suits change places, 1 becomes 9), and the grid must be the swapped grid."""
    def swapped(tile):                                       # characters -> dots -> bamboo -> characters, numbers turned round
        return tile if tile is None or tile >= 27 else (tile // 9 + 1) % 3 * 9 + 8 - tile % 9

    views = [view for _, view in views_from_a_hand(seed=4)]
    others = [dataclasses.replace(
        view, hand=[swapped(t) for t in view.hand], last_discard=swapped(view.last_discard), drawn=swapped(view.drawn),
        discards=[[swapped(t) for t in tiles] for tiles in view.discards], melds=[[swapped(t) for t in tiles] for tiles in view.melds],
        legal=[dataclasses.replace(a, tile=swapped(a.tile)) for a in view.legal]) for view in views]
    grids = input_grids(views)
    # rand() decides: first which suit goes where (here: dots get the characters, ...), then whether the numbers are turned round.
    lots = iter([torch.tensor([[0.2, 0.3, 0.1]]).expand(len(views), 3), torch.zeros(len(views), 1, 1)])
    monkeypatch.setattr(torch, "rand", lambda *shape, **_: next(lots))
    answers = grids[:, :10] * 1.0
    states, answers, in_hand = swap_suits(grids, answers, grids[:, 0] > 0)
    assert torch.equal(states, input_grids(others)) and not torch.equal(states, grids)
    assert torch.equal(answers, states[:, :10]) and torch.equal(in_hand, states[:, 0] > 0)


def test_the_loss_counts_shared_luck_less():
    """With weight 1 it is the ordinary squared error. An error that is the same for all discards only counts `shared_weight`."""
    torch.manual_seed(0)
    numbers, answers = torch.randn(3, 10, 34), torch.randn(3, 10, 34)
    in_hand = torch.rand(3, 34) < 0.4
    ordinary = torch.stack([((numbers - answers)[i][:, in_hand[i]] ** 2).mean() for i in range(3)]).mean()
    assert loss_of(numbers, answers, in_hand, shared_weight=1).item() == pytest.approx(ordinary.item(), rel=1e-5)
    all_too_high = torch.where(in_hand[:, None], answers + 2.0, answers + 99.0)     # not in hand: ignored
    assert loss_of(all_too_high, answers, in_hand, shared_weight=0.1).item() == pytest.approx(0.1 * 4, rel=1e-5)


def test_it_learns_the_average_of_lucky_and_unlucky_results():
    """Two positions, each with many different endings. The network can't know which one comes, so it should
    end up with the average, and see which discard is better."""
    torch.manual_seed(0)
    states = torch.zeros(2, NUM_PLANES, 34)
    states[0, 0, [1, 2]] = 1
    states[1, 0, [1, 2]] = 1
    states[1, 40, 5] = 1
    average = torch.tensor([[8.0, -4.0], [0.0, 12.0]])           # chips of tile 1 and tile 2, in the two positions
    hint_net = HintNet(NUM_PLANES, channels=16, blocks=1)
    optimizer = torch.optim.Adam(hint_net.parameters(), lr=3e-3)
    for _ in range(300):
        which = torch.randint(2, (128,))
        results = torch.zeros(128, 5, 34, dtype=torch.int8)
        results[:, 1] = NOT_IN_HAND
        lucky = 16 * (torch.randint(2, (128, 1)) * 2 - 1)            # 16 chips more or less, by luck
        results[:, 0, 1:3] = (average[which] + lucky).to(torch.int8)
        results[:, 1, 1:3] = WON
        loss = loss_of(hint_net(states[which]), *answers_from(results))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    said = hint_net(states)[:, :3].sum(dim=1)[:, 1:3] * VALUE_SCALE
    assert torch.allclose(said, average, atol=3.0), said


def test_the_whole_command(tmp_path, monkeypatch, bot):
    """On a tiny scale. Run again, it uses the positions it has already collected."""
    small_bot(tmp_path, claims="network", seed=6)                      # saves small.pt
    command = ["--bot", f"net:{tmp_path / 'small.pt'}", "--hands", "12", "--test-hands", "6", "--part", "6", "--passes", "1",
               "--batch", "8", "--device", "cpu", "--out", str(tmp_path / "hints.pt")]
    train_hints.main(command)
    assert {file.name for file in tmp_path.glob("hints_data_*")} == {"hints_data_test.pt", "hints_data_0.pt", "hints_data_1.pt"}
    monkeypatch.setattr(train_hints, "collect_all", None)              # collecting again would crash
    train_hints.main(command)
    saved = torch.load(tmp_path / "hints.pt")
    hint_net = HintNet(saved["num_planes"], **saved["size"])
    hint_net.load_state_dict(saved["state_dict"])
    test = torch.load(tmp_path / "hints_data_test.pt")["columns"]
    assert check(hint_net.eval(), test, "cpu")["loss"] == pytest.approx(saved["check"]["loss"])
    with pytest.raises(SystemExit, match="other settings"):
        train_hints.main(command + ["--keep", "0.5"])


def test_the_network_only_sees_what_the_player_sees(tmp_path):
    """What is stored for the network is the ordinary grid of a player's view, with the right hand in it."""
    small_bot(tmp_path, claims="network", seed=6)
    states, results, turns, favourites, next_states, next_tiles, next_now = collect((f"net:{tmp_path / 'small.pt'}", 3, 2, 0.3))
    grids = unpack_states(states)
    assert grids.shape[1:] == (NUM_PLANES, 34) and len(grids) == len(results) == len(favourites) > 20
    assert torch.equal(grids[:, 0] > 0, results[:, 1] != NOT_IN_HAND)                # line 0 = the tiles in my hand
    assert (results[:, 1].gather(1, favourites[:, None]) != NOT_IN_HAND).all()
    assert turns.sum() == len(next_states) == len(next_tiles) == len(next_now) > 100
    assert (unpack_states(next_states)[:, 0].gather(1, next_tiles[:, None].long()) == 1).all()         # the tile thrown was in the hand


def test_better_answers_look_at_the_next_turns():
    """Two hands were played out: tile 3 (2 more turns, then a win of 16 chips) and tile 7 (over at once: -32, a winning tile)."""
    results = torch.zeros(1, 5, 34, dtype=torch.int8)
    results[0, 1] = NOT_IN_HAND
    results[0, :, 3] = torch.tensor([16, WON, 3, 0, 1])
    results[0, :, 7] = torch.tensor([-32, DEALT_IN, 0, 1, 0])
    turns = torch.zeros(1, 34, dtype=torch.int8)
    turns[0, 3] = 2
    next_tiles, next_now = torch.tensor([5, 6], dtype=torch.int8), torch.tensor([[0, 1], [0, 0]], dtype=torch.int8)
    data = [None, results, turns, None, torch.zeros(2, 205, dtype=torch.uint8), next_tiles, next_now]
    ends, _ = answers_from(results)

    def says(states):                                        # a "network": 0.4 for everything about tile 5, 0.8 about tile 6
        numbers = torch.zeros(len(states), len(HINTS), 34)
        numbers[:, :, 5], numbers[:, :, 6] = 0.4, 0.8
        return numbers

    answers, next_answers = better_answers(says, data, ends, 0.5, "cpu")
    won = HINTS.index("won")                                 # the end: 16 chips = 1.0
    assert next_answers[:, won].tolist() == pytest.approx([0.5 * 0.8 + 0.5 * 1.0, 1.0])
    assert answers[0, won, 3].item() == pytest.approx(0.5 * 0.4 + 0.5 * 0.9)
    assert torch.equal(answers[0, :, 7], ends[0, :, 7])      # nothing came after it, so the end is all there is
    pong = HINTS.index("pong_rate")                          # whether a tile was ponged is known at once
    assert answers[0, pong, 3] == 1 and next_answers[:, pong].tolist() == [1, 0]
    answers, next_answers = better_answers(says, data, ends, 1.0, "cpu")
    assert torch.equal(answers, ends) and next_answers[:, won].tolist() == [1, 1]
