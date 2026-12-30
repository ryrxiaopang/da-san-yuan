"""Tests for ml/hints.py, ml/train_hints.py and the two hint networks.   Run:  python -m pytest ml/test_hints.py -q"""

import dataclasses

import numpy as np
import pytest
import torch

from engine.game import Game
from ml import playouts, train_hints
from ml.discard_values import DEALT_IN, WON, discard_values
from ml.encode import NUM_PLANES
from ml.hints import SWAPS, TILE_LINES, ask, load_hint_net, quick_values
from ml.model import HINT_NETS, HINTS, VALUE_SCALE, EqualHintNet, HintNet
from ml.packed import unpack_states
from ml.playouts import favourite_tile, input_grids, play_to_the_end
from ml.test_encode import views_from_a_hand
from ml.test_playouts import small_bot
from ml.test_views import without_names
from ml.train_hints import (LATER_SHARE, NOT_IN_HAND, Position, answers_from, better_answers, check, collect, loss_of, new_hint_net,
                            play_out, swap_suits)
from ml.views import PLACE, random_views, show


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
    # The later positions, a fixed share of all later moments: the same player, further on in a hand that began in the same way.
    starts = {(tuple(p.view.history), p.view.seat) for p in positions}
    assert len(later) > 10 and len(later) / len(next_turns) == pytest.approx(LATER_SHARE, rel=0.5)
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


@pytest.mark.parametrize("kind", ["suitgrid", "equalviews"])
def test_a_new_hint_net_knows_what_the_bot_knows(tmp_path, kind):
    """Same type and same body, but it says 0 about everything until it is trained."""
    bot = small_bot(tmp_path, claims="network", seed=6, model_type=kind)
    hint_net, its_kind, size = new_hint_net(bot, dropout=0.0)
    assert (its_kind, size) == (kind, {"channels": 16, "blocks": 1}) and isinstance(hint_net, HINT_NETS[kind])
    states = torch.rand(2, NUM_PLANES, 34)
    assert torch.equal(hint_net.blocks[0].conv1.weight, bot.model.blocks[0].conv1.weight)
    assert torch.equal(hint_net.eval()(states), torch.zeros(2, len(HINTS), 34))


def test_swapped_suits_are_the_same_hand_in_other_tiles():
    """Swap the tiles of real positions by hand, in all 12 ways. Their grids must be the swapped grids."""
    views = [view for _, view in views_from_a_hand(seed=4)]
    grids, versions = input_grids(views), []
    for way in SWAPS:
        new_name = {old: new for new, old in enumerate(way.tolist())} | {None: None}
        others = [dataclasses.replace(
            view, hand=[new_name[t] for t in view.hand], last_discard=new_name[view.last_discard], drawn=new_name[view.drawn],
            discards=[[new_name[t] for t in tiles] for tiles in view.discards], melds=[[new_name[t] for t in tiles] for tiles in view.melds],
            legal=[a._replace(tile=new_name[a.tile]) for a in view.legal]) for view in views]
        version = grids.clone()
        version[:, :TILE_LINES] = grids[:, :TILE_LINES, way]
        assert torch.equal(version, input_grids(others))
        versions.append(version)
    assert len({tuple(way.tolist()) for way in SWAPS}) == 12 and torch.equal(versions[0], grids)
    # Training uses all of them, and the answers move along with the tiles.
    torch.manual_seed(0)
    states, answers, in_hand = swap_suits(grids, grids[:, :10] * 1.0, grids[:, 0] > 0)
    used = [[torch.equal(state, version[i]) for version in versions].index(True) for i, state in enumerate(states)]
    assert len(set(used)) > 8
    assert torch.equal(answers, states[:, :10]) and torch.equal(in_hand, states[:, 0] > 0)


def test_quick_values_are_the_same_for_the_same_hand_in_other_tiles(monkeypatch):
    """ask() averages over all 12 versions of a hand, so it must say the same about each of them."""
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: False)            # no small rounding differences
    torch.manual_seed(0)
    hint_net = HintNet(NUM_PLANES, channels=16, blocks=1).eval()
    grids = input_grids([view for _, view in views_from_a_hand(seed=4)][:10])
    way = SWAPS[7]
    version = grids.clone()
    version[:, :TILE_LINES] = grids[:, :TILE_LINES, way]
    assert torch.allclose(ask(hint_net, version), ask(hint_net, grids)[:, :, way], atol=1e-5)
    assert not torch.allclose(hint_net(version), hint_net(grids)[:, :, way], atol=1e-3)


def test_the_equal_hint_net_needs_only_one_look(monkeypatch):
    """EqualHintNet says the same about a table in all 2,304 equal views, whatever its weights are. HintNet doesn't."""
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: False)            # no small rounding differences
    grids = torch.cat([input_grids([view for _, view in views_from_a_hand(seed=seed)]) for seed in (4, 5, 6)])
    torch.manual_seed(0)
    view = random_views(len(grids))
    seen, _, _ = show(grids, grids[:, 0] > 0, None, view)                          # the same tables in other views
    for kind, network in HINT_NETS.items():
        hint_net = network(NUM_PLANES, channels=16, blocks=1).eval()
        with torch.no_grad():
            plain = hint_net(grids)
            there = hint_net(seen).gather(2, PLACE[view][:, None].expand(-1, len(HINTS), -1))                   # back to the real tiles
        same = torch.allclose(without_names(there.flatten(0, 1)), without_names(plain.flatten(0, 1)), rtol=1e-4, atol=1e-4)
        assert same == (kind == "equalviews")
        assert plain.std(dim=2).min() > 0.001                                      # it does say something else about every tile
        if same:
            assert torch.equal(ask(hint_net, grids), plain)


def test_quick_values_look_like_the_exact_ones(bot):
    """The same kind of list as discard_values() gives, with everything that can be known without playing."""
    torch.manual_seed(0)
    hint_net = HintNet(NUM_PLANES, channels=16, blocks=1).eval()
    positions = views_from_a_hand(seed=4)[::5]
    middle = positions[len(positions) // 2][1].wall_left
    hint_net.margins = [{"wall_left": middle, "value": 2.0, "gap": 0.05}, {"wall_left": 0, "value": 3.0, "gap": 99.0}]
    verdicts = {True: set(), False: set()}
    for game, view in positions:
        favourite = favourite_tile(bot, view)
        quick, exact = quick_values(view, hint_net, favourite), discard_values(view, bot, None, worlds=2)
        assert {(v.tile, v.shanten, v.useful, v.favourite) for v in quick} == {(v.tile, v.shanten, v.useful, v.favourite) for v in exact}
        early = view.wall_left >= middle
        # The bot's favourite is the best one, unless another tile is clearly better.
        own = next(v for v in quick if v.favourite)
        highest = max(v.chips for v in quick)
        assert quick[0].chips == (highest if highest - own.chips > (0.05 if early else 99) else own.chips)
        assert quick[0].verdict == "best" and quick[0].gap == 0
        assert [v.gap for v in quick[1:]] == sorted(v.gap for v in quick[1:])
        for v in quick:
            assert v.chips == pytest.approx(v.won + v.dealt_in + v.paid) and v.chips == pytest.approx(quick[0].chips - v.gap)
            assert v.gap == pytest.approx(v.gap_won + v.gap_dealt_in + v.gap_paid)
            assert 0 <= v.win_rate <= 1 and 0 <= v.pong_rate <= 1 and 0 <= v.win_tai <= 5
            assert v.margin == (2.0 if early else 3.0)
            verdicts[early].add(v.verdict)
        two = sorted(set(view.hand))[:2]
        assert {v.tile for v in quick_values(view, hint_net, tiles=two)} == set(two)
        with pytest.raises(TypeError):                                             # no peeking: only what a player sees
            quick_values(game, hint_net)
    assert "clearly worse" in verdicts[True] and verdicts[False] == {"best", "too close to call"}


def test_the_loss_counts_shared_luck_less():
    """With weight 1 it is the ordinary squared error. An error that is the same for all discards only counts `shared_weight`."""
    torch.manual_seed(0)
    numbers, answers = torch.randn(3, 10, 34), torch.randn(3, 10, 34)
    in_hand = torch.rand(3, 34) < 0.4
    ordinary = torch.stack([((numbers - answers)[i][:, in_hand[i]] ** 2).mean() for i in range(3)]).mean()
    assert loss_of(numbers, answers, in_hand, shared_weight=1).item() == pytest.approx(ordinary.item(), rel=1e-5)
    all_too_high = torch.where(in_hand[:, None], answers + 2.0, answers + 99.0)     # not in hand: ignored
    assert loss_of(all_too_high, answers, in_hand, shared_weight=0.1).item() == pytest.approx(0.1 * 4, rel=1e-5)


@pytest.mark.parametrize("network", [HintNet, EqualHintNet])
def test_it_learns_the_average_of_lucky_and_unlucky_results(network):
    """Two positions, each with many different endings. The network can't know which one comes, so it should
    end up with the average, and see which discard is better."""
    torch.manual_seed(0)
    states = torch.zeros(2, NUM_PLANES, 34)
    states[0, 0, [1, 2]] = 1
    states[1, 0, [1, 2]] = 1
    states[1, 40, 5] = 1
    average = torch.tensor([[8.0, -4.0], [0.0, 12.0]])           # chips of tile 1 and tile 2, in the two positions
    hint_net = network(NUM_PLANES, channels=16, blocks=1)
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


@pytest.mark.parametrize("kind, seed", [("suitgrid", 6), ("equalviews", 0)])      # (with these somebody wins now and then)
def test_the_whole_command(tmp_path, monkeypatch, kind, seed):
    """On a tiny scale. Run again, it uses the positions it has already collected."""
    small_bot(tmp_path, claims="network", seed=seed, model_type=kind)  # saves small.pt
    command = ["--bot", f"net:{tmp_path / 'small.pt'}", "--hands", "12", "--test-hands", "6", "--part", "6", "--passes", "1",
               "--batch", "8", "--device", "cpu", "--out", str(tmp_path / "hints.pt")]
    train_hints.main(command)
    assert {file.name for file in tmp_path.glob("hints_data_*")} == {"hints_data_test.pt", "hints_data_0.pt", "hints_data_1.pt"}
    monkeypatch.setattr(train_hints, "collect_all", None)              # collecting again would crash
    train_hints.main(command)
    hint_net, test = load_hint_net(tmp_path / "hints.pt"), torch.load(tmp_path / "hints_data_test.pt")["columns"]
    assert isinstance(hint_net, HINT_NETS[kind])
    assert check(hint_net, test, "cpu")["loss"] == pytest.approx(torch.load(tmp_path / "hints.pt")["check"]["loss"])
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
