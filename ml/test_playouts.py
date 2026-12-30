"""Tests for ml/playouts.py.   Run:  python -m pytest ml/test_playouts.py -q"""

import pytest
import torch

from bots.network_bot import NetworkBot
from engine.game import Game
from engine.view import view_for
from ml import playouts
from ml.encode import NUM_PLANES, encode
from ml.model import build_model
from ml.playouts import favourite_tile, in_chunks, input_grids, play_to_the_end
from ml.test_encode import views_from_a_hand


def small_bot(folder, claims="greedy", seed=0, chows="never", model_type="suitgrid"):
    """A NetworkBot with a tiny untrained network. Who decides its pongs and kongs (claims), and who its chows? "network" or
    a rule."""
    torch.manual_seed(seed)
    size, file = {"channels": 16, "blocks": 1}, str(folder / "small.pt")
    heads = {"claim_head": claims == "network", "chow_head": chows == "network"}
    network = build_model(model_type, NUM_PLANES, **heads, **size)
    torch.save({"state_dict": network.state_dict(), "num_planes": NUM_PLANES, "model_type": model_type, "size": size, **heads}, file)
    return NetworkBot(file, claims=claims, chows=chows)


KONGS = {"exposed_kong", "concealed_kong", "added_kong"}


@pytest.mark.parametrize("model_type, claims, chows, seed, expected", [
    ("suitgrid", "network", "never", 1, {"pong", "no kong"}),          # an untrained network that never wants a kong
    ("suitgrid", "network", "never", 6, {"pong"} | KONGS),             # and one that likes them
    ("suitgrid", "greedy", "never", 0, {"pong", "concealed_kong", "added_kong"}),
    ("suitgrid", "balanced", "never", 0, {"pong", "concealed_kong", "added_kong"}),
    ("suitgrid", "network", "network", 6, {"pong", "chow"}),           # it decides everything itself
    ("suitgrid", "network", "balanced", 1, {"pong", "chow"}),          # its own pongs and kongs, but the chows of a fixed rule
    ("suitgrid", "balanced", "balanced", 0, {"pong", "chow"}),
    ("equalviews", "network", "never", 0, {"pong", "concealed_kong", "added_kong"}),
    ("equalviews", "network", "network", 11, {"pong", "exposed_kong", "added_kong", "chow"}),
])
def test_playouts_go_like_hands_of_the_bot(tmp_path, monkeypatch, model_type, claims, chows, seed, expected):
    """The same deals, once played side by side and once by 4 NetworkBots at an ordinary table: the whole
    table must see exactly the same things happen, up to the last tile."""
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: False)           # calculate just like NetworkBot
    bot = small_bot(tmp_path, claims, seed, chows, model_type)
    if model_type == "equalviews":
        # For this network two tiles can be exactly equally good (1m and 9m, if I hold no other characters). Then only rounding
        # decides, and that is different for one table and for many. So give it a tiny preference for low tiles.
        scores = bot.model.all_scores
        bot.model.all_scores = lambda states, allowed, *more: scores(states, allowed, *more) - 0.001 * torch.arange(allowed.shape[1])
    side_by_side, seen = [Game(seed=deal, dealer=deal % 4) for deal in range(25)], []
    play_to_the_end(side_by_side, bot, at_discard=lambda game, view: seen.append((id(game), view.wall_left, view.hand)))
    happened, at_discard = set(), []
    for deal, played in enumerate(side_by_side):
        game = Game(seed=deal, dealer=deal % 4)
        while not game.is_over():
            view = view_for(game, game.to_act())
            action = bot.choose_action(view)
            if action.kind == "discard":
                at_discard.append((id(played), view.wall_left, view.hand))
                if any(other.kind == "kong" for other in view.legal):
                    happened.add("no kong")
            game.apply(view.seat, action)
        assert played.log == game.log and played.result.deltas == game.result.deltas
        happened |= {event.kind for event in game.log}
    assert sorted(seen) == sorted(at_discard)                             # at_discard is called at every discard
    assert happened >= expected                                           # otherwise this test checks too little


def test_favourite_tile(tmp_path):
    """The same tile NetworkBot throws, also when it could declare a kong first."""
    bot = small_bot(tmp_path, claims="network")
    for _, view in views_from_a_hand():
        state, mask = encode(view)
        assert favourite_tile(bot, view) == bot.model(state[None].float(), mask[None]).argmax().item()


def test_input_grids_are_the_same_as_from_encode():
    views = [view for seed in range(5) for _, view in views_from_a_hand(seed)]
    assert torch.equal(input_grids(views), torch.stack([encode(view)[0] for view in views]).float())


@pytest.mark.parametrize("model_type", ["suitgrid", "equalviews"])
def test_chunks_and_short_numbers_change_almost_nothing(tmp_path, monkeypatch, model_type):
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: True)
    network, numbers = small_bot(tmp_path, model_type=model_type).model, []
    network.blocks[0].register_forward_hook(lambda block, given, out: numbers.append(out.dtype))
    states = input_grids([view for _, view in views_from_a_hand()])
    masks = states[:, 0] > 0
    assert torch.allclose(in_chunks(network, states, masks, chunk=3)[masks].float(), network(states, masks)[masks], atol=0.02)
    assert set(numbers[:-1]) == {torch.bfloat16} and numbers[-1] == torch.float32       # the short numbers are really used
