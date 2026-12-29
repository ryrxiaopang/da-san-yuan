"""Tests for ml/playouts.py.   Run:  python -m pytest ml/test_playouts.py -q"""

import pytest
import torch

from bots.network_bot import NetworkBot
from engine.game import Game
from engine.view import view_for
from ml import playouts
from ml.encode import NUM_PLANES, encode
from ml.model import build_model
from ml.playouts import encode_many, network_scores, play_to_the_end
from ml.test_encode import views_from_a_hand

SIZE = {"channels": 16, "blocks": 1}


def small_network():
    torch.manual_seed(0)
    return build_model("suitgrid", NUM_PLANES, **SIZE).eval()


def test_playouts_go_like_hands_of_the_bot(tmp_path, monkeypatch):
    """The same deals, once played side by side and once by 4 NetworkBots at an ordinary table: the whole
    table must see exactly the same things happen, up to the last tile."""
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda chip: False)      # calculate just like NetworkBot
    network, saved = small_network(), tmp_path / "small.pt"
    torch.save({"state_dict": network.state_dict(), "num_planes": NUM_PLANES, "model_type": "suitgrid", "size": SIZE}, saved)
    bot = NetworkBot(str(saved))
    side_by_side = [Game(seed=seed, dealer=seed % 4) for seed in range(12)]
    play_to_the_end(side_by_side, network)
    claims = 0
    for seed, played in enumerate(side_by_side):
        game = Game(seed=seed, dealer=seed % 4)
        while not game.is_over():
            seat = game.to_act()
            game.apply(seat, bot.choose_action(view_for(game, seat)))
        assert played.log == game.log
        assert played.result.deltas == game.result.deltas and sum(game.result.deltas) == 0
        claims += sum(event.kind in ("pong", "exposed_kong") for event in game.log)
    assert claims > 0                                                    # so the fixed rules were tested too


@pytest.mark.parametrize("what", [{"claim_head": torch.nn.Identity()}, {"claim_rule": "balanced"}])
def test_a_network_that_pongs_in_its_own_way_is_refused(what):
    """GreedyBot's rules would play it wrongly, so there must be an error and not a wrong number."""
    network = small_network()
    for name, value in what.items():
        setattr(network, name, value)
    with pytest.raises(NotImplementedError):
        play_to_the_end([Game(seed=1)], network)


def test_encode_many_gives_the_same_grids():
    views = [view for seed in range(5) for _, view in views_from_a_hand(seed)]
    states, masks = encode_many(views)
    for i, view in enumerate(views):
        state, mask = encode(view)
        assert torch.equal(states[i], state.float()) and torch.equal(masks[i], mask)


def test_network_scores_are_the_networks_own_scores():
    """Many grids at once, in pieces and with short numbers: the scores stay (almost) the same."""
    network = small_network()
    states, masks = encode_many([view for _, view in views_from_a_hand()])
    assert torch.allclose(network_scores(network, states, masks, chunk=3)[masks], network(states, masks)[masks], atol=0.02)
