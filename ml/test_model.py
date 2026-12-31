"""
Tests for the network, NetworkBot and the training script.

Run:  python -m pytest ml -q
"""

import os
import subprocess
import sys

import pytest
import torch

from bots.network_bot import NetworkBot
from engine.game import Game, TableState
from engine.view import view_for
from ml.encode import NUM_PLANES
from ml.model import DiscardNet, build_model, load_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_network_never_prefers_an_illegal_tile():
    torch.manual_seed(0)
    net = DiscardNet(NUM_PLANES)
    states = torch.rand(8, NUM_PLANES, 34)
    masks = torch.zeros(8, 34, dtype=torch.bool)
    masks[:, [3, 10, 30]] = True                           # only three legal tiles
    logits = net(states, masks)
    assert logits.shape == (8, 34)
    assert set(logits.argmax(dim=1).tolist()) <= {3, 10, 30}
    probs = torch.softmax(logits, dim=1)
    assert probs[:, ~masks[0]].max() < 1e-6                 # illegal tiles get ~0 probability


def test_network_bot_plays_legal_moves(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "untrained.pt"
    torch.save({"state_dict": DiscardNet(NUM_PLANES).state_dict(), "num_planes": NUM_PLANES}, path)
    bots = [NetworkBot(str(path)) for _ in range(4)]       # an untrained network: random-ish discards
    table = TableState()
    for h in range(3):
        game = Game(dealer=table.dealer, prevailing=table.prevailing, seed=h)
        while not game.is_over():
            seat = game.to_act()
            view = view_for(game, seat)
            action = bots[seat].choose_action(view)
            assert action in view.legal
            game.apply(seat, action)
        table.next_hand(game.result, game.any_kong())
    assert bots[0].discards > 0


def test_training_end_to_end(tmp_path):
    """Collect a few hands, train for one epoch, and load the result into NetworkBot."""
    data = tmp_path / "tiny.pt"
    model = tmp_path / "tiny_model.pt"
    subprocess.run([sys.executable, os.path.join(ROOT, "data", "collect_data.py"),
                    "--games", "20", "--out", str(data)], check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "ml", "train_bc.py"), str(data),
                    "--epochs", "1", "--out", str(model)], check=True, capture_output=True, cwd=tmp_path)
    bot = NetworkBot(str(model))
    assert bot.model is not None


def _without_cross_suit_paths(model):
    """Switch off the two parts that share information across the whole hand on purpose
    (the table input and the per-block hand summary), leaving only the convolutions."""
    with torch.no_grad():
        model.table_in.weight.zero_(); model.table_in.bias.zero_()
        for block in model.blocks:
            block.summary.weight.zero_(); block.summary.bias.zero_()
    return model


def test_resnet_window_never_crosses_suits_or_honours():
    from ml.model import DiscardResNet
    torch.manual_seed(0)
    model = _without_cross_suit_paths(DiscardResNet(NUM_PLANES))
    mask = torch.ones(1, 34, dtype=torch.bool)
    x = torch.rand(1, NUM_PLANES, 34)
    y = x.clone()
    y[:, :, 8] += 1.0                                     # change only 9m
    a, b = model(x, mask), model(y, mask)
    changed = (a - b).abs()[0] > 1e-6
    assert changed[0:9].any()                             # characters may change ...
    assert not changed[9:].any()                          # ... but no dots, bamboo or honour score may
    z = x.clone()
    z[:, :, 27] += 1.0                                    # change only East
    changed = (model(x, mask) - model(z, mask)).abs()[0] > 1e-6
    assert changed.tolist() == [t == 27 for t in range(34)]   # only East's own score moves


def test_resnet_shares_its_window_across_suits():
    """The same 1x3 window is used for every suit: swapping two suits swaps their scores."""
    from ml.model import DiscardResNet
    torch.manual_seed(0)
    model = DiscardResNet(NUM_PLANES)
    with torch.no_grad():
        model.table_in.weight.zero_(); model.table_in.bias.zero_()
    x = torch.rand(2, NUM_PLANES, 34)
    y = x.clone()
    y[:, :, 0:9], y[:, :, 9:18] = x[:, :, 9:18], x[:, :, 0:9]
    mask = torch.ones(2, 34, dtype=torch.bool)
    a, b = model(x, mask), model(y, mask)
    assert torch.allclose(a[:, 0:9], b[:, 9:18], atol=1e-5) and torch.allclose(a[:, 9:18], b[:, 0:9], atol=1e-5)


def test_models_stay_small_enough_for_the_website():
    from ml.model import build_model
    for name in ("mlp", "resnet", "suitgrid", "equalviews"):
        size = sum(p.numel() for p in build_model(name, NUM_PLANES).parameters())
        assert size < 2_000_000, f"{name} has {size:,} weights"


# --------------------------------------------------------------------------
# SuitGridResNet ("suitgrid") and packed training data
# --------------------------------------------------------------------------
def test_suit_grid_round_trip():
    from ml.model import from_suit_grid, to_suit_grid
    state = torch.randn(5, NUM_PLANES, 34)
    grid = to_suit_grid(state)
    assert grid.shape == (5, NUM_PLANES, 4, 9)
    assert torch.equal(grid[:, :, 1, 0], state[:, :, 9])      # 1p is row 1 (dots), column 0
    assert torch.equal(grid[:, :, 3, 6], state[:, :, 33])     # White is the last honour
    assert (grid[:, :, 3, 7:] == 0).all()                     # 2 padding spots are empty
    assert torch.equal(from_suit_grid(grid), state)


def test_suitgrid_masks_illegal_tiles_and_has_no_batchnorm():
    from ml.model import build_model
    model = build_model("suitgrid", NUM_PLANES, dropout=0.3).eval()
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    state = torch.rand(8, NUM_PLANES, 34)
    mask = torch.zeros(8, 34, dtype=torch.bool)
    mask[:, [0, 5, 30]] = True
    logits = model(state, mask)
    assert set(logits.argmax(dim=1).tolist()) <= {0, 5, 30}
    assert torch.softmax(logits, dim=1)[~mask].max() < 1e-6


def test_suitgrid_checkpoint_loads_with_its_size(tmp_path):
    from ml.model import build_model, load_model
    size = {"channels": 32, "blocks": 2, "table_summary": True}
    model = build_model("suitgrid", NUM_PLANES, dropout=0.1, **size).eval()
    path = tmp_path / "m.pt"
    torch.save({"state_dict": model.state_dict(), "num_planes": NUM_PLANES,
                "model_type": "suitgrid", "dropout": 0.1, "size": size}, path)
    state, mask = torch.rand(3, NUM_PLANES, 34), torch.ones(3, 34, dtype=torch.bool)
    assert torch.allclose(model(state, mask), load_model(path)(state, mask))
    assert NetworkBot(str(path)).model is not None


def test_pack_unpack_is_exact(tmp_path):
    """Packing the grid into bytes and unpacking it must give back exactly the same grid."""
    sys.path.insert(0, os.path.join(ROOT, "data"))
    from collect_data import collect
    from ml.packed import load_packed, pack_states, unpack_states

    data, _ = collect(num_games=5, seed=3, progress_every=10**9)
    packed = pack_states(data["states"])
    assert packed.shape == (len(data["labels"]), 205) and packed.dtype == torch.uint8
    assert torch.equal(unpack_states(packed).half(), data["states"])

    path = tmp_path / "d.pt"
    torch.save(data, path)
    states, masks, labels, game_id = load_packed(path, chunk=37)       # odd chunk size on purpose
    assert torch.equal(states, packed) and torch.equal(labels, data["labels"])


def test_parallel_collection_numbers_hands_uniquely():
    sys.path.insert(0, os.path.join(ROOT, "data"))
    from collect_data import collect_parallel
    data, _ = collect_parallel(6, seed=0, workers=2, first_game_id=100)
    assert data["game_id"].unique().tolist() == list(range(100, 106))


# --------------------------------------------------------------------------
# Value head (critic) for RL
# --------------------------------------------------------------------------
def test_every_model_can_have_a_value_head():
    from ml.model import build_model
    state, mask = torch.rand(5, NUM_PLANES, 34), torch.ones(5, 34, dtype=torch.bool)
    for name in ("mlp", "resnet", "suitgrid", "equalviews"):
        model = build_model(name, NUM_PLANES, value_head=True).eval()
        logits, value = model.forward_with_value(state, mask)
        assert logits.shape == (5, 34) and value.shape == (5,)
        assert torch.equal(logits, model(state, mask))              # same discard scores either way
        size = sum(p.numel() for p in model.parameters())
        assert size < 2_000_000, f"{name} with a value head has {size:,} weights"


def test_value_head_is_optional_and_can_be_added_to_an_old_clone(tmp_path):
    """An old discard-only checkpoint loads as before, and with value_head=True it gets
    a fresh critic while its discard scores stay exactly the same (for RL)."""
    import pytest
    from ml.model import build_model, load_model
    old = build_model("resnet", NUM_PLANES).eval()
    path = tmp_path / "old.pt"
    torch.save({"state_dict": old.state_dict(), "num_planes": NUM_PLANES, "model_type": "resnet"}, path)
    state, mask = torch.rand(3, NUM_PLANES, 34), torch.ones(3, 34, dtype=torch.bool)
    plain = load_model(path)
    with pytest.raises(ValueError):
        plain.forward_with_value(state, mask)
    critic = load_model(path, value_head=True)
    logits, value = critic.forward_with_value(state, mask)
    assert torch.allclose(logits, old(state, mask)) and value.shape == (3,)


def test_a_trained_network_can_learn_to_see_the_order_later(tmp_path):
    """load_model(order=True) gives an older network the 12 lines about the order of the discards. At first it must play exactly as before."""
    torch.manual_seed(0)
    network = build_model("equalviews", NUM_PLANES, channels=16, blocks=2, value_head=True, claim_head=True, same_honours=True).eval()
    path = tmp_path / "old.pt"
    size = {"channels": 16, "blocks": 2, "same_honours": True}
    torch.save({"state_dict": network.state_dict(), "num_planes": NUM_PLANES, "model_type": "equalviews", "size": size,
                "value_head": True, "claim_head": True}, path)
    states, allowed = torch.rand(8, NUM_PLANES + 12, 34).round(), torch.ones(8, 37, dtype=torch.bool)
    tile, giver = torch.arange(8), torch.zeros(8, dtype=torch.long)
    old, new = load_model(path), load_model(path, order=True)
    with torch.no_grad():
        before = old.all_scores(states, allowed, tile, giver)
        assert torch.equal(before, old.all_scores(states[:, :NUM_PLANES], allowed, tile, giver))         # it doesn't look at the new lines
        assert torch.equal(before, new.all_scores(states, allowed, tile, giver))
        assert torch.equal(old.forward_with_value(states, allowed[:, :34])[1], new.forward_with_value(states, allowed[:, :34])[1])
        new.order_tiles.weight.fill_(0.1)
        assert not torch.equal(before, new.all_scores(states, allowed, tile, giver))
        with pytest.raises(ValueError):                                                                  # it needs those lines now
            new.all_scores(states[:, :NUM_PLANES], allowed, tile, giver)
    # Saved with its new size, it comes back as it is.
    torch.save(dict(torch.load(path), state_dict=new.state_dict(), size=dict(size, order=True)), path)
    with torch.no_grad():
        assert torch.equal(load_model(path).all_scores(states, allowed, tile, giver), new.all_scores(states, allowed, tile, giver))


def test_training_with_value_head_end_to_end(tmp_path):
    from ml.model import load_model
    data = tmp_path / "tiny.pt"
    model = tmp_path / "tiny_ac.pt"
    subprocess.run([sys.executable, os.path.join(ROOT, "data", "collect_data.py"),
                    "--games", "20", "--out", str(data)], check=True, capture_output=True)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "ml", "train_bc.py"), str(data),
                          "--epochs", "1", "--model", "suitgrid", "--channels", "16", "--blocks", "1",
                          "--value-weight", "0.5", "--out", str(model)],
                         check=True, capture_output=True, text=True, cwd=tmp_path)
    assert "explains" in out.stdout
    net = load_model(str(model))
    assert net.value_head is not None
    assert NetworkBot(str(model)).model is not None                # still plays as a discard bot


def test_value_only_training_leaves_the_discard_head_unchanged(tmp_path):
    """--init clone --value-only: the new file's discard scores must equal the clone's exactly."""
    from ml.model import build_model, load_model
    data = tmp_path / "tiny.pt"
    clone = tmp_path / "clone.pt"
    out = tmp_path / "clone_ac.pt"
    size = {"channels": 16, "blocks": 1, "table_summary": True}
    torch.manual_seed(0)
    torch.save({"state_dict": build_model("suitgrid", NUM_PLANES, dropout=0.1, **size).state_dict(),
                "num_planes": NUM_PLANES, "model_type": "suitgrid", "dropout": 0.1, "size": size}, clone)
    subprocess.run([sys.executable, os.path.join(ROOT, "data", "collect_data.py"),
                    "--games", "10", "--out", str(data)], check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "ml", "train_bc.py"), str(data),
                    "--epochs", "1", "--init", str(clone), "--value-only", "--out", str(out)],
                   check=True, capture_output=True, cwd=tmp_path)
    state, mask = torch.rand(4, NUM_PLANES, 34), torch.ones(4, 34, dtype=torch.bool)
    before, after = load_model(str(clone)), load_model(str(out))
    logits, value = after.forward_with_value(state, mask)
    assert torch.equal(before(state, mask), logits) and value.shape == (4,)
