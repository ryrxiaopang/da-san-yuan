"""Tests for tools/check_hints.py.   Run:  python -m pytest tools/test_check_hints.py -q"""

import numpy as np
import pytest
import torch

from ml import playouts
from ml.encode import NUM_PLANES
from ml.hints import load_hint_net, quick_values
from ml.model import HINTS, HintNet, build_model
from ml.read_hands import READER_PLANES
from ml.test_playouts import small_bot
from tools.check_discard_values import check_position, random_position
from tools.check_hints import main, quick_chips, report, trust


def test_it_finds_the_true_errors_in_spite_of_the_luck(capsys):
    """Made-up positions, where we know how far off the quick values are: 1 chip early in the hand, 3 chips late."""
    rng = np.random.default_rng(0)
    positions, quick = [], []
    for number in range(4000):
        late = number % 2
        worth = rng.normal(0, 4, size=4)                                     # what the 4 discards are really worth

        def played_out(worlds=64):                                           # some luck is the same for all discards of a world
            chips = worth + rng.normal(0, 6, size=(worlds, 1)) + rng.normal(0, 9, size=(worlds, 4))
            return np.dstack([chips] + [np.zeros_like(chips)] * 4)

        positions.append({"wall_left": 30 if late else 80, "results": {"estimate": played_out(), "truth": played_out()}})
        quick.append(worth + rng.normal(0, 3 if late else 1, size=4))
    early, late = report(positions, quick)
    assert (early["wall_left"], late["wall_left"]) == (76, 0)
    for margins, error in ((early, 1), (late, 3)):                           # a gap has the errors of two discards
        assert margins["value"] / 1.96 == pytest.approx(error, rel=0.25)
        assert margins["gap"] / 1.96 == pytest.approx(error * 2 ** 0.5, rel=0.15)
    everything = capsys.readouterr().out.splitlines()[-1]                    # size 4 x 1.41, squared error 1 and 9: 1 - 5 / 16 = 69%
    assert "size 5.6" in everything or "size 5.7" in everything
    assert "explained 6" in everything or "explained 7" in everything
    trust(positions, quick, [early, late])
    assert "clearly worse in 4" in capsys.readouterr().out                   # nearly 5 out of 10


@pytest.mark.filterwarnings("ignore:divide by zero", "ignore:invalid value")          # 3 positions say nothing about the gaps
def test_the_whole_way(tmp_path, monkeypatch):
    """Check 3 real positions with tiny untrained networks. Both ways must talk about the same tiles, and the margins of error must
    end up in the file of the hint network."""
    monkeypatch.setattr(playouts, "likes_short_numbers", lambda: False)      # no small rounding differences
    bot = small_bot(tmp_path, claims="network", seed=6)                      # saves small.pt
    size, (reader, hints, check) = {"channels": 16, "blocks": 1}, [str(tmp_path / f"{name}.pt") for name in ("reader", "hints", "check")]
    torch.manual_seed(0)
    torch.save({"state_dict": build_model("suitgrid", READER_PLANES, **size).state_dict(), "num_planes": READER_PLANES,
                "model_type": "suitgrid", "size": size}, reader)
    torch.save({"state_dict": HintNet(NUM_PLANES, **size).state_dict(), "num_planes": NUM_PLANES, "size": size, "hints": HINTS}, hints)
    positions = [check_position((deal, 4, f"net:{tmp_path / 'small.pt'}", reader, False)) for deal in (3, 4, 5)]
    torch.save(positions, check)
    views = [random_position(bot, deal, np.random.default_rng(deal))[0] for deal in (3, 4, 5)]
    with pytest.raises(ValueError, match="check_hints"):                     # nobody knows yet how exact it is
        quick_values(views[0], load_hint_net(hints))
    main([hints, check])
    hint_net = load_hint_net(hints)
    for view, position, chips in zip(views, positions, quick_chips(hint_net, positions)):
        values = {v.tile: v.chips for v in quick_values(view, hint_net)}
        assert [values[tile] for tile in position["tiles"]] == pytest.approx(chips.tolist(), abs=1e-3)
