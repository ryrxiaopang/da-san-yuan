"""Tests for tools/grow_network.py: a bigger network that plays exactly like the small one, until it has learned more.

Run:  python -m pytest tools/test_grow_network.py -q"""

import pytest
import torch

from ml import train_ppo
from ml.critic import critic_like
from ml.model import build_model, load_model
from ml.packed import unpack_states
from ml.train_reinforce import SelfPlay
from tools.grow_network import main

SMALL = {"channels": 16, "blocks": 2, "same_honours": True}
JUDGE = ["--baseline", "critic", "--train-critic", "0.5", "--critic-results", "--calm-critic", "0.9", "--calm-network", "0.9", "--kl-weight", "0",
         "--deals", "3", "--repeats", "1", "--epochs", "1", "--workers", "0"]


def trained(folder):
    """A small network after one round of training, with its average and its critic: folder/small.pt, small_last.pt, small_resume.pt."""
    torch.manual_seed(1)
    network = build_model("equalviews", 49, claim_head=True, **SMALL)
    torch.save({"state_dict": network.state_dict(), "num_planes": 49, "model_type": "equalviews", "size": SMALL, "claim_head": True},
               folder / "start.pt")
    train_ppo.main(["--init", str(folder / "start.pt"), *JUDGE, "--iterations", "1", "--out", str(folder / "small.pt")])
    return str(folder / "small")


def test_bigger_and_still_the_same_then_it_learns(tmp_path):
    small, big = trained(tmp_path), str(tmp_path / "big")
    main(["--start", small, "--blocks", "5", "--out", big])
    rows, _ = SelfPlay(0).play(load_model(small + ".pt"), range(9_000_000, 9_000_004), 1, 1.0, "cpu", claims="network")
    states, masks = unpack_states(rows["states"]), rows["masks"]
    assert len(states) > 100
    for part in ("", "_last"):                                 # the bot, and the network that learns
        old, new = load_model(small + part + ".pt"), load_model(big + part + ".pt")
        assert (len(old.blocks), len(new.blocks)) == (2, 5)
        with torch.no_grad():
            assert torch.equal(old.all_scores(states, masks, rows["tile"], rows["giver"]), new.all_scores(states, masks, rows["tile"], rows["giver"]))
    # The judge of the small network and the one of the big network guess the same
    judges = [critic_like(path + ".pt", torch.load(path + "_resume.pt", map_location="cpu", weights_only=False)) for path in (small, big)]
    with torch.no_grad():
        guesses = [judge.forward_with_value(states, masks[:, :34])[1] for judge in judges]
    assert torch.equal(*guesses) and guesses[0].std() > 0

    # The next training run goes on with all three files, and the new blocks learn: the last layer first, then the whole block
    train_ppo.main(["--init", big + "_last.pt", "--calm-start", big + ".pt", "--critic", big + ".pt", "--critic-head", big + "_resume.pt", *JUDGE,
                    "--minibatch", "64", "--iterations", "3", "--out", str(tmp_path / "next.pt")])
    before = torch.load(big + "_last.pt", map_location="cpu")["state_dict"]
    after = torch.load(tmp_path / "next_last.pt", map_location="cpu")
    assert after["size"]["blocks"] == 5
    judge = torch.load(tmp_path / "next_resume.pt", map_location="cpu", weights_only=False)["critic"]
    for block in range(2, 5):
        for layer in ("conv1", "conv2"):
            name = f"blocks.{block}.{layer}.weight"
            assert not torch.equal(before[name], after["state_dict"][name]) and not torch.equal(before[name], judge[name])


def test_it_only_gets_bigger(tmp_path):
    with pytest.raises(SystemExit):
        main(["--start", trained(tmp_path), "--blocks", "2", "--out", str(tmp_path / "big")])
