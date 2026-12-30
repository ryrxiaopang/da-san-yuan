"""Tests for tools/make_careful.py: a bot that gets its own sense of danger.

Run:  python -m pytest tools/test_make_careful.py -q"""

import pytest
import torch

from ml.encode import NUM_PLANES
from ml.model import PRICES, build_model, load_model
from ml.packed import unpack_states
from ml.train_reinforce import SelfPlay
from tools.make_careful import main

SIZE = {"channels": 16, "blocks": 1, "same_honours": True}


def save_bot(path, seed):
    torch.manual_seed(seed)
    network = build_model("equalviews", NUM_PLANES, claim_head=True, **SIZE)
    torch.save({"num_planes": NUM_PLANES, "model_type": "equalviews", "size": SIZE, "claim_head": True, "claim_rule": "balanced",
                "state_dict": network.state_dict()}, path)
    return str(path)


def test_the_new_bot_is_the_old_one_plus_its_reader(tmp_path):
    bot, _ = save_bot(tmp_path / "bot.pt", 0), save_bot(tmp_path / "bot_last.pt", 1)
    judge = build_model("equalviews", NUM_PLANES, value_head="results", claim_head=True, **SIZE).add_danger_head().eval()
    with torch.no_grad():                                      # this critic sees danger everywhere, but not everywhere the same
        judge.danger_head.out.bias.zero_()
        judge.danger_head.out.weight.mul_(20)
    torch.save({"critic": judge.state_dict(), "judge": judge.state_dict()}, tmp_path / "judge.pt")
    main(["--bot", bot, "--judge", str(tmp_path / "judge.pt"), "--care", "50", "--out", str(tmp_path / "careful.pt")])

    play = SelfPlay(workers=0)
    rows, _ = play.play(load_model(bot), range(10_000_000, 10_000_004), 1, 1.0, "cpu", claims="network")
    play.close()
    states, masks, tile, giver = unpack_states(rows["states"]), rows["masks"], rows["tile"], rows["giver"]
    for name in ("", "_last"):
        old, new = load_model(tmp_path / f"bot{name}.pt"), load_model(tmp_path / f"careful{name}.pt")
        assert new.claim_rule == "balanced"
        with torch.no_grad():
            before, after = old.all_scores(states, masks, tile, giver), new.all_scores(states, masks, tile, giver)
            costs = torch.softmax(judge.danger_head.scores, 2) @ torch.tensor(PRICES) if judge.forward_with_value(states, masks[:, :34]) else None
        expected = before.clone()
        expected[:, :34] += 50 * costs
        assert costs.min() < -0.1 and costs.std() > 0.01
        assert torch.allclose(after[masks], expected[masks], atol=1e-3)
        assert torch.equal(after[:, 34:], before[:, 34:])      # pongs and kongs stay as they were


def test_a_critic_without_danger_is_refused(tmp_path):
    bot = save_bot(tmp_path / "bot.pt", 0)
    critic = build_model("equalviews", NUM_PLANES, value_head="results", **SIZE).state_dict()
    torch.save({"critic": critic}, tmp_path / "judge.pt")
    with pytest.raises(ValueError, match="danger"):
        main(["--bot", bot, "--judge", str(tmp_path / "judge.pt"), "--care", "50", "--out", str(tmp_path / "careful.pt")])
