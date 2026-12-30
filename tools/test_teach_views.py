"""Tests for tools/teach_views.py: a network learns that all views of a table are equal.

Run:  python -m pytest tools/test_teach_views.py -q"""

import torch

from ml.model import build_model, load_model
from ml.train_reinforce import SelfPlay
from ml.views import NUM_VIEWS, average_scores
from tools.teach_views import ask, average_answers, collect, copy_answers, main, random_views, same_favourite

TINY = {"channels": 16, "blocks": 1}


def save_tiny(path, **more):
    """An untrained network with a pong/kong head, saved like a trained one."""
    torch.manual_seed(1)
    network = build_model("suitgrid", 49, claim_head=True, **TINY)
    torch.save({"state_dict": network.state_dict(), "num_planes": 49, "model_type": "suitgrid", "dropout": 0.0, "size": TINY,
                "value_head": False, "claim_head": True, "claim_rule": "balanced", **more}, path)


def test_it_learns_the_average_of_all_views(tmp_path):
    save_tiny(tmp_path / "net.pt")
    network = load_model(tmp_path / "net.pt")
    selfplay = SelfPlay(0)
    rows = collect(network, selfplay, range(9_000_000, 9_000_006), 8.0, "cpu")
    answers = average_answers(network, rows, all_views=True, rows_at_once=5000)
    assert len(answers) == len(rows["states"]) > 100 and "actions" not in rows
    first = ask(average_scores, network, rows, slice(0, 10), torch.arange(NUM_VIEWS))
    assert torch.allclose(first, answers[:10], rtol=1e-4, atol=1e-4)
    eight = average_answers(network, rows, rows_at_once=800)                  # 8 views give nearly the same, and one view doesn't
    allowed = rows["masks"]
    one = ask(average_scores, network, rows, slice(None), torch.tensor([7]))
    assert (eight - answers)[allowed].abs().mean() < (one - answers)[allowed].abs().mean() / 2
    views = random_views(len(answers), "cpu")
    assert 0 <= views.min() and views.max() < NUM_VIEWS and len(views.unique()) > 30
    before = same_favourite(network, rows, answers, views)
    losses = list(copy_answers(network, rows, answers, temperature=0.02, passes=8, lr=3e-3, minibatch=64))
    assert len(losses) == 8 and losses[-1] < losses[0] / 2
    assert same_favourite(network, rows, answers, views) > before + 0.05


def test_the_whole_tool(tmp_path):
    """From a saved network to a new one that a match or the next training run can use, with the critic next to it."""
    save_tiny(tmp_path / "net.pt", notes="kept")
    critic = {"0.weight": torch.ones(2, 2)}
    torch.save({"value_head": critic, "optimizer": "not needed"}, tmp_path / "net_resume.pt")
    out = str(tmp_path / "taught.pt")
    main(["--init", str(tmp_path / "net.pt"), "--critic-head", str(tmp_path / "net_resume.pt"), "--out", out, "--hands", "3",
          "--test-hands", "2", "--passes", "1", "--minibatch", "64", "--workers", "0"])
    old, new = load_model(tmp_path / "net.pt"), load_model(out)
    saved = torch.load(out, map_location="cpu")
    assert saved["notes"] == "kept" and saved["equal_views"]["hands"] == 3 and new.claim_rule == "balanced"
    assert any(not torch.equal(a, b) for a, b in zip(old.parameters(), new.parameters()))
    resume = torch.load(tmp_path / "taught_resume.pt", map_location="cpu", weights_only=False)
    assert list(resume) == ["value_head"] and torch.equal(resume["value_head"]["0.weight"], critic["0.weight"])
