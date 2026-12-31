"""Tests for ml/critic.py.   Run:  python -m pytest ml/test_critic.py -q"""

import copy

import pytest
import torch

from ml.critic import Critic, critic_like, critic_summaries, explained, gae, results_target, take_critic, train_critic, train_value_head
from ml.encode import NUM_PLANES
from ml.model import RESULTS, build_model, load_model
from ml.test_ppo import played, played_claims, save_small_network, small_network      # noqa: F401 (the first two are fixtures)
from ml.train_ppo import main
from ml.train_reinforce import critic_values


def test_training_the_value_head_from_summaries_is_the_same_lesson(played):
    rows, chips = played
    returns = chips[rows["game"], rows["seat"]] / 16
    slow, fast = small_network(), small_network()
    summaries = critic_summaries(fast, rows)
    assert torch.allclose(fast.value_head(summaries)[:, 0], critic_values(slow, rows), atol=1e-6)
    for network, lesson in ((slow, lambda o: train_critic(slow, o, rows, returns, minibatch=32)),
                            (fast, lambda o: train_value_head(fast.value_head, o, summaries, returns, minibatch=32))):
        torch.manual_seed(0)                                               # the same minibatches
        lesson(torch.optim.Adam(network.value_head.parameters(), lr=1e-3))
    for a, b in zip(slow.value_head.parameters(), fast.value_head.parameters()):
        assert torch.allclose(a, b, atol=1e-5)


def test_explained_by_hand():
    returns = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert explained(returns, returns) == 1                                # it knew every result
    # The average of the results is 2.5. Guessing 2, 2, 3, 3 is wrong by 1, 0, 0, 1: together 2. Their spread around
    # the average is 2.25 + 0.25 + 0.25 + 2.25 = 5, and var() divides that by 3 instead of 4
    assert explained(torch.tensor([2.0, 2.0, 3.0, 3.0]), returns) == pytest.approx(1 - (2 / 4) / (5 / 3))


@pytest.mark.parametrize("model_type", ["suitgrid", "equalviews"])
def test_the_whole_critic_can_learn(played, model_type):
    """Its guesses get better, its body learns too, and nothing else in the network changes. (This small untrained network
    never wins, so here "the chips" are something it can see: 1 if there is an honour in the hand.)"""
    rows = played[0]
    returns = rows["masks"][:, 27:].any(dim=1).float()
    critic = small_network(claim_head=True, model_type=model_type)
    before, first = copy.deepcopy(critic.state_dict()), explained(critic_values(critic, rows), returns)
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    for _ in range(10):
        train_critic(critic, optimizer, rows, returns, minibatch=64)
    assert explained(critic_values(critic, rows), returns) > first + 0.1
    moved = {name.split(".")[0] for name, weight in critic.state_dict().items() if not torch.equal(weight, before[name])}
    assert {"stem", "blocks", "value_head"} <= moved and not moved & {"tile_head", "global_head", "suit_tile", "hand", "claim_head"}


def test_the_critic_can_learn_from_a_share_of_the_rows(played):
    rows, chips = played
    returns = chips[rows["game"], rows["seat"]] / 16
    critic, seen = small_network(), []
    critic.value_head.register_forward_pre_hook(lambda head, inputs: seen.append(len(inputs[0])))
    train_critic(critic, torch.optim.Adam(critic.parameters()), rows, returns, minibatch=50, share=0.25)
    assert sum(seen) == round(0.25 * len(returns)) and max(seen) <= 50


def test_a_new_critic_gets_ready_before_the_training(tmp_path):
    """--only-critic: the network doesn't change, the critic learns. The next run goes on with that critic, body included."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--train-critic", "1"]
    main(common + ["--init", init, "--only-critic", "--iterations", "2", "--out", str(tmp_path / "ready.pt")])
    start = small_network(claim_head=True, model_type="equalviews").state_dict()
    ready = torch.load(tmp_path / "ready.pt")["state_dict"]
    assert all(torch.equal(weight, start[name]) for name, weight in ready.items())
    saved = torch.load(tmp_path / "ready_resume.pt", map_location="cpu", weights_only=False)
    assert not torch.equal(saved["critic"]["stem.weight"], start["stem.weight"])

    # In the next run the critic's learning rate is 0, so at the end it must still be the one that was made ready
    main(common + ["--init", str(tmp_path / "ready.pt"), "--critic-head", str(tmp_path / "ready_resume.pt"), "--critic-lr", "0",
                   "--iterations", "1", "--out", str(tmp_path / "next.pt")])
    after = torch.load(tmp_path / "next_resume.pt", map_location="cpu", weights_only=False)["critic"]
    assert all(torch.equal(weight, after[name]) for name, weight in saved["critic"].items())
    assert not torch.equal(torch.load(tmp_path / "next.pt")["state_dict"]["stem.weight"], start["stem.weight"])


def test_training_with_the_order_of_the_discards(tmp_path):
    """--order: the network and the critic get to see when the tiles were thrown, and learn from it. The next run goes on with both of them
    without asking for it again, and so does critic_like()."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--deals", "4", "--repeats", "1", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--kl-weight", "0", "--epochs", "1",
              "--train-critic", "1", "--critic-results", "--calm-critic", "0.5", "--calm-network", "0.5", "--iterations", "2", "--critic", init]
    main(common + ["--init", init, "--order", "--order-lr", "0.01", "--out", str(tmp_path / "one.pt")])
    main(common + ["--init", str(tmp_path / "one_last.pt"), "--calm-start", str(tmp_path / "one.pt"), "--seed", "1",
                   "--critic-head", str(tmp_path / "one_resume.pt"), "--out", str(tmp_path / "two.pt")])
    for name in ("one", "two"):
        saved = torch.load(tmp_path / f"{name}_resume.pt", map_location="cpu", weights_only=False)
        for weights in (load_model(tmp_path / f"{name}.pt").state_dict(), load_model(tmp_path / f"{name}_last.pt").state_dict(),
                        saved["critic"], critic_like(init, saved).state_dict()):
            assert weights["order_tiles.weight"].abs().max() > 0.001 and weights["order_kept.weight"].abs().max() > 0
    # The weights that look at the order moved with their own learning rate, the others hardly
    first, start = torch.load(tmp_path / "one_last.pt")["state_dict"], torch.load(init)["state_dict"]
    assert first["order_tiles.weight"].abs().max() > 10 * (first["stem.weight"] - start["stem.weight"]).abs().max()


def test_the_target_of_a_results_critic(played_claims):
    """On average the target is the same as for a normal critic: values + gae. And with lambda 1 it is what really happened."""
    rows, chips = played_claims
    returns = chips[rows["game"], rows["seat"]] / 16
    returns[rows["seat"] == 1] = 24 / 16                       # (these small networks never win a hand)
    worth = torch.tensor(RESULTS) / 16
    guesses = torch.softmax(torch.randn(len(returns), len(RESULTS)), dim=1)
    for lam in (1.0, 0.8, 0.0):
        target = results_target(rows, guesses, returns, lam)
        assert torch.allclose(target.sum(dim=1), torch.ones(len(returns)), atol=1e-5)
        values = guesses @ worth
        assert torch.allclose(target @ worth, values + gae(rows, values, returns, lam), atol=1e-4)
    assert (results_target(rows, guesses, returns, 1.0)[rows["seat"] == 1][:, RESULTS.index(24)] == 1).all()


def test_a_critic_that_guesses_every_result(played_claims):
    """It learns that a seat with a dragon in its hand wins 8 chips here, and everybody else pays 4. Its value is the average of its guesses."""
    rows, _ = played_claims
    dragon = rows["masks"][:, 31:34].any(dim=1)
    returns = torch.where(dragon, 8 / 16, -4 / 16)
    torch.manual_seed(0)
    critic = build_model("suitgrid", NUM_PLANES, value_head="results", claim_head=True, channels=16, blocks=1).eval()
    judge, optimizer = Critic(critic, train=1), torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(40):
        train_critic(critic, optimizer, rows, results_target(rows, judge.look(rows)["chances"], returns, 1.0), minibatch=128)
    guesses, values = judge.look(rows)["chances"], critic_values(critic, rows)
    assert torch.allclose(guesses @ critic.value_head.worth, values, atol=1e-5)
    assert guesses[dragon, RESULTS.index(8)].mean() > 0.8 and guesses[~dragon, RESULTS.index(-4)].mean() > 0.8


def test_a_new_kind_of_value_head_takes_over_the_body(tmp_path):
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    old, new = load_model(init, value_head=True), load_model(init, value_head="results")
    body = {name for name in old.state_dict() if not name.startswith("value_head.")}
    with torch.no_grad():
        for weight in old.parameters():
            weight.add_(1)
    take_critic(new, {"value_head": old.value_head.state_dict(), "critic": old.state_dict()})
    assert all(torch.equal(new.state_dict()[name], old.state_dict()[name]) for name in body)
    with pytest.raises(ValueError):
        take_critic(new, {"value_head": old.value_head.state_dict()})


def test_the_judge_of_a_run_can_be_loaded_again(tmp_path):
    """critic_like() gives back the calm copy, with the same kind of value head. And from an old run, where only the value head was learning, the
    body comes from the other file."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--iterations", "1"]
    for name, more in (("new", ["--train-critic", "1", "--critic-results", "--calm-critic", "0.5"]), ("old", [])):
        main(common + more + ["--out", str(tmp_path / f"{name}.pt")])
        saved = torch.load(tmp_path / f"{name}_resume.pt", map_location="cpu", weights_only=False)
        loaded, start = critic_like(init, saved).state_dict(), load_model(init).state_dict()
        for weight in loaded:
            if name == "new":
                assert torch.equal(loaded[weight], saved["judge"][weight])
            elif weight.startswith("value_head."):
                assert torch.equal(loaded[weight], saved["value_head"][weight.removeprefix("value_head.")])
            else:
                assert torch.equal(loaded[weight], start[weight])

