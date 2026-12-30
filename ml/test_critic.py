"""Tests for ml/critic.py.   Run:  python -m pytest ml/test_critic.py -q"""

import copy

import pytest
import torch

from bots.random_bot import RandomBot
from engine.game import Game
from engine.view import view_for
from ml.critic import (PRICES, Critic, after_values, critic_like, critic_summaries, danger_table, explained, gae, judge_every_answer, results_target, right_after,
                       sees_danger, shows_after, take_critic, train_critic, train_value_head, was_hit)
from ml.decisions import KONG_CHOICE, PASS_CHOICE, PONG_CHOICE
from ml.encode import NUM_PLANES, encode
from ml.model import RESULTS, build_model, load_model
from ml.packed import unpack_states
from ml.test_ppo import played, played_claims, save_small_network, small_network      # noqa: F401 (the first two are fixtures)
from ml.train_ppo import all_log_probs, main, ppo_update
from ml.train_reinforce import SelfPlay, critic_values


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
    """critic_like() gives back the calm copy, with the heads that it had. And from an old run, where only the value head was learning, the
    body comes from the other file."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64", "--iterations", "1"]
    for name, more in (("new", ["--train-critic", "1", "--critic-results", "--calm-critic", "0.5", "--danger"]), ("old", [])):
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
        assert any(weight.startswith("danger_head.") for weight in loaded) == (name == "new")


# ------------------------------------------------------------ the table right after an answer
def test_right_after_is_the_table_of_the_engine():
    """Throwing a tile, passing and ponging: the changed grid is the one that the engine's own next picture gives."""
    seen = {"discard": 0, "pong": 0, "pass": 0}
    for seed in range(12):
        game, bot = Game(dealer=seed % 4, prevailing=seed % 3, seed=seed), RandomBot(seed)
        while not game.is_over():
            view = view_for(game, game.to_act())
            grid = encode(view)[0].float()
            action = bot.choose_action(view)
            game.apply(view.seat, action)
            answer = {"discard": action.tile, "pong": PONG_CHOICE, "pass": PASS_CHOICE}.get(action.kind)
            if answer is None or view.phase == "rob" or game.is_over():
                continue
            tile, giver = [torch.tensor([number or 0]) for number in (view.offer_tile, view.offer_from)]
            changed = right_after(grid[None].clone(), torch.tensor([answer]), tile, giver)[0]
            if action.kind == "pass":
                grid[40] = 0                                   # nothing else happens
            else:
                # If nobody can take the tile, the engine has drawn the next one already: the wall and the bonus tiles don't count.
                kept = grid[43:48].clone()
                grid = encode(view_for(game, view.seat))[0].float()
                grid[43:48] = kept
            assert torch.equal(changed, grid), action
            seen[action.kind] += 1
    assert min(seen.values()) > 20


def test_the_luck_after_an_answer_can_count_less():
    """One seat with three answers. With after-values, luck=1 changes nothing. luck=0 leaves only what the answers did."""
    rows = {"game": torch.zeros(3, dtype=torch.long), "seat": torch.zeros(3, dtype=torch.long)}
    values, after, returns = torch.tensor([1.0, 3.0, 2.0]), torch.tensor([1.5, float("nan"), 2.25]), torch.full((3,), 8.0)
    assert torch.allclose(gae(rows, values, returns, 0.5, after), gae(rows, values, returns, 0.5))
    # Without a guess right after the second answer, its whole change counts as its own work.
    assert gae(rows, values, returns, 0.0, after, luck=0.0).tolist() == [0.5, -1.0, 0.25]
    assert gae(rows, values, returns, 0.5, after, luck=0.0).tolist() == [0.5 + 0.5 * (-1 + 0.5 * 0.25), -1 + 0.5 * 0.25, 0.25]


def test_values_right_after_an_answer(played_claims):
    rows, _ = played_claims
    rows = dict(rows, actions=rows["actions"].clone())
    rows["actions"][rows["masks"][:, PASS_CHOICE].nonzero()[0]] = KONG_CHOICE
    critic = small_network(claim_head=True)
    after, known = after_values(critic, rows), shows_after(rows)
    assert torch.equal(after.isfinite(), known) and known.any() and not known.all()
    assert known[rows["actions"] < 34].all()
    one = known.nonzero()[3, 0].item()
    table = right_after(unpack_states(rows["states"][one:one + 1]), rows["actions"][one:one + 1], rows["tile"][one:one + 1],
                        rows["giver"][one:one + 1])
    value = critic.forward_with_value(table, rows["masks"][one:one + 1, :34])[1]
    assert value.item() == pytest.approx(after[one].item(), abs=1e-5)


def test_judging_every_answer(played_claims):
    """The table of advantages: right on average (it adds up to 0 for every row, apart from what came after the answer), and for
    every answer it has the critic's own guess for the table after that answer."""
    rows, _ = played_claims
    critic, model = small_network(claim_head=True), small_network(claim_head=True)
    log_probs = all_log_probs(model, rows, 1.0)
    values, after = critic_values(critic, rows), after_values(critic, rows)
    rows = dict(rows, log_probs=log_probs)
    table = judge_every_answer(critic, rows, values, after, after - values, at_least=0.0)
    judged = ~rows["masks"][:, KONG_CHOICE]                    # a kong can't be shown: there only the answer that was played counts
    assert table[judged].sum(dim=1).abs().max() < 1e-5
    one = (judged & (rows["actions"] < 34)).nonzero()[5, 0].item()
    allowed = rows["masks"][one].nonzero()[:, 0]
    guesses = torch.stack([after_values(critic, {**{name: column[one:one + 1] for name, column in rows.items()},
                                                 "actions": tile[None]})[0] for tile in allowed])
    probs = log_probs[one, allowed].exp()
    assert len(allowed) > 5 and torch.allclose(table[one, allowed], probs * (guesses - (probs * guesses).sum()), atol=1e-6)
    # What came after the answer (here: 2 more than the answer itself) goes to the answer that was played.
    more = judge_every_answer(critic, rows, values, after, after - values + 2, at_least=0.0) - table
    assert torch.allclose(more.gather(1, rows["actions"][:, None])[:, 0], torch.tensor(2.0), atol=1e-5)
    assert torch.allclose(more.sum(dim=1), torch.tensor(2.0), atol=1e-5)


def test_learning_from_the_judge_alone(played_claims):
    """A critic that has seen that thrown honours pay. The network never gets to see the pay itself, only what the critic says about
    every answer, and must start to throw honours."""
    rows, _ = played_claims
    both = rows["masks"][:, 27:34].any(1) & rows["masks"][:, :27].any(1)              # rows with a real choice
    rows = {name: column[both] for name, column in rows.items()}
    critic, model, clone = [small_network(claim_head=True) for _ in range(3)]
    judge_school = torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(60):
        rows["actions"] = torch.multinomial(rows["masks"].float(), 1)[:, 0]
        train_critic(critic, judge_school, rows, (rows["actions"] >= 27).float(), minibatch=128, after=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    share_of_honours = []
    for _ in range(15):
        log_probs = all_log_probs(model, rows, 1.0)
        share_of_honours.append(log_probs.exp()[:, 27:34].sum(1).mean().item())
        values, after = critic_values(critic, rows), after_values(critic, rows)
        table = judge_every_answer(critic, dict(rows, log_probs=log_probs), values, after, after - values)
        ppo_update(model, clone, optimizer, rows, table, 1.0, minibatch=64, target_kl=1.0, kl_weight=0.0)
    assert share_of_honours[-1] > share_of_honours[0] + 0.3, share_of_honours


def test_the_critic_learns_the_table_after_an_answer(played_claims):
    """Pay 1 for every thrown honour. Before the throw nobody can see that coming, right after it the critic can."""
    rows, _ = played_claims
    honour = ((rows["actions"] >= 27) & (rows["actions"] < 34)).float()
    critic = small_network(claim_head=True)
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)
    for _ in range(60):
        train_critic(critic, optimizer, rows, honour, minibatch=128, after=0.5)
    after, known = after_values(critic, rows), shows_after(rows)
    before_it, right_after_it = explained(critic_values(critic, rows), honour), explained(after[known], honour[known])
    assert right_after_it > 0.5 and right_after_it > before_it + 0.2, (before_it, right_after_it)


# ------------------------------------------------------------ --danger: which tiles would somebody have won on?
def test_a_dangerous_tile_ends_the_hand_at_its_price():
    """A network that throws tiles at random, at a table with three GreedyBots that win on some of them."""
    play, hands = SelfPlay(workers=0), 40
    rows, chips = play.play(small_network(claim_head=True), range(10_000_000, 10_000_000 + hands), 1, 1.0, "cpu", claims="network",
                            seats={number: ["net", "greedy", "greedy", "greedy"] for number in range(hands)}, dangers=True)
    play.close()
    hits = was_hit(rows).nonzero()[:, 0].tolist()
    last = {game: row for row, game in enumerate(rows["game"].tolist())}                       # the last answer in every hand
    assert len(hits) >= 5 and all(last[rows["game"][row].item()] == row for row in hits)
    assert all(chips[rows["game"][row], 0] / 16 == PRICES[rows["dangers"][row, rows["actions"][row]]] for row in hits)
    assert PRICES == [0, -4 / 16, -8 / 16, -16 / 16, -32 / 16, -64 / 16]
    # A tile is only dangerous if the network holds it, and never in a question about a pong or kong.
    assert (rows["masks"][:, :34] | (rows["dangers"] == 0)).all()


def known_dangers(dangers):
    """What danger_guess() returns for a critic that always knows exactly who wins on which tile."""
    return torch.stack([torch.tensor(PRICES)[dangers.long()], (dangers > 0).float()], dim=1)


def test_danger_teaches_the_same_on_average():
    """One seat, two questions. Go through everything that it could have answered, and add it all up, each times how likely it was.
    If the critic guesses the danger right, the lesson with --danger and the usual one must be the same, for both questions. Only the
    randomness is smaller."""
    probs, dangers = torch.zeros(2, 37), torch.zeros(2, 34, dtype=torch.uint8)
    probs[0, [3, 5, 8]], probs[1, [2, 3]] = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.9, 0.1])
    dangers[0, 5], dangers[1, 3] = 2, 4                       # first question: 8 chips for tile 5. Second question: 32 for tile 3
    values = torch.tensor([0.25, -0.5])
    average, spread = {"usual": torch.zeros(2, 37), "danger": torch.zeros(2, 37)}, {"usual": 0.0, "danger": 0.0}
    for first in (3, 5, 8):
        for second in (2, 3):
            n = 1 if first == 5 else 2                         # after tile 5 the hand is over
            end = PRICES[2] if first == 5 else PRICES[4] if second == 3 else 1.5 + first
            rows = {"game": torch.zeros(n, dtype=torch.long), "seat": torch.zeros(n, dtype=torch.long),
                    "actions": torch.tensor([first, second])[:n], "dangers": dangers[:n]}
            returns, chosen, log_probs = torch.full((n,), end), rows["actions"][:, None], probs[:n].log()
            usual = torch.zeros(n, 37).scatter_(1, chosen, gae(rows, values[:n], returns, 0.5)[:, None])
            danger = danger_table(known_dangers(dangers[:n]), values[:n], log_probs)
            other = torch.zeros(n, 37).scatter_(1, chosen, gae(rows, values[:n], returns, 0.5, hit=was_hit(rows), danger=danger.sum(1))[:, None])
            other[:, :34] += danger
            for name, table in (("usual", usual), ("danger", other)):
                pull = table - probs[:n] * table.sum(dim=1, keepdim=True)      # what the lesson does to the scores of the answers
                average[name][:n] += probs[0, first] * probs[1, second] * pull
                spread[name] += (probs[0, first] * probs[1, second] * pull.square().sum()).item()
    assert torch.allclose(average["usual"], average["danger"], atol=1e-6) and average["usual"].abs().max() > 0.1
    assert spread["danger"] < spread["usual"]


def test_after_a_hit_only_the_guesses_count():
    """Three answers, and somebody won on the last one. With after-values, that answer keeps what the critic saw right after it."""
    rows = {"game": torch.zeros(3, dtype=torch.long), "seat": torch.zeros(3, dtype=torch.long)}
    values, after, returns = torch.tensor([1.0, 3.0, 2.0]), torch.tensor([1.5, 2.5, 2.25]), torch.full((3,), -4.0)
    hit, danger = torch.tensor([False, False, True]), torch.tensor([-0.5, 0.0, -0.25])
    assert gae(rows, values, returns, 0.0, hit=hit, danger=danger).tolist() == [2 - 0.5, -1.0, -0.25]
    assert gae(rows, values, returns, 0.0, after, luck=0.5, hit=hit, danger=danger).tolist() == [0.5 + 0.75 - 0.5, -0.5 - 0.25, 0.25 - 0.25]


def rows_with_dangerous_honours(played_claims):
    """Self-play rows, as if somebody would have won 3 tai on every honour."""
    rows, _ = played_claims
    return dict(rows, dangers=3 * rows["masks"][:, :34].to(torch.uint8) * (torch.arange(34) >= 27))


def test_the_critic_learns_which_tiles_are_dangerous(played_claims):
    rows = rows_with_dangerous_honours(played_claims)
    returns = torch.zeros(len(rows["actions"]))
    critic = small_network(claim_head=True, model_type="equalviews").add_danger_head()
    optimizer = torch.optim.Adam(critic.parameters(), lr=1e-2)

    def guess():
        return Critic(critic, train=1).look(rows)["dangers"]
    assert sees_danger(guess(), rows) < 0.1
    for _ in range(25):
        train_critic(critic, optimizer, rows, returns, minibatch=128, after=0.5)
    danger, held = guess(), rows["masks"][:, :34]
    honour = held & (torch.arange(34) >= 27)
    assert sees_danger(danger, rows) > 0.9
    assert danger[:, 0][honour].mean() == pytest.approx(PRICES[3], abs=0.1) and danger[:, 1][honour].mean() > 0.9
    assert danger[:, 1][held & ~honour].mean() < 0.1 and (danger[:, :, :][~held[:, None].expand(-1, 2, -1)] == 0).all()


def test_the_network_learns_about_dangers_that_it_never_met(played_claims):
    """Somebody would have won on every honour, but the network never threw one. With --danger it still learns to keep them."""
    rows = rows_with_dangerous_honours(played_claims)
    never = rows["masks"][:, 27:34].any(1) & rows["masks"][:, :27].any(1) & (rows["actions"] < 27)
    rows = {name: column[never] for name, column in rows.items()}
    danger, nothing = known_dangers(rows["dangers"]), torch.zeros(len(rows["actions"]))        # no chips, and the critic expected none
    model, clone = [small_network(claim_head=True) for _ in range(2)]
    optimizer, share_of_honours = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for _ in range(15):
        log_probs = all_log_probs(model, rows, 1.0)
        share_of_honours.append(log_probs.exp()[:, 27:34].sum(1).mean().item())
        table = torch.zeros_like(log_probs)
        table[:, :34] = danger_table(danger, nothing, log_probs)
        ppo_update(model, clone, optimizer, rows, table, 1.0, minibatch=64, target_kl=1.0, kl_weight=0.0)
    assert share_of_honours[-1] < share_of_honours[0] / 3, share_of_honours


def test_a_critic_can_start_and_stop_looking_at_danger(tmp_path):
    """From a run without --danger to one with it: the new head starts fresh, the rest of the critic goes on. And back: the head is dropped."""
    init = save_small_network(tmp_path / "tiny.pt", claim_head=True, model_type="equalviews")
    common = ["--init", init, "--deals", "2", "--repeats", "2", "--workers", "0", "--baseline", "critic", "--minibatch", "64",
              "--train-critic", "0.5", "--calm-critic", "0.5", "--iterations", "1", "--critic-lr", "0"]
    before = None
    for number, more in enumerate(([], ["--danger"], [])):
        start = ["--critic-head", str(tmp_path / f"run{number - 1}_resume.pt")] if number else []
        main(common + start + more + ["--out", str(tmp_path / f"run{number}.pt")])
        saved = torch.load(tmp_path / f"run{number}_resume.pt", map_location="cpu", weights_only=False)
        for name in ("critic", "judge"):
            assert any(weight.startswith("danger_head.") for weight in saved[name]) == bool(more)
            assert before is None or all(torch.equal(saved[name][weight], before[name][weight]) for weight in before[name] if weight in saved[name])
        before = saved
