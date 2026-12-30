"""Tests for the 48 equal views of a table (ml/views.py).

Run:  python -m pytest ml/test_views.py -q"""

import random
from dataclasses import replace

import torch

from bots.greedy_bot import GreedyBot
from bots.plan_bot import BalancedChowBot
from bots.random_bot import RandomBot
from engine.game import Game
from engine.tiles import GREENS, NUM_TILE_TYPES, full_set
from engine.view import view_for
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, PONG_CHOICE, fixed_move, questions
from ml.encode import encode
from ml.model import build_model
from ml.views import EIGHT_VIEWS, NUM_VIEWS, PLACE, SHOWN, average_scores, eight_random_views, scores_in_view, show


def renamed(tile, view):
    """The place where this view shows a tile. Bonus tiles (34 and up) stay the same."""
    return PLACE[view, tile].item() if tile is not None and tile < NUM_TILE_TYPES else tile


def renamed_action(action, view):
    """The same move at a table where all tiles are renamed. A chow is named by the lowest tile of its run."""
    if action.kind == "chow":
        return action._replace(tile=min(renamed(action.tile + i, view) for i in range(3)))
    return action._replace(tile=renamed(action.tile, view))


def renamed_table(view, number):
    """What a player sees at a table where all tiles are renamed."""
    def tiles(pile):
        return sorted(renamed(t, number) for t in pile)
    return replace(view, hand=tiles(view.hand), discards=[tiles(p) for p in view.discards], melds=[tiles(p) for p in view.melds],
                   last_discard=renamed(view.last_discard, number), offer_tile=renamed(view.offer_tile, number),
                   drawn=renamed(view.drawn, number), legal=[renamed_action(a, number) for a in view.legal])


def positions(games=12):
    """What the player to move sees, in whole games with many chows, pongs and kongs."""
    for seed in range(games):
        game = Game(dealer=seed % 4, prevailing=seed % 3, seed=seed)
        bot = [BalancedChowBot(), GreedyBot(), RandomBot(seed)][seed % 3]
        while not game.is_over():
            view = view_for(game, game.to_act())
            yield view
            game.apply(view.seat, bot.choose_action(view))


def all_questions():
    """(view, question) for everything a network would be asked in these games."""
    return [(view, question) for view in positions() if fixed_move(view, chow=True) is None
            for question in questions(view, chow=True)]


def as_batch(asked):
    """These questions as the network gets them: states, allowed, tile, giver."""
    return (torch.stack([encode(view)[0].float() for view, _ in asked]), torch.tensor([q.allowed for _, q in asked]),
            torch.tensor([q.tile for _, q in asked]), torch.tensor([q.giver for _, q in asked]))


def test_there_are_48_different_views():
    assert SHOWN.shape == (NUM_VIEWS, NUM_TILE_TYPES) and len({tuple(line) for line in SHOWN.tolist()}) == NUM_VIEWS
    assert SHOWN[0].tolist() == list(range(NUM_TILE_TYPES))                    # view 0 = the table as it is
    for shown, place in zip(SHOWN.tolist(), PLACE.tolist()):
        assert [place[tile] for tile in shown] == list(range(NUM_TILE_TYPES))
        assert shown[27:] == list(range(27, NUM_TILE_TYPES))                   # winds and dragons stay where they are
        for first in (0, 9, 18):                                               # every suit stays together, forwards or backwards
            assert shown[first:first + 9] in [[9 * s + n for n in numbers] for s in range(3)
                                              for numbers in (range(9), range(8, -1, -1))]
    for eight in (EIGHT_VIEWS, eight_random_views()):
        assert sorted((eight // 6).tolist()) == list(range(8))                 # every way to turn the suits around


def test_the_game_is_the_same_in_every_view():
    """The reason why this works. Rename all tiles in the wall and in every move: the same moves are allowed, and the hand ends
    with the same chips. Only "pure green" could be different."""
    wins = 0
    for seed in range(30):
        view = 1 + seed * 11 % (NUM_VIEWS - 1)
        wall = full_set()
        random.Random(seed).shuffle(wall)
        real = Game(dealer=seed % 4, prevailing=seed % 3, wall=wall)
        other = Game(dealer=seed % 4, prevailing=seed % 3, wall=[renamed(t, view) for t in wall])
        bots = [BalancedChowBot(), GreedyBot(), BalancedChowBot(), RandomBot(seed)]
        while not real.is_over():
            seat = real.to_act()
            assert not other.is_over() and other.to_act() == seat
            legal = real.legal_actions(seat)
            assert ({(a.kind, a.tile) for a in other.legal_actions(seat)}
                    == {(a.kind, a.tile) for a in (renamed_action(a, view) for a in legal)})
            action = bots[seat].choose_action(view_for(real, seat))
            real.apply(seat, action)
            other.apply(seat, renamed_action(action, view))
        assert other.is_over() and other.result.deltas == real.result.deltas
        wins += real.result.winner is not None
    assert wins > 15


def test_show_gives_the_grid_of_the_renamed_table():
    """Changing the finished grid must give exactly the grid of a table with other tiles, questions included."""
    asked = all_questions()
    assert len(asked) > 200 and sum(q.can_chow() for _, q in asked) > 20 and sum(q.allowed[KONG_CHOICE] for _, q in asked) > 2
    states, allowed, tile, _ = as_batch(asked)
    number = torch.randint(NUM_VIEWS, (len(asked),), generator=torch.Generator().manual_seed(0))
    seen, may, seen_tile = show(states, allowed, tile, number)
    for i, (view, question) in enumerate(asked):
        other = renamed_table(view, number[i].item())
        same = [q for q in questions(other, chow=True) if q.is_claim() == question.is_claim()
                and (not question.is_claim() or q.tile == seen_tile[i])]
        assert torch.equal(seen[i], encode(other)[0].float())
        assert len(same) == 1 and same[0].allowed == may[i].tolist()


class CountsTiles:
    """Instead of a network: a rule that treats all suits and numbers the same. It likes to throw tiles it has many of, and to
    chow with tiles it has many of."""

    def __call__(self, states, allowed):
        return states[:, :4].sum(dim=1).masked_fill(~allowed, -1e9)

    def all_scores(self, states, allowed, tile, giver):
        copies = states[:, :4].sum(dim=1)
        def have(which):
            return copies.gather(1, which.clamp(0, 33)[:, None])
        mine = have(tile)
        claims = [0 * mine, 2 * mine + giver[:, None], 3 * mine]                                 # pass, pong, kong
        chows = [have(tile + 1) + have(tile + 2) / 2,                                            # the tile on offer is the lowest,
                 have(tile - 1) + have(tile + 1) + 5,                                            # in the middle,
                 have(tile - 1) + have(tile - 2) / 2]                                            # the highest of the run
        return torch.cat([copies, *claims, *chows], dim=1)[:, :allowed.shape[1]].masked_fill(~allowed, -1e9)


def test_scores_come_back_to_the_real_tiles():
    """A player who treats all suits and numbers the same must give the same scores in every view."""
    asked = all_questions()
    states, allowed, tile, giver = as_batch(asked)
    rule = CountsTiles()
    for number in range(NUM_VIEWS):
        view = torch.full((len(asked),), number)
        for count in (NUM_TILE_TYPES, FIRST_CHOW, 40):
            may = allowed[:, :count]
            real = rule(states, may) if count == NUM_TILE_TYPES else rule.all_scores(states, may, tile, giver)
            seen = scores_in_view(rule, states, may, None if count == NUM_TILE_TYPES else tile, giver, view)
            assert torch.allclose(seen, real)


def test_average_scores():
    """All 48 views together: the average doesn't depend on the view any more. A single view 0 is the plain network."""
    torch.manual_seed(0)
    network = build_model("suitgrid", 49, channels=16, blocks=1, claim_head=True, chow_head=True).eval()
    asked = all_questions()[::5]
    states, allowed, tile, giver = as_batch(asked)
    with torch.no_grad():
        plain = network.all_scores(states, allowed, tile, giver)
        assert torch.allclose(average_scores(network, states, allowed, tile, giver, torch.tensor([0])), plain)
        every = average_scores(network, states, allowed, tile, giver, torch.arange(NUM_VIEWS))
        number = torch.randint(NUM_VIEWS, (len(asked),))
        seen, may, seen_tile = show(states, allowed, tile, number)
        again = average_scores(network, seen, may, seen_tile, giver, torch.arange(NUM_VIEWS))
        one = torch.stack([scores_in_view(network, states, allowed, tile, giver, torch.full((len(asked),), v)) for v in range(NUM_VIEWS)])
    assert torch.allclose(every, one.mean(dim=0), rtol=1e-4, atol=1e-4)
    for c in (PASS_CHOICE, PONG_CHOICE, KONG_CHOICE):
        assert torch.allclose(every[:, c], again[:, c], rtol=1e-4, atol=1e-4)
    assert torch.allclose(every[:, :NUM_TILE_TYPES], again[:, :NUM_TILE_TYPES].gather(1, PLACE[number]), rtol=1e-4, atol=1e-4)
    assert not torch.allclose(plain, every, atol=1e-2)                          # an untrained network isn't fair by itself


def test_equalviews_answers_the_same_in_every_view():
    """The "equalviews" network can't tell the 48 views apart, whatever its weights are. A "suitgrid" can."""
    asked = all_questions()[::5]
    states, allowed, tile, giver = as_batch(asked)
    for model_type, same in (("equalviews", True), ("suitgrid", False)):
        torch.manual_seed(0)
        network = build_model(model_type, 49, channels=16, blocks=2, value_head=True, claim_head=True, chow_head=True).eval()
        with torch.no_grad():
            plain = network.all_scores(states, allowed, tile, giver)
            discards, value = network.forward_with_value(states, allowed[:, :NUM_TILE_TYPES])
            assert torch.allclose(discards, plain[:, :NUM_TILE_TYPES])
            results = []
            for number in range(1, NUM_VIEWS):
                view = torch.full((len(asked),), number)
                seen, may, _ = show(states, allowed, tile, view)
                results.append(torch.allclose(scores_in_view(network, states, allowed, tile, giver, view), plain, rtol=1e-4, atol=1e-4)
                               and torch.allclose(network.forward_with_value(seen, may[:, :NUM_TILE_TYPES])[1], value, atol=1e-5))
        assert all(results) if same else not any(results)
        # It does look at everything: every tile, every choice, every position and every line of the grid matter.
        real = plain[allowed]
        assert real.std() > 0.01 and value.std() > 0.001
        for line in range(49):
            if states[:, line].std() > 0:
                without = states.clone()
                without[:, line] = 0
                with torch.no_grad():
                    assert not torch.equal(network.all_scores(without, allowed, tile, giver), plain), line


def test_only_pure_green_knows_a_suit():
    """If a new pattern with certain tiles is ever added, this reminds us that the views are no longer equal."""
    assert set(GREENS) == {19, 20, 21, 23, 25, 32}
