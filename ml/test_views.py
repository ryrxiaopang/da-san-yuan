"""Tests for the equal views of a table (ml/views.py), and for the network that can't tell them apart.

Run:  python -m pytest ml/test_views.py -q"""

import copy
import random
from dataclasses import replace

import pytest
import torch

from bots.greedy_bot import GreedyBot
from bots.plan_bot import BalancedChowBot
from bots.random_bot import RandomBot
from engine.game import Game
from engine.tiles import GREENS, NUM_TILE_TYPES
from engine.view import view_for
from ml.decisions import FIRST_CHOW, KONG_CHOICE, PASS_CHOICE, PONG_CHOICE, fixed_move, questions
from ml.encode import encode
from ml.model import build_model
from ml.views import (BONUS_SHOWN, DEALER_SHOWN, EIGHT_VIEWS, HONOUR_VIEWS, NUM_VIEWS, PLACE, SHOWN, SUIT_VIEWS, all_suit_views,
                      average_scores, eight_random_views, random_views, scores_in_view, show)


def renamed(tile, view):
    """The place where this view shows a tile. The bonus tiles are the tiles 34 to 45."""
    if tile is None:
        return None
    if tile < NUM_TILE_TYPES:
        return PLACE[view, tile].item()
    return NUM_TILE_TYPES + BONUS_SHOWN[view // SUIT_VIEWS].argsort()[tile - NUM_TILE_TYPES].item()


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
                   bonus=[tiles(p) for p in view.bonus], last_discard=renamed(view.last_discard, number),
                   offer_tile=renamed(view.offer_tile, number), drawn=renamed(view.drawn, number),
                   seat_wind=renamed(view.seat_wind, number), prevailing_wind=renamed(view.prevailing_wind, number),
                   dealer=DEALER_SHOWN[number // SUIT_VIEWS].argsort()[view.dealer].item(),
                   legal=[renamed_action(a, number) for a in view.legal])


def renamed_game(game, view):
    """The same hand, just dealt, with all tiles renamed: in the hands, in the wall, and the bonus tiles. The seat winds move on too,
    so another player is called the dealer. Everybody keeps their seat and their turn."""
    other = copy.deepcopy(game)
    for player in other.players:
        player.hand = [player.hand[SHOWN[view, place]] for place in range(NUM_TILE_TYPES)]
        player.bonus = [renamed(t, view) for t in player.bonus]
    other.wall = [renamed(t, view) for t in other.wall]
    other.prevailing = renamed(27 + game.prevailing, view) - 27
    other.dealer = (game.dealer - (renamed(27, view) - 27)) % 4                # East becomes ... : the dealer moves the other way
    return other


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


def test_all_views_are_different():
    everything = {tuple(SHOWN[v].tolist() + BONUS_SHOWN[v // SUIT_VIEWS].tolist()) for v in range(NUM_VIEWS)}
    assert SHOWN.shape == (NUM_VIEWS, NUM_TILE_TYPES) and len(everything) == NUM_VIEWS == 2304
    assert SHOWN[0].tolist() == list(range(NUM_TILE_TYPES)) and BONUS_SHOWN[0].tolist() == list(range(12))   # view 0 = as it is
    for number, (shown, place) in enumerate(zip(SHOWN.tolist(), PLACE.tolist())):
        assert [place[tile] for tile in shown] == list(range(NUM_TILE_TYPES))
        for first in (0, 9, 18):                                               # every suit stays together, forwards or backwards
            assert shown[first:first + 9] in [[9 * s + n for n in numbers] for s in range(3)
                                              for numbers in (range(9), range(8, -1, -1))]
        assert shown[27:31] in [[27 + (first + i) % 4 for i in range(4)] for first in range(4)]              # the winds keep their order
        assert sorted(shown[31:]) == [31, 32, 33]
        if number < SUIT_VIEWS:
            assert shown[27:] == list(range(27, NUM_TILE_TYPES))               # the first 48 views only change the suits
    for eight in (EIGHT_VIEWS, eight_random_views()):
        assert sorted((eight % SUIT_VIEWS // 6).tolist()) == list(range(8))    # every way to turn the suits around
    assert (all_suit_views() % SUIT_VIEWS).tolist() == list(range(SUIT_VIEWS))
    assert len(random_views(5000).unique()) > 1900


def test_the_game_is_the_same_in_every_view():
    """The reason why this works. Rename all tiles in the hands, in the wall and in every move: the same moves are allowed, and the
    hand ends with the same chips. Only "pure green" and a win with the dealt hand could be different."""
    wins, numbers = 0, random.Random(0)
    for seed in range(60):
        view = numbers.randrange(1, NUM_VIEWS)
        real = Game(dealer=seed % 4, prevailing=seed % 3, seed=seed)
        other = renamed_game(real, view)
        assert all((other.seat_wind(s) - real.seat_wind(s)) % 4 == PLACE[view, 27] - 27 for s in range(4))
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
    assert wins > 30


def test_show_gives_the_grid_of_the_renamed_table():
    """Changing the finished grid must give exactly the grid of a table with other tiles, questions included."""
    asked = all_questions()
    assert len(asked) > 200 and sum(q.can_chow() for _, q in asked) > 20 and sum(q.allowed[KONG_CHOICE] for _, q in asked) > 2
    states, allowed, tile, _ = as_batch(asked)
    torch.manual_seed(0)
    number = random_views(len(asked))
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
    for number in range(SUIT_VIEWS):
        view = torch.full((len(asked),), number) + SUIT_VIEWS * torch.randint(HONOUR_VIEWS, (len(asked),))
        for count in (NUM_TILE_TYPES, FIRST_CHOW, 40):
            may = allowed[:, :count]
            real = rule(states, may) if count == NUM_TILE_TYPES else rule.all_scores(states, may, tile, giver)
            seen = scores_in_view(rule, states, may, None if count == NUM_TILE_TYPES else tile, giver, view)
            assert torch.allclose(seen, real)


def test_average_scores():
    """All 48 views of the suits together: the average doesn't depend on that view any more. A single view 0 is the plain network."""
    torch.manual_seed(0)
    network = build_model("suitgrid", 49, channels=16, blocks=1, claim_head=True, chow_head=True).eval()
    asked = all_questions()[::5]
    states, allowed, tile, giver = as_batch(asked)
    with torch.no_grad():
        plain = network.all_scores(states, allowed, tile, giver)
        assert torch.allclose(average_scores(network, states, allowed, tile, giver, torch.tensor([0])), plain)
        every = average_scores(network, states, allowed, tile, giver, torch.arange(SUIT_VIEWS))
        number = torch.randint(SUIT_VIEWS, (len(asked),))
        seen, may, seen_tile = show(states, allowed, tile, number)
        again = average_scores(network, seen, may, seen_tile, giver, torch.arange(SUIT_VIEWS))
        one = torch.stack([scores_in_view(network, states, allowed, tile, giver, torch.full((len(asked),), v)) for v in range(SUIT_VIEWS)])
    assert torch.allclose(every, one.mean(dim=0), rtol=1e-4, atol=1e-4)
    for c in (PASS_CHOICE, PONG_CHOICE, KONG_CHOICE):
        assert torch.allclose(every[:, c], again[:, c], rtol=1e-4, atol=1e-4)
    assert torch.allclose(every[:, :NUM_TILE_TYPES], again[:, :NUM_TILE_TYPES].gather(1, PLACE[number]), rtol=1e-4, atol=1e-4)
    assert not torch.allclose(plain, every, atol=1e-2)                          # an untrained network isn't fair by itself


def without_names(scores):
    """The three dragons' scores in order of size. If two dragons are in exactly the same situation, it doesn't matter which of the two
    gets which score."""
    return torch.cat([scores[:, :31], scores[:, 31:34].sort(dim=1).values, scores[:, 34:]], dim=1)


@pytest.mark.parametrize("model_type, more, suits_equal, all_equal", [
    ("suitgrid", {}, False, False), ("equalviews", {}, True, False), ("equalviews", {"same_honours": True}, True, True),
    ("careful", {}, True, False), ("careful", {"same_honours": True}, True, True)])
def test_which_network_answers_the_same_in_every_view(model_type, more, suits_equal, all_equal):
    """The "equalviews" network can't tell the 48 views of the suits apart, whatever its weights are, and with same_honours it can't tell
    any views apart. A "suitgrid" can."""
    asked = all_questions()[::5]
    states, allowed, tile, giver = as_batch(asked)
    torch.manual_seed(0)
    network = build_model(model_type, 49, channels=16, blocks=2, value_head=True, claim_head=True, chow_head=True, **more).eval()
    if model_type == "equalviews":
        network.add_danger_head()
    if model_type == "careful":                                # it listens to its reader a lot, and at some tables more than at others
        torch.nn.init.constant_(network.care.bias, 5.0)
        torch.nn.init.normal_(network.care.weight)

    def dangers(places=None):
        """The six danger scores for every real tile, one after another, after the network has looked at the tables."""
        if model_type != "equalviews":
            return torch.zeros(len(asked), NUM_TILE_TYPES)
        scores = network.danger_head.scores
        scores = scores if places is None else scores.gather(1, places[:, :, None].expand_as(scores))
        return torch.cat([without_names(scores[:, :, k]) for k in range(6)], dim=1)

    def same_in(views):
        """Are the scores and the value the same as in the plain view, for each of these views?"""
        for number in views:
            view = torch.full((len(asked),), number)
            seen, may, _ = show(states, allowed, tile, view)
            with torch.no_grad():
                scores = scores_in_view(network, states, allowed, tile, giver, view)
                there = network.forward_with_value(seen, may[:, :NUM_TILE_TYPES])[1]
            yield (torch.allclose(without_names(scores), without_names(plain), rtol=1e-4, atol=1e-4)
                   and torch.allclose(there, value, atol=1e-5) and torch.allclose(dangers(PLACE[view]), danger, atol=1e-4))

    with torch.no_grad():
        plain = network.all_scores(states, allowed, tile, giver)
        discards, value = network.forward_with_value(states, allowed[:, :NUM_TILE_TYPES])
        danger = dangers()
    assert torch.allclose(discards, plain[:, :NUM_TILE_TYPES])
    on_suits = list(same_in(range(1, SUIT_VIEWS)))
    on_all = list(same_in(random.Random(1).sample(range(SUIT_VIEWS, NUM_VIEWS), 60)))
    assert all(on_suits) if suits_equal else not any(on_suits)
    assert all(on_all) if all_equal else not any(on_all)
    # It does look at everything: scores differ from tile to tile, and leaving out a line of the grid changes them.
    assert plain[allowed].std() > 0.01 and value.std() > 0.001
    for line in range(49):
        if states[:, line].std() > 0 and not (all_equal and line == 48):       # with same_honours I'm always the dealer
            without = states.clone()
            without[:, line] = 0
            with torch.no_grad():
                assert not torch.equal(network.all_scores(without, allowed, tile, giver), plain), line


def test_only_pure_green_knows_a_suit():
    """If a new pattern with certain tiles is ever added, this reminds us that the views are no longer equal."""
    assert set(GREENS) == {19, 20, 21, 23, 25, 32}                             # bamboo 2, 3, 4, 6, 8 and the green dragon
