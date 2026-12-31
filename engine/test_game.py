"""
Game-engine tests.

Run:  python -m pytest engine -q
      python -m pytest engine -q -k random --hands 10000   (longer random run)
"""

import random

from engine.game import PASS, WIN, Action, Game, HandResult, TableState, RESERVE
from engine.scoring import MIN_TAI
from engine.tiles import full_set, is_bonus, parse_tiles


def check_census(game):
    """Every playing tile exactly 4 times, every bonus tile once, wherever it is."""
    seen = game.tile_census()
    expected = {}
    for t in full_set():
        expected[t] = expected.get(t, 0) + 1
    assert seen == expected, "a tile appeared or disappeared"


def play_random_hand(seed, take_wins=True):
    """Play one hand with every seat choosing random legal moves. Checks invariants at every step."""
    rng = random.Random(seed)
    game = Game(dealer=seed % 4, prevailing=(seed // 4) % 4, seed=seed)
    steps = 0
    while not game.is_over():
        check_census(game)
        seat = game.to_act()
        options = game.legal_actions(seat)
        assert options, "the seat to act must have at least one legal move"
        if take_wins and WIN in options:
            action = WIN
        else:
            action = rng.choice(options)
        game.apply(seat, action)
        steps += 1
        assert steps < 1000, "hand never ended"
    check_census(game)
    return game


# ------------------------------------------------------------ dealing
def test_deal():
    game = Game(dealer=2, seed=42)
    sizes = [p.hand_size() for p in game.players]
    assert sizes == [13, 13, 14, 13]                       # the dealer (seat 2) has 14
    for p in game.players:
        assert all(t >= 34 for t in p.bonus)               # bonus tiles are set aside
    check_census(game)
    assert game.to_act() == 2 and game.phase == "turn"


def test_same_seed_same_hand():
    a = play_random_hand(7)
    b = play_random_hand(7)
    assert a.result == b.result


def test_everybody_remembers_what_was_thrown_since_a_hand_changed():
    """`passed`, `from_hand` and `kept` must say what an attentive player would write down: checked against the real hands, which that player
    can't see."""
    kept_hands, wins, by_surprise = 0, 0, 0
    for seed in range(150):
        rng, game = random.Random(seed), Game(dealer=seed % 4, prevailing=(seed // 4) % 4, seed=seed)
        hands = [(list(p.hand), 0) for p in game.players]      # every player's tiles after their last discard, and how many kongs they had
        since, from_hand = [[], [], [], []], [[], [], [], []]  # for each player: the tiles thrown since the hand changed, and with each change
        while not game.is_over():
            seat, options = game.to_act(), game.legal_actions(game.to_act())
            action = WIN if WIN in options else rng.choice(options)
            safe = [set(p.passed) for p in game.players]
            game.apply(seat, action)
            if action.kind == "discard":
                p = game.players[seat]
                now = (list(p.hand), sum(m.is_kong() for m in p.melds))
                if game.is_over() and game.result.winner is not None:
                    wins += 1
                    by_surprise += action.tile in safe[game.result.winner]
                elif hands[seat] == now:
                    kept_hands += 1
                    assert p.kept > 0                          # the same hand: they threw the tile they had just drawn
                else:
                    since[seat] = []
                    from_hand[seat].append(action.tile)
                    assert p.kept == 0
                hands[seat] = now
                for each in since:
                    each.append(action.tile)
                if not game.is_over():
                    for s in range(4):
                        assert list(game.players[s].passed) == since[s]
                        assert list(game.players[s].from_hand) == from_hand[s][:-3:-1]                    # the last two, backwards
    assert kept_hands > 100
    assert by_surprise == 0                                    # nobody wins on a tile that was thrown since their hand last changed


def test_illegal_move_is_refused():
    game = Game(seed=1)
    missing = next(t for t in range(34) if game.players[0].hand[t] == 0)
    for legal in (None, game.legal_actions(0)):                # also if the legal moves are handed over
        try:
            game.apply(0, Action("discard", missing), legal)
            assert False, "discarding a tile you don't have must fail"
        except ValueError:
            pass


def test_handing_over_the_legal_moves_changes_nothing():
    """apply() doesn't work out the legal moves again if it gets them. The game must go on exactly the same."""
    for seed in range(100):
        rng, game = random.Random(seed), Game(dealer=seed % 4, prevailing=(seed // 4) % 4, seed=seed)
        while not game.is_over():
            options = game.legal_actions(game.to_act())
            game.apply(game.to_act(), WIN if WIN in options else rng.choice(options), options)
        assert game.result == play_random_hand(seed).result


# ------------------------------------------------------------ random play
def test_random_hands_keep_every_rule(hands=2000):
    """Thousands of random hands: tiles never appear or vanish, wins have >= 1 tai,
    points always add to zero, and draws happen only when the wall reaches 15 tiles."""
    wins = draws = 0
    for seed in range(hands):
        game = play_random_hand(seed)
        r = game.result
        assert sum(r.deltas) == 0
        if r.winner is None:
            draws += 1
            assert game.live_tiles() <= RESERVE + 1
        else:
            wins += 1
            assert r.score.tai >= MIN_TAI
    assert wins + draws == hands
    assert wins > 0 and draws > 0


# ------------------------------------------------------------ claims
def test_i_may_chow_every_run_that_i_can_make():
    """legal_actions() has a ready-made list of the runs for every tile. Here they are looked for one by one."""
    dice, chows = random.Random(0), 0
    for _ in range(3000):
        game, tile = Game(seed=0), dice.randrange(34)
        game.phase, game.offer_tile, game.offer_from = "claim", tile, 3                 # seat 0 is the next player
        hand = game.players[0].hand = [dice.choice([0, 0, 1, 1, 2]) for _ in range(34)]
        expected = []
        for low in range(27):
            run = [low, low + 1, low + 2]
            if low % 9 <= 6 and tile in run and all(x == tile or hand[x] > 0 for x in run):
                expected.append(Action("chow", low))
        assert [a for a in game.legal_actions(0) if a.kind == "chow"] == expected
        assert not any(a.kind == "chow" for seat in (1, 2, 3) for a in game.legal_actions(seat))
        chows += len(expected)
    assert chows > 500


def test_only_next_player_may_chow_and_win_beats_pong():
    """Search random hands for a discard that one player can win on while another can pong,
    answer win + pong, and check the win is the one that happens."""
    found = False
    for seed in range(3000):
        rng = random.Random(seed)
        game = Game(seed=seed)
        while not game.is_over():
            if game.phase == "claim":
                for s in range(4):
                    if any(a.kind == "chow" for a in game.legal_actions(s)):
                        assert s == (game.offer_from + 1) % 4
                winners = [s for s in game.waiting if WIN in game.legal_actions(s)]
                pongers = [s for s in game.waiting if Action("pong") in game.legal_actions(s)
                           and s not in winners]
                if winners and pongers:
                    while not game.is_over() and game.phase == "claim":
                        s = game.to_act()
                        a = WIN if s in winners else Action("pong") if s in pongers else PASS
                        game.apply(s, a)
                    assert game.result.winner in winners
                    found = True
                    break
            seat = game.to_act()
            options = game.legal_actions(seat)
            game.apply(seat, WIN if WIN in options else rng.choice(options))
        if found:
            break
    assert found, "no win-versus-pong situation found"


# ------------------------------------------------------------ special wins (hands from the Seedly guide)
FLOWERS = "f1 f2 f3 f4 g1 g2 g3 g4"


def stacked_wall(dealer="", second="", draws="", back=""):
    """
    A full wall with chosen tiles in chosen places; the rest is filled up with leftover playing
    tiles first, and leftover flowers and animals in the middle of the wall, far from any draw.
      dealer, second: the first tiles dealt to seat 0 (14 tiles) and seat 1 (13)
      draws:          the first normal draws after the deal (seat 1 draws first, then 2, 3, 0)
      back:           replacement tiles, in the order they are taken from the back
    """
    wall = [None] * 148
    for start, text in ((0, dealer), (14, second), (53, draws)):
        for i, t in enumerate(parse_tiles(text)):
            wall[start + i] = t
    for i, t in enumerate(parse_tiles(back)):
        wall[147 - i] = t
    left = full_set()
    for t in wall:
        if t is not None:
            left.remove(t)
    bonus = [t for t in left if is_bonus(t)]
    playing = [t for t in left if not is_bonus(t)]
    random.Random(0).shuffle(playing)
    for i in range(100, 100 + len(bonus)):
        wall[i] = bonus.pop()
    return [t if t is not None else playing.pop() for t in wall]


def pass_and_discard(game, stop):
    """Nobody claims or wins; everyone throws their lowest tile, until stop(game) or the end."""
    while not game.is_over() and not stop(game):
        seat = game.to_act()
        options = game.legal_actions(seat)
        game.apply(seat, PASS if PASS in options else next(a for a in options if a.kind == "discard"))


def test_eight_flowers_win_at_once():
    # The dealer is dealt 7 flowers and draws the 8th on their next turn (4th draw after the deal).
    game = Game(wall=stacked_wall(dealer="f1 f2 f3 f4 g1 g2 g3", draws="1m 2m 3m g4"))
    assert not game.is_over()
    pass_and_discard(game, lambda g: False)
    r = game.result
    assert (r.winner, r.discarder, r.self_draw) == (0, None, True)
    assert r.score.patterns == [("Eight flowers", 5)] and r.deltas == [96, -32, -32, -32]
    check_census(game)


def test_seven_flowers_rob_the_eighth():
    # The dealer holds 7 flowers and seat 1 draws the 8th: seat 1 pays for everyone.
    game = Game(wall=stacked_wall(dealer="f1 f2 f3 f4 g1 g2 g3", draws="g4"))
    pass_and_discard(game, lambda g: False)
    r = game.result
    assert (r.winner, r.discarder, r.self_draw) == (0, 1, False)
    assert r.score.patterns == [("Seven flowers robbing the eighth", 5)] and r.deltas == [64, -64, 0, 0]
    check_census(game)


def test_seventh_flower_does_not_rob_one_already_shown():
    # Seat 1 already shows g4 when the dealer draws their 7th flower: there is nothing to rob.
    game = Game(wall=stacked_wall(dealer="f1 f2 f3 f4 g1 g2", second="g4", draws="1m 2m 3m g3"))
    pass_and_discard(game, lambda g: len(g.players[0].bonus) == 7)
    assert not game.is_over() and len(game.players[0].bonus) == 7


def test_flower_wins_during_the_deal():
    game = Game(wall=stacked_wall(dealer=FLOWERS))
    assert game.is_over() and game.to_act() is None
    assert game.result.winner == 0 and game.result.deltas == [96, -32, -32, -32]
    check_census(game)
    # Dealer shows 7, then seat 1 shows the 8th. Seat 1's animal must not get lost.
    game = Game(wall=stacked_wall(dealer="f1 f2 f3 f4 g1 g2 g3", second="g4 a1"))
    assert game.is_over() and game.result.deltas == [64, -64, 0, 0]
    check_census(game)


def test_win_on_the_tile_that_replaces_a_bonus_tile():
    # Seat 1 waits for 1s or 4s, draws an animal, and gets 4s from the back.
    wait = "123m 456p 789s 23s 99m"
    game = Game(wall=stacked_wall(second=wait, draws="a1", back="4s"))
    pass_and_discard(game, lambda g: g.to_act() == 1 and g.phase == "turn")
    assert ("Win on flower/animal replacement", 1) in game.win_score(1).patterns
    # The same tile from the front of the wall doesn't get it.
    game = Game(wall=stacked_wall(second=wait, draws="4s"))
    pass_and_discard(game, lambda g: g.to_act() == 1 and g.phase == "turn")
    assert "Win on flower/animal replacement" not in [name for name, _ in game.win_score(1).patterns]


def test_kong_on_kong():
    # Kong, replacement 9p, kong again, replacement 8s wins.
    hand = "1111m 2222p 345s 67s 9p"
    game = Game(wall=stacked_wall(dealer=hand, back="9p 8s"))
    game.apply(0, Action("kong", 0))
    game.apply(0, Action("kong", 10))
    patterns = [name for name, _ in game.win_score(0).patterns]
    assert "Kong on kong" in patterns and "Win on kong replacement" not in patterns

    # One kong only: the ordinary 1 tai.
    game = Game(wall=stacked_wall(dealer="1111m 234p 345s 67s 9p 9p", back="8s"))
    game.apply(0, Action("kong", 0))
    patterns = [name for name, _ in game.win_score(0).patterns]
    assert "Win on kong replacement" in patterns and "Kong on kong" not in patterns

    # A discard in between breaks the chain.
    game = Game(wall=stacked_wall(dealer=hand, back="9p 8s"))
    game.apply(0, Action("kong", 0))
    assert game.kongs_in_a_row == 1
    pass_and_discard(game, lambda g: g.phase == "turn" and g.to_act() == 1)
    assert game.kongs_in_a_row == 0


# ------------------------------------------------------------ dealer rule
def test_dealer_rule():
    table = TableState()
    win_by = lambda s: HandResult(winner=s)
    drawn = HandResult(winner=None)

    table.next_hand(win_by(0), any_kong=False)       # dealer wins: stays
    assert (table.dealer, table.repeat) == (0, 1)
    table.next_hand(drawn, any_kong=False)           # draw, no kong: stays
    assert (table.dealer, table.repeat) == (0, 2)
    table.next_hand(drawn, any_kong=True)            # draw with a kong: passes
    assert (table.dealer, table.repeat, table.dealer_number) == (1, 0, 2)
    table.next_hand(win_by(3), any_kong=False)       # someone else wins: passes
    assert (table.dealer, table.dealer_number) == (2, 3)
    table.next_hand(win_by(0), any_kong=False)
    table.next_hand(win_by(0), any_kong=False)       # 4th dealer passes: South round
    assert (table.dealer, table.prevailing, table.dealer_number) == (0, 1, 1)
    for _ in range(12):                              # through West and North rounds
        table.next_hand(win_by((table.dealer + 1) % 4), any_kong=False)
    assert (table.prevailing, table.game_number) == (0, 2)
