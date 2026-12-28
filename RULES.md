# Rules encoded in the engine

This is the exact ruleset the engine (`engine/`), bots and training data follow. If your table plays differently, change the rule here **and** the matching test in `engine/test_scoring.py` or `engine/test_game.py`, then regenerate any data.

## Tiles (148)

| Group | Tiles | Copies | Notation | Numbers in code |
|---|---|---|---|---|
| Characters 1–9 | 万 | 4 each | `1m`–`9m` | 0–8 |
| Dots 1–9 | 筒 | 4 each | `1p`–`9p` | 9–17 |
| Bamboo 1–9 | 条 | 4 each | `1s`–`9s` | 18–26 |
| Winds East South West North | 东南西北 | 4 each | `E S W N` | 27–30 |
| Dragons Red Green White | 中发白 | 4 each | `Rd Gr Wh` | 31–33 |
| Seasons 1–4 | 春夏秋冬 | 1 each | `f1`–`f4` | 34–37 |
| Plants 1–4 | 梅兰菊竹 | 1 each | `g1`–`g4` | 38–41 |
| Animals | cat, rat, rooster, centipede | 1 each | `a1`–`a4` | 42–45 |

## Play

- Dealer (East) gets 14 tiles, others 13. Bonus tiles are set aside and replaced from the back of the wall, dealer first.
- A drawn bonus tile is set aside and replaced from the back immediately.
- Claims on a discard: **win > pong / kong > chow**. Only the next player may chow. If several players can win on the same discard, the one nearest after the discarder wins.
- Kongs: concealed kong (4 in hand), exposed kong (from a discard, holding 3), added kong (4th tile onto your own pong). Every kong draws a replacement from the back, so a kong cannot be declared once no live tiles are left to draw. An added kong can be **robbed** by a player who wins on that tile.
- After a pong or chow you must discard straight away.
- The hand is a **draw** when 15 live tiles remain (`RESERVE` in `engine/game.py`). No points change.
- Minimum **1 tai** to win, maximum **5 tai**.

## A full game (dealer rule)

A full game has four rounds, East, South, West and North; the round's wind is the prevailing wind. Each round, the deal starts with the first dealer and passes counter-clockwise, so every player deals at least once per round.

| What happened in the hand | Next hand |
|---|---|
| The dealer won | Same dealer again (a **repeat**) |
| Draw, and nobody holds a kong | Same dealer again (a repeat) |
| Draw, and someone holds a kong | Deal passes to the next player |
| Another player won | Deal passes to the next player |

After the round's fourth dealer passes the deal, the next round wind begins. The game ends when the North round's fourth dealer passes the deal, so a game has at least 16 hands. There is no bonus for repeats; the rule only decides who deals.

**Hand labels.** Every hand is named by its place in the game: *Game 1, East round, Dealer 4, Repeat 1* means the first game, East round, the round's fourth dealer, dealing for the second time in a row. Repeat 0 is left out of the label.

## Tai

| Pattern | Tai | Notes |
|---|---|---|
| Flower matching your seat | 1 | Per set (seasons, plants). Seat East = 1, South = 2, West = 3, North = 4 |
| Complete flower set (all 4 of one set) | 2 | Replaces that set's matching-flower tai |
| Animal | 1 each | |
| Complete animal set (all 4) | 1 | On top of the 4 for the animals, so 5 in total |
| Dragon pong / kong | 1 each | |
| Seat wind pong / kong | 1 | |
| Prevailing wind pong / kong | 1 | Stacks with seat wind when they are the same wind |
| Men qing (no pong / chow / exposed kong) | 1 | Concealed kongs allowed. Applies to discard and self-draw wins |
| All pongs (pong pong hu) | 2 | |
| Mixed terminals and honours | 2 | Pongs and a pair of only 1s, 9s and honours, with at least one of each kind. Stacks with all pongs (so 4) |
| Half flush (one suit + honours) | 2 | |
| Ping hu | 4 | See definition below. Fully concealed: also allowed with non-scoring flowers |
| Open ping hu with only non-scoring flowers | 1 | Exposed chows + flowers that don't match your seat |
| Small three dragons | 4 | Two dragon pongs + dragon pair; replaces the dragon pong tai |
| Small four winds | 4 | Three wind pongs + wind pair; replaces the wind pong tai |
| Win on kong replacement tile | 1 | |
| Win on the tile that replaces a flower or animal | 1 | Not counted for replacements during the deal. After a kong whose replacement was a flower or animal, both this and the kong tai count |
| Robbing a kong | 1 | |
| Win on the last tile | 1 | Last live draw, or the discard after it |
| **Full flush** (one suit, no honours) | **5** | Limit |
| Thirteen orphans, big three dragons, big four winds, all honours, four concealed pongs, four kongs, nine gates, heavenly hand, earthly hand | 5 | Limit |
| All terminals, pure green, kong on kong | 5 | Limit. See definitions below |
| Eight flowers, seven flowers robbing the eighth | 5 | Limit. The hand ends at once, see below |

Tai from every pattern is added up, then capped at 5. When a hand can be read more than one way, the highest-scoring reading counts.

**Ping hu** means all four sets are chows, the pair is not a dragon, your seat wind or the prevailing wind, and the winning tile completed a chow from a two-sided wait (not an edge, middle or pair wait).

| Ping hu hand | Bonus tiles held | Tai |
|---|---|---|
| Fully concealed | none, or only non-matching flowers | 4 + 1 men qing = 5 |
| With exposed chows | none | 4 |
| With exposed chows | only non-matching flowers | 1 |
| Either | any matching flower, animal or full flower set | ping hu not counted; the bonus tiles score instead |

**Four concealed pongs**: a pong completed by someone else's discard counts as exposed, so it needs a self-draw or a pair wait.

**All terminals**: four pongs and a pair of only 1s and 9s.

**Pure green**: only tiles with nothing but green on them: 2, 3, 4, 6, 8 bamboo and the green dragon (Fa), as sets or as the pair.

**Kong on kong**: you declare a kong, declare another with no discard in between, and win on the last replacement tile. Replaces the 1 tai for a kong replacement tile.

**Flower wins** need no sets and no decision. They happen the moment the 8th flower (seasons and plants; animals don't count) is drawn, also during the deal:

| Situation | Who wins | Who pays |
|---|---|---|
| You now hold all 8 flowers | You | Everyone, like a self-draw (32 each) |
| Someone draws the 8th while you hold the other 7 | You (you rob it) | The player who drew it, like a robbed kong (64) |
| You draw your 7th and another player already shows the 8th | Nobody: there is nothing to rob | |

## Points (no money: points only)

Unit price doubles per tai: 1, 2, 4, 8, 16 for 1–5 tai.

| Tai | Discard win: discarder pays for everyone | Self-draw: each other player pays |
|---|---|---|
| 1 | 4 | 2 |
| 2 | 8 | 4 |
| 3 | 16 | 8 |
| 4 | 32 | 16 |
| 5 | 64 | 32 |

## Not implemented (can be switched on later)

- **Instant kong payments.** The team's tables pay immediately for kongs. Planned as a switchable rule, **off for training**: the model learns from tai points only. The website can show kong payments in a game's running score once the amounts are settled.
- **Instant animal payments** ("bites": cat + rat, rooster + centipede) and other instant flower payments (for example for a complete flower set). The two flower wins above are normal wins and are implemented. Same treatment as kong payments: switchable, off for training.
- Bao / penalty rules for feeding a big hand.
- Seven pairs is not a winning hand.
- Self-draw itself adds no tai.

## Confirmed with the team (1 Oct 2026)

- Men qing stacks with ping hu (concealed clean ping hu = 5 tai).
- Ping hu table above.
- Draw with 15 live tiles left.
- No animal bites or bao in training.
- Kong payments: real tables pay immediately, but training uses tai points only (switchable rule, off).
- Concealed kongs are placed face up, so their tile is public (as encoded).
- Earthly hand = a non-dealer winning on their own first draw, before any claim (as encoded).

## Compared with the Seedly guide (23 Dec 2026)

The special hands follow [Seedly's Singapore mahjong guide](https://blog.seedly.sg/mahjong-probability-guide-singapore/). Every hand in its table is in the engine except seven pairs. Where the values differ, xiaopang chose to keep the team's:

| Hand | Guide | Ours |
|---|---|---|
| Full flush | 4 | 5 |
| Small three dragons | 3 | 4 (already includes the two dragon pongs) |
| Small four winds | 2 | 4 (already includes the wind pongs) |
| Men qing | Self-draw only | Also on a discard |
| Four concealed pongs | Self-draw only | Also when a discard completes the pair |
| "All pairs" | 2, next to all pongs | Not a winning hand |

The guide doesn't say whether its values include the pongs' own tai, or how patterns add up. Our reading: patterns add up (as everywhere in this file) unless the table above says "replaces". The guide describes pure green loosely as bamboo plus a Fa set; we use the usual definition (only all-green tiles), because the guide also calls it the second rarest hand.

## Data-generation conventions (not table rules)

Hands are played one after another under the dealer rule above (`TableState` in `engine/game.py`), so the data contains every seat wind and every round wind. Each hand is still scored on its own: the reward for a hand is that hand's points.
