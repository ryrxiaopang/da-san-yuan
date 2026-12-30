# Progress log

A dated record of what was done, what came out of it, and why decisions were
made. Newest entries go at the top of each section. Plan and conventions live in
[CLAUDE.md](CLAUDE.md); this file is the history.

## Tasks by week

### What is each discard worth? (from 2026-12-28): estimates for the learning platform

| Task | Status |
|---|---|
| Chips for every possible discard, with a margin of error and the reasons | Done: `ml/discard_values.py` |
| Imagine the hidden tiles realistically (the "hand reader" network) | Done: a small one (10,000 hands, CPU) and a bigger one (100,000 hands, GPU) |
| Check against real hands: are the values right, are the margins honest? | Done on 2,000 positions with two bots: the gaps between discards are right, and so are the values (until 2026-12-31 the check itself had a mistake, see below) |
| Show a position with every discard's value and the reasons in words, also as JSON | Done: `tools/explain_discards.py` |
| Bots that decide their own pongs, kongs and chows, and the new kind of network | Done: `claims_avg` has its own hand reader. The next one comes when the best bot is settled |
| Live hints: one fast network that learned from these playouts | A small trial works: it knows 73% of the gaps between discards (branch `hint-network`). The real one comes when the demo's bot is final |

### Learned chows (from 2026-12-28): step 4 of the roadmap

| Task | Status |
|---|---|
| Find out on practice hands when a chow pays, and make that the starting rule (`BalancedChowBot`) | Done: `bots/plan_bot.py` |
| The network can answer "chow, and which run?" (chow head), in self-play, PPO and at the table | Done: `ml/decisions.py`, `ml/model.py` |
| Is that rule right, and does the network copy it well? | Done 29 Dec: the rule stays, and the copy learns from 3.5 times as many hands |
| Training that keeps the fixed chow rule, for a fair control run | Done 29 Dec: `ml/train_ppo.py` |
| Copy the rule (`tools/make_claim_clone.py --chow`), check run, 3 long runs, 100,000-deal tests, control run | Commands written and rehearsed, not started. The pong/kong bots have to be checked first |

### Learned pongs and kongs (from 2026-12-28): step 3 of the roadmap

| Task | Status |
|---|---|
| The network can answer "pass, pong or kong?" (claim head), in self-play, PPO and at the table | Done: `ml/decisions.py`, `ml/model.py` |
| Copy a fixed pong/kong rule first, so PPO starts from the level we have (`tools/make_claim_clone.py`) | Done: 94.6% the same answer as the balanced bot's rule, almost as strong (see below) |
| Short check run of PPO on discards + claims (60 rounds) | Done: healthy, its own answers are at least as good as the rule's (see below) |
| Long runs, 3 seeds, then 100,000-deal tests against the bot they start from and against its own fixed-rule version | Done: +0.16 to +0.18 vs the start, +0.02 to +0.05 vs the fixed-rule version (see below) |
| Control: the same training with the fixed rule | Done: the network's own pongs and kongs beat it by +0.08 |
| Average of the three networks, and 300 more rounds with a faster recipe | Done: +0.05 vs each of them, then +0.12 more. Best bot: `claims2_3.pt` |

### Clone of the balanced bot (from 2026-12-23): a stronger start for RL

| Task | Status |
|---|---|
| Collect the balanced bot's discards (`--teacher balanced_discards`) | Code done and tested; the 105,000 hands are not collected yet |
| Train the clone and its critic, check them (`tools/make_balanced_clone.py`) | Script done and tried on tiny data; the real run is not started |
| RL from the new clone | After the clone is checked |

### Opponent bots (from 2026-12-22, next to the RL training)

| Task | Status |
|---|---|
| High-tai, balanced and defensive bots, with tests | Done: `bots/plan_bot.py`, `bots/defensive_bot.py` |
| Check that each one plays its style, and score them against GreedyBot | Done: balanced +0.986, defensive +0.035, hightai −0.293 chips per hand |
| First look: RL bot against each style | Done: ahead of greedy, level with defensive and hightai, behind balanced (−1.108) |
| Train the RL bot against the styles, keep one for testing only | Not started |

### Winter Week 3 (from 2026-12-17): first reinforcement learning (REINFORCE)

| Task | Status |
|---|---|
| REINFORCE self-play script with a baseline, and tests | Done: `ml/train_reinforce.py` |
| RL starting from the clone | Done: beats GreedyBot by +0.137 chips per hand (CI +0.080 to +0.194) |
| RL from scratch (random weights): does it learn at all? | Done: yes, −4.41 to −2.00 chips per hand, then it gets stuck |
| PPO from the clone, compared with REINFORCE over 3 seeds each | Done: `ml/train_ppo.py`; both beat GreedyBot, level with each other (see below) |
| PPO with a weaker pull toward the clone (KL weight 0.005) | Done: +0.39 to +0.47 vs GreedyBot, beats the first PPO bots (see below) |
| PPO from the balanced-bot clone, new scoring | Done: beats the balanced bot by +0.43 to +0.47 over 3 seeds (see below) |
| PPO training resumes after a power cut | Done: `--resume` |
| PPO tuning (KL penalty, exploration, reward scaling) and round 3 | Done: no big win from settings; 300 more rounds give +0.12 to +0.16 vs the round 2 bot (see below) |
| PPO round 2: carry on from the round 1 bots, with style bots at the table or self-play only | Done: a small gain (+0.09 to +0.22 vs round 1); self-play only is the best bot (see below) |

### Winter Week 2 (from 2026-12-14): fair evaluation, and a critic for RL

| Task | Status |
|---|---|
| Duplicate evaluation script: same deals, seats rotated, chips per hand with a 95% CI | Done: `tools/evaluate.py` |
| Value head (critic) on both models, trained on chips per hand, so the clone loads into PPO | Done: frozen clone + critic trained on 80,000 hands (see below) |
| (Week 3 item, done early) Duplicate matches of the clones vs GreedyBot; Milestone 1 = CI includes 0 | Done: both clones level with GreedyBot over 10,000 deals |

### Winter Week 1 (from 2026-12-14): more data, retrain the discard clone locally

| Task | Status |
|---|---|
| Train on the local GPU (RTX 5070) instead of Colab | Done: CUDA PyTorch in the repo's `.venv` |
| Collect 15,000+ GreedyBot hands | Done: 20,000 hands, 850,343 discards |
| Retrain the ResNet clone with dropout, report held-out agreement | Done: suitgrid 99.23%, team ResNet 98.43% on 5,000 fresh hands (see below) |
| Explore one RL algorithm besides PPO (mentor feedback) | REINFORCE done in Week 3; DQN not started |
| Reach 95% held-out agreement | Done: both models pass it when trained on 15,000 hands on the GPU |
| Save the work on a branch + PR, update docs for teammates | Done: branch `week1-clone` |

## Log

### 2026-12-31: The chip values work with the newest bots too (branch `discard-values-chow`)

**Why.** The best bots now have a new kind of network (`equalviews`) and may soon decide chows. When the final bot is chosen, its hand reader and the chip
values should work right away.

**Done.** This branch joins `discard-values-pong-kong` with the newest code (`equal-honours`, which also contains the chows and the faster games).
- The playouts ask the bot about chows too if it decides them itself. If not, they use its fixed chow rule. That is what `NetworkBot` does at a real table.
- 8 example positions with `claims_avg` and `bppo_s0` give exactly the same values as on the old branch, in 17% less processor time (the faster games).

**Two things I found on the way**
- *The values were a little different at first, and the playouts slower instead of faster.* On processors that can do it, the playouts calculate with 16-bit numbers, because
  that is about twice as fast. Since `faster-learning` the network has its own switch for that (`body_type`), and "off" also turned off what
  the playouts had switched on. Training a hand reader on the graphics card would have lost its short numbers in the same way. Now "off" means: use whatever the caller
  has chosen (`_calculate_with` in `ml/model.py`). A test looks at the numbers inside the network.
- *The new network can find two tiles exactly equally good,* for example 4s and 6s if everything it sees in that suit is symmetric. Then only rounding decides, and that can be
  different for one table and for many tables at once. For the values it doesn't matter, because both tiles are worth the same. For the test that compares the two
  ways of playing it does, so there such a network gets a tiny preference for low tiles.

**How to check:** `python -m pytest engine bots ml tools -q` (312 passed, 1 skipped)

**Next, when the final bot is chosen** (16 + 26 minutes on the graphics card with 14 workers, then the sharper check):
```bash
python ml/train_reader.py --bot net:runs/BOT.pt --hands 100000 --test-hands 2000 --workers 14 --passes 10 --out runs/reader_BOT.pt
python tools/check_discard_values.py --bot net:runs/BOT.pt --reader runs/reader_BOT.pt --positions 2000 --worlds 64 --workers 14
python tools/check_zero_sum.py --bot net:runs/BOT.pt --reader runs/reader_BOT.pt --hands 5000 --workers 14
```

### 2026-12-31: The winds, dragons and flowers have equal views too, and averaging two runs helps a lot (branch `equal-honours`)

**The idea.** After the suits (entry below) the honours were left. What counts about a wind is whose wind it is, not its name: move all four winds on by one,
together with everybody's seat wind, the round wind and the flower numbers, and the table is still the same problem. The three dragons are worth the same, and so
are the two sets of flowers. That makes 4 × 6 × 2 = 48 more equal views, and 48 × 48 = **2,304 together** (`ml/views.py`).

**How the network does it** (`same_honours=True` in `EqualViewsNet`). Before it looks at a table, it puts the honours in a fixed order: my own wind first, then those
of the next, the opposite and the previous player. The dragon I hold most of comes first, and so on. So it always feels as if it was sitting East. At the
end the scores go back to the real tiles. It doesn't need more weights or more time.

**Teaching it** (`tools/teach_views.py --same-honours`, 4 minutes). `equal_0` answered 40,000 hands in different views, and its copy learned the averages in 6 passes. On other
hands it now picks the same favourite as the average of 48 views in 97.2% of the questions (before: 93.4%).

**Then six training steps with the right learning rate** (`--lr 1.05e-4 --claim-lr 1.05e-4`, half as fast as the old network, 100 rounds of 4,096 hands each). `a` and `b`
both start from `equal_0h`. `b` uses temperature 16 instead of 8, so it tries more other moves.

**Results** (100,000 deals each)

| Match | Chips per hand |
|---|---|
| `equal_0h` (the honours have equal views too) against `equal_0` | +0.004 (−0.039 to +0.048): level |
| `equal_a3` (three steps, temperature 8) against `equal_0h` | +0.055 (−0.000 to +0.110) |
| `equal_b3` (three steps, temperature 16) against `equal_a3` | +0.042 (−0.014 to +0.097) |
| **`equal_ab`** (the average of the weights of `a3` and `b3`) against `equal_a3` | **+0.130** (+0.082 to +0.178) |

**What I learned from it**
- The smaller learning rate is right: all six steps stayed healthy, and pongs were taken 36% to 49% of the time. Only one single round (round 70 of `b2`) moved the network
  much further than the others, and the rounds after it were normal again.
- Teaching the equal honours brought nothing at the table, but cost nothing either. New lessons about one wind or dragon now count for all of them.
- Temperature 16 is probably a little better, but the difference is too small to be sure. After 300 rounds the network was almost as sure of itself as with 8, because
  it simply made its scores bigger.
- *Averaging is worth more than 300 rounds of training.* Every lesson moves the network a bit in the right direction, and a bit in a random one, because of the luck in its
  4,096 hands. The two runs started at the same place, but the ways they went only match by 0.40 (1 = the same direction, 0 = nothing in common). In the average the
  two chance parts partly cancel out. A rough estimate from these matches: chance costs every single run 0.1 to 0.3 chips per hand. So the next step is to make the
  lessons less random (a better critic), and to save an average of the network over many rounds.

**Best bot so far: `equal_ab.pt`.**

**Checked**
- A whole hand played in one view and again in another, with all moves renamed, now with random winds, dragons and flowers too: the same moves are allowed at every
  step, and the same chips at the end.
- A network with `same_honours=True` and random weights gives the same scores in all kinds of views.

**How to check:** `python -m pytest ml/test_views.py tools/test_teach_views.py ml/test_model.py -q`

### 2026-12-31: The three suits are worth the same, and now the network knows it (branch `equal-views`)

**Why.** Two hands that only differ in the name of a suit are the same problem: a hand with 123 in dots is as good as the same hand with 123 in bamboo. And
1 to 9 is the same as 9 to 1. So every table can be looked at in 48 equal ways: 6 orders of the suits × each suit forwards or backwards (2 × 2 × 2).
(The only exception is the very rare "pure green" hand, which only exists in bamboo.) The right answer is always the same tile, just under another name. Our
networks don't know that. They have to learn every lesson again for each suit, and what they learned by accident in one suit is wrong in the others.

**How big is the problem?** Measured with the best bot, `claims2_3`:
- When all numbers are turned around, it throws another tile in 25% of the cases. Its favourite differs from the average of its own 48 answers in 12%.
- *A test without any training:* the same network, but it looks at every hand in 8 of the 48 ways and averages its scores. It beats itself by **+0.105 chips
  per hand** (+0.053 to +0.157, 100,000 deals). That is almost as much as the last 300 rounds of training brought (+0.122).

Looking 8 times makes the network's part of a game 8 times slower, so this is only a test. The better way is a network that can't tell the 48 ways apart.

**The new network, `EqualViewsNet` ("equalviews" in `ml/model.py`).** It looks like the old one (`suitgrid`: 128 channels, 6 blocks), with three changes:
- All three suits go through the same weights, and only the average over the suits tells a suit what is in the other ones.
- Every filter that slides along the numbers 1 to 9 is used twice, forwards and turned around. If a pattern counts at 2-3-4, it counts at 8-7-6 as well.
- The last layer reads the whole hand six times (three suits × two directions) with the same weights. In the old network that layer had 1.2 million weights.

So it has 838,549 weights instead of 1,915,750, and its answers are the same in all 48 ways, whatever the weights are. Playing takes about the same time as before,
learning from a batch about 20% longer. The input grid didn't change.

**Moving the best bot into the new network** (`tools/teach_views.py`, 13 minutes). `claims2_3` played 100,000 hands (5.1 million questions) and answered each question in
8 views. A fresh network learned the averaged answers in 10 passes. On other hands it gives the same answer as the average of all 48 views in 92.5% of the
questions. `claims2_3` itself does that in 87.7%.

**Results** (100,000 deals each)

| Match | Chips per hand |
|---|---|
| `claims2_3` that averages 8 views, against itself | +0.105 (+0.053 to +0.157) |
| **`equal_0`** (the copy in the new network) against `claims2_3` | **+0.114** (+0.060 to +0.168) |

So the copy is better than the bot it learned from, with half as many weights. **Best bot so far: `equal_0.pt`.**

**The new network needs a smaller learning rate.** The first training step (`equal_1`) used the settings of the old network (`--lr 2.1e-4 --claim-lr 8.4e-4`).
Every round moved it about three times as far (KL 0.02 instead of 0.007). After 43 rounds its pong answers suddenly jumped: it took 14% of the pongs instead of 41%.
That bot was thrown away. The reason: one weight now takes part in many more answers. I measured how far a single learning step can move "take the pong" against "pass",
if all weights move together: 39 points in `equal_0`, but 21 and 24 in two old networks (at temperature 8 a difference of 8 points already changes a 50% chance to 73%).
So the next runs use half the learning rate, and the claim head no longer learns faster than the rest.

**Checked**
- A whole hand played in one view and again in another, with all moves renamed: the same moves are allowed at every step, and the same chips at the end.
- The new network with random weights gives the same scores in all 48 views. The old network doesn't.
- The new network can learn: from the same 300 hands it copies the best bot as well as a fresh old network does (63.3% and 63.8% same discards).
- PPO, the matches and the chow head work with it. The tests for the network, PPO and the decisions run with both networks.

**How to check:** `python -m pytest ml/test_views.py tools/test_teach_views.py ml/test_model.py ml/test_ppo.py -q`

### 2026-12-31: The chip values are not too high, our check was unfair (branch `discard-values-pong-kong`)

**Result.** The best pong/kong bot of that day (`claims_avg`) has its own hand reader. The gaps between its discards have the right size, and
the values themselves are right on average too. On 2026-12-29 we wrote that the values are about 0.3 chips too high. That was a mistake in the
check, not in the tool.

**The new reader** (`runs/reader_claims.pt`) learned from 100,000 hands of `claims_avg`, 16 minutes on the GPU. On new hands it beats dealing at
random by 0.399 (surprise 2.941 against 3.340). The reader of `bppo_s0` only gets 0.319 ± 0.009 on this bot.

**What the check said first:** 2,000 positions, 64 worlds each, 26 minutes. The gaps are perfect (slope 1.00 ± 0.09), but the values are
+0.47 ± 0.32 chips too high. With the imagined hands the other three won about 1.5 of 100 hands less than with the real ones, so the
imagined opponents looked too weak.

**The cause: the check picked its positions unfairly.** It played a hand to the end and then picked one of its discards. In a hand with 20
discards each of them has a chance of 1 in 20, in a hand with 60 only 1 in 60, so discards from short hands came up too often. And a hand is
short because somebody was strong. A player can't know that yet at the moment of the discard, so in short hands an honest estimate is too high,
and in long hands too low:

| Discards in the hand | `claims_avg`: estimate minus truth | `bppo_s0`: estimate minus truth |
|---|---|---|
| fewer than 30 | +1.25 ± 0.92 | +1.65 ± 0.71 |
| 30 to 39 | +1.37 ± 0.73 | +1.09 ± 0.63 |
| 40 to 49 | +0.59 ± 0.65 | 0.00 ± 0.50 |
| 50 to 59 | −0.17 ± 0.65 | +0.14 ± 0.63 |
| 60 or more | −0.56 ± 0.64 | −1.11 ± 0.65 |

That is no mistake of the estimate. It only has to be right over all discards, and the short hands had too much weight. We played the 2,000 hands
of both checks again to count the discards in them. If every discard counts equally:

| Bot, each with its own reader | One discard per hand (unfair) | **Every discard counts equally** | Size of the gaps (slope, 1 = right) |
|---|---|---|---|
| `claims_avg` | +0.47 ± 0.32 | **+0.22 ± 0.32** | 1.01 ± 0.09 |
| `bppo_s0` | +0.31 ± 0.28 | **+0.01 ± 0.29** | 0.99 ± 0.13 |
| Both together | | **+0.10 ± 0.21** | |

The change can't be luck: it is 0.24 chips for the first bot (95%: 0.15 to 0.34) and 0.30 for the second (0.21 to 0.39).

**The check is repaired.** `tools/check_discard_values.py` now draws a turn number *before* a hand is played. If the hand is over by then, the
next hand gets a try. So every discard of every hand has the same chance. A new test tries it with hands of 20 and of 60 discards.

**A sharper check: `tools/check_zero_sum.py`.** What one player wins the others lose, so the chips of the four players always add up to 0, and
honest estimates must do the same. The tool draws a turn, for example the 7th, and asks for the value of the 7th discard for all four players, each
with what that player can see. (If the hand is over before a player gets there, it takes the chips they really got.) The luck of the real hidden
tiles is not in the way here, so it takes about a quarter of the time to get the same margin, and it doesn't need the real hands at all. A test lets
the tool "imagine" exactly the real tiles: then the four values must add up to exactly 0 in every hand, and they do.

First result (`claims_avg`, 772 hands, 8 worlds for each player, still running): the values are too high by +0.15 ± 0.38 chips.

**What else used this way of picking?** The hand reader learns from a fixed share of all discards, which is fair. Two small numbers from
2026-12-29 change: the imagined opponents are not "a little too weak" (+0.05 ± 0.02 steps further from ready than real ones), but
exactly as strong as the real ones
(0.00 ± 0.03 steps, 770 hands). And "I win" is not 0.6 percentage points too high there, but −0.1 ± 0.6.

**The lesson for every test:** decide what to look at before you know how it ends.

**The example hands with the new bot** (1,000 worlds each; the positions are the old ones, only who plays on is new):

| Position | Discard | `bppo_s0` | `claims_avg` |
|---|---|---|---|
| Which wait? | 3m: ready, 8 tiles finish the hand | **+6.1** | **+6.3 ± 0.6** |
| | 6m: ready, 4 tiles finish the hand | +4.1 | +4.5 ± 1.2 |
| Quick or big? | 9m: stay ready for a small hand | +2.3 | +2.8 ± 1.0 |
| | 1p: give that up for a big hand | +2.8 (too close to call) | +3.9 ± 1.4 (too close to call) |
| Push or give up? | 6s: stay close to ready | −5.5 | −4.6 ± 1.0 |
| | 3m: break the hand with a safe tile | **−3.0** | **−2.7 ± 0.4** |
| Keep the pairs? | 4m: what `bppo_s0` throws | +11.9 | +16.1 ± 2.1 |
| | 5s: go for runs only (ping hu) | **+16.0** | +15.9 ± 2.1 (too close to call) |

Only the last one changed. `bppo_s0` pongs too easily and breaks the ping hu that way. The new bot can still go for runs after 4m, so 4m is no mistake
any more. That is what the value means: what a discard brings if you play on like *this* bot.

**Next:** there are stronger bots already. When the best one is settled it gets its own reader, and then both checks (together about 50 minutes with
14 workers).

### 2026-12-31: Quick chip values: 4 times as many positions help a lot (branch `hint-network`)

**Result.** The same recipe with 43,198 positions instead of 10,775 explains **73% ± 6%** of the gaps between discards (before: 58% ± 6%). On the same
test positions that is +15 ± 6 points. Its typical error per gap is 2.4 chips. The exact tool needs about 70 worlds, so 700 hands played to the end, to
be that exact. The hint network needs one look.

| Network | Positions | Explains | Averaged over 12 versions | Typical error per gap |
|---|---|---|---|---|
| Later turns and lambda 0.7 (the best one of 2026-12-29) | 10,775 | 55% ± 7% | 58% ± 6% | 2.9 chips |
| **The same with more positions** | 43,198 | 71% ± 6% | **73% ± 6%** | 2.4 chips |

One training run each, on one CPU core. The bigger one was cut off after 6 of 8 passes, so there may be a little more in it.

**How many hands for the real one?** With 4 times as many positions, the part that isn't explained went from 42% to 27%. If it goes on like that, 25,000
hands would explain about 80% and 100,000 hands about 87%. That is a guess from two points. 25,000 hands take about half an hour with 14 workers and the
graphics card, 100,000 about 2 hours (also estimates).

**Does it play better than its bot now?** No. The same kind of match as on 2026-12-29 (2,048 deals, walls from 7,500,000, one look per hand):

| The player throws ... | Chips per hand against the bot | Other tile than the bot |
|---|---|---|
| always the tile with the highest quick value | −0.82 ± 0.34 (small network: −1.17 ± 0.35) | 47% of the discards |
| ... only if it is more than 1 chip better than the bot's tile | +0.02 ± 0.27 | 7% |
| ... only if it is more than 2 chips better | +0.16 ± 0.19 | 2% |

So it is getting closer, but `quick_values()` keeps naming the bot's own choice as the best one, unless another tile is clearly better.

**Also repaired:** the training stopped a second time at *one* later moment of every position. That is the mistake from the check of the exact tool (see the
entry above this one): short hands count too much. Now every later moment has the same small chance. The two networks in the table were still trained the old way.

### 2026-12-31: The network decides its own pongs and kongs, and does it better than the fixed rule (branch `train-pong-kong`)

**Result.** Three long runs (300 rounds each, seeds 21, 22, 23) from the best discard bot (`r3_s2`) with a copy of the balanced bot's
pong/kong rule. Matches between networks have 100,000 deals, those against the rule-based bots 40,000. Chips per hand, 95% CI in brackets:

| Bot | against its start (same discards, fixed rule) | against itself with the fixed rule | against 3 balanced | against balanced + hightai + defensive |
|---|---|---|---|---|
| `claims_s0` | +0.171 (+0.117 to +0.225) | +0.048 (+0.017 to +0.078) | +1.270 (+1.175 to +1.364) | +2.307 (+2.205 to +2.409) |
| `claims_s1` | +0.175 (+0.122 to +0.229) | +0.049 (+0.018 to +0.079) | +1.262 (+1.168 to +1.356) | +2.273 (+2.173 to +2.373) |
| `claims_s2` | +0.161 (+0.108 to +0.214) | +0.018 (−0.011 to +0.047) | +1.235 (+1.141 to +1.329) | +2.279 (+2.179 to +2.380) |
| `claims_control` (the fixed rule decides all the time) | +0.156 (+0.107 to +0.206) | | | |

- *Success rule:* the new bot beats its start on 3 seeds. **Met: +0.16 to +0.18 every time.**
- *Against the old best bot* (`r3_s2` with GreedyBot's rule): `claims_s0` wins by **+0.493** (+0.438 to +0.548). About +0.33 of that is the
  better fixed rule, the rest is the training. In the same way, most of the jump against the balanced bot (from +0.65 to about +1.25) comes from
  that rule.
- *Where does the training gain come from?* Mostly from better discards. The control run had exactly the training of `claims_s0` (same seed, same
  settings), only the fixed rule kept deciding the pongs and kongs, and it gained +0.156 as well. The network's own pongs and kongs bring about
  +0.04 (second column, average of the three). In a direct match `claims_s0` beats the control run by **+0.076** (+0.023 to +0.129). So it
  pays to let the network decide them, but it is the smaller part. (One control run against one of the three seeds, so the exact size is uncertain.)
- *The average of the three is better than each of them.* `claims_avg.pt` is a network in which every weight is the mean of the three. It
  beats `claims_s0` by +0.055 (+0.010 to +0.101), `claims_s1` by +0.041 (−0.005 to +0.086) and `claims_s2` by +0.055 (+0.010 to
  +0.101). The reason: all three learned the same lessons, plus some random mistakes of their own, and those partly cancel out. (The same
  trick brought nothing for the three bots of round 3: 0.00 ± 0.09.)
- *A faster recipe* (branch `faster-learning`: one pass over each batch with bigger steps, 512 deals a round, 16-bit numbers while learning,
  skipping answers the network was sure of). 300 rounds from the average, twice as many hands as one of the long runs, took 25 minutes and
  gave +0.122 (+0.067 to +0.177) against it. **Best bot so far: `claims2_3.pt`.** This tests the whole recipe, not its parts.

**What it learned about pongs.** Every bot played 10,000 hands, and each of its 48,000 pong and kong questions was played to the end both ways on the
same wall (`tools/analyze_claims.py`). "Worth" = the chips it brings on average to say yes instead of passing, over all questions of that kind. The two
numbers are the lowest and the highest of the three bots:

| Kind of question | The fixed rule says yes | The networks say yes | Worth of yes (chips, ± about 0.3 to 1) |
|---|---|---|---|
| Pong of a dragon, my wind or the round wind | 88% | 81% to 86% | +2.3 to +3.3 |
| Pong of another wind | 58% | 56% to 60% | −0.9 to 0.0 |
| Pong of a 1 or 9 | 57% | 51% to 54% | −1.1 to −0.5 |
| Pong of a 2 to 8 | 51% | 44% to 49% | −1.8 to −1.3 |
| Pong that brings the hand closer to a win | 81% | 69% to 75% | +1.1 to +1.2 |
| Pong that doesn't | 7% | 13% to 16% | −4.7 to −4.2 |
| Pong with a hand that is still closed | 54% | 47% to 51% | −1.5 to −1.3 |
| Pong with a hand that is open already | 81% | 78% to 83% | +3.0 to +3.3 |
| Pong that gives up a closed ping hu | 2% | 1% to 2% | −8.8 to −8.3 |
| Kong of four tiles in my own hand | 39% | 27% to 32% | −2.3 to −1.7 |
| Kong with the fourth tile of my own pong | 61% | 48% to 56% | −1.8 to −0.8 |

- *Are its answers better than the rule's?* Yes, a little: +0.06, +0.06 and +0.11 chips per hand and player (each ± 0.11), so **+0.08 ± 0.06** for the
  three together. Compared with GreedyBot's rule it is +0.65 to +0.77 (± 0.2).
- The networks take fewer cheap pongs than the rule, above all with a closed hand. They also say yes more often to pongs that don't bring the hand
  closer. That can be right, for example for a dragon, which brings a tai.

**Single hands, played out many times.** 60 random moments where `claims_s0` and the fixed rule answer differently, each played to the end
at least 500 times with both answers. Every time the hidden tiles are dealt anew, from what the player can know (hand reader of branch
`discard-values-pong-kong`). The network is clearly right in 10, the rule in 3, and 47 are too close to call. On average the network's
answer brings +0.65 ± 0.48 chips more in such a moment. Such a moment comes up about 0.16 times per hand and player.
- *The pattern:* the network passes cheap pongs. A closed hand has 1 tai by itself and 5 as a ping hu, while most hands after a small pong win with 1 tai.
- *Its mistakes:* it also passes some pongs that make a cheap hand ready at once, and it breaks a one-suit hand for a small win.
- *Is the method fair?* With the real hidden tiles, all 283 test games end exactly like the real ones. And over 363 other moments the real
  result (+0.1 ± 3.1) and the imagined one (+0.5 ± 0.6) agree.

**Two interruptions.** A Windows update restarted the PC on 29 December at 22:47 (2 h 20 min lost), and the PC was shut down on 30 December at
02:35 and was off until 23:51. No finished work was lost: training carried on from its last save. The queue doesn't start by itself after a
restart.

**Next:** more rounds with the faster recipe, a trial in which the network tries more other moves while it trains, and a network that treats
equal suits the same (branch `equal-views`). Chows (step 4 of the roadmap) wait for a go.

### 2026-12-30: The games themselves take half the processor time (branch `faster-games`)

**Why.** The graphics card answers the network's questions so quickly now that a training round mostly waits for the games: the rules, what a player
sees, and the input grid. All of that is ordinary Python in 14 worker processes. The games must stay exactly the same, so I only looked for work that
is done twice or for nothing.

**What changed**, with the processor time of one hand after each step (measured next to a running training, so everything is slower than on a free PC):

| Step | Milliseconds per hand |
|---|---|
| Before | 7.1 |
| *Win check, one suit after the other.* After every discard three players are checked for a win. No set mixes two suits, so every suit can be judged alone. The same few tiles come up again and again, and Python remembers the answers (`_pairs_left` in `engine/scoring.py`) | 6.4 |
| *Ready-made moves.* The moves "discard 5m", "chow from 3p" and so on are made once, when the program starts, and not again for every question. The same for the list of runs that a tile fits in (`RUNS` in `engine/game.py`) | 5.4 |
| *Ready-made pieces of the input grid.* Between two questions of a player most piles on the table stay the same. So the four lines of a pile are remembered as 17 finished bytes (`copies` in `ml/encode.py`) | 4.4 |
| *No look at the table for nothing.* If a player could only chow, but never chows, its view isn't built any more (`ml/tables.py`) | **4.1** |

Old and new code measured in turns: 5.0 against 2.6 milliseconds (the training was at a quieter moment). In a longer test with 12,000 to 17,000 hands: 6.2 to
6.6 against 3.2 to 3.3. So the processor needs **half the time per hand**.

**Checked**
- 6,000 mixed hands (networks with and without chows, and all rule-based bots): the same 116,625 questions with the same input grids, and the same results,
  with the old and the new code.
- A new test looks for every possible chow one by one, in 3,000 random hands, and compares that with the ready-made list. The older test that compares the
  win check with a full search (5,000 hands) passes too.

**Tried, brought nothing:** switching off Python's own clean-up of memory in the workers. It isn't faster in long runs, and the memory fills up slowly.

**How to check:** `python -m pytest engine bots ml tools -q` (251 passed, 1 skipped)

### 2026-12-30: Learning only where there was something to choose, and other savings (branch `faster-learning`)

**Why.** The bot still gets better with every round. So how good it gets in a night depends on how many hands it can play and learn from. This
time I looked for work that a round does without needing it.

**What changed**
- *Skip the answers where the network was almost sure* (new option `--skip-sure 0.99`). When it gives its favourite more than 99%, there was
  hardly a choice, so a good or bad result teaches almost nothing. In 49,152 stored answers of `claims_s1`, played at temperature 8:

  | How sure was the network? | Share of the answers | Share of what there is to learn |
  |---|---|---|
  | up to 80% | 15% | 67.7% |
  | 80% to 95% | 13% | 25.3% |
  | 95% to 99% | 12% | 5.9% |
  | more than 99% | **59%** | **1.2%** |

  ("What there is to learn" = 1 minus the sum of the squared probabilities, which is 0 for a sure answer.) The direct test: with and without the
  sure answers, a batch pulls the weights in the same direction (alike 0.998, where 1 is exactly the same) and equally hard. Just
  shuffling the rows differently changes more than that (alike 0.967, see the entry about learning from a batch). A learning step still stands for
  8,192 answers, but only works on the useful ones.
- *Note how likely every answer was while playing.* PPO compares the new probability of an answer with the one it had when it was played.
  Until now that was worked out again afterwards, with an extra trip of the whole batch through the network.
- *What would the fixed rule say?* Only the log needs that, to show how the network's pongs differ from the rule's. Working it out took a fifth
  of the workers' time. Now only every ninth hand has it.
- *Play with 32-bit numbers, learn with 16-bit numbers.* While playing, the network only gets a few hundred questions at a time, and for so few
  the 16-bit numbers are slower.
- *Bigger rounds* (`--deals 512` and half as many rounds, no new code). At the end of a round the last few hands are played in tiny
  batches, and with bigger rounds that happens half as often. The number of hands and of learning steps stays the same.

**Measured** on the graphics card, seconds per 2,048 hands:

| | Before | Now |
|---|---|---|
| Playing | 1.97 | **1.55** |
| Learning (one pass, critic included) | 1.74 | **0.80** |
| Together | 3.7 | **2.35** |

- *Playing*, one saving after the other: 1.97 at first, 1.77 with 32-bit numbers, 1.68 with the rule's answer only in every ninth hand, 1.55 with 512
  deals. 1,024 deals bring nothing more (1.59). With 512 deals the two kinds of numbers are equally fast (1.55 and 1.52).
- *Learning*: 1.74 at first, 0.97 without the sure answers, 0.80 with 512 deals as well.
- In real training (`claims2_1`, one pass, 512 deals) a round of 4,096 hands takes 4.0 s. The three long runs `claims_s0` to `_s2` needed 13.5 s for
  2,048 hands, with three passes and the older code. So the same time now gives **almost 7 times as many hands**.

**Checked**
- New tests: the noted probabilities are right and give the same lesson; skipped answers have no influence, however good or bad they look;
  without the rule's answers the hands stay the same, and the log only compares where it knows them.
- The test for carrying on after a power cut found a mistake in my first version: loading the second copy of the network used up some random
  numbers, so a run that was cut off went on with other hands.

**How to check:** `python -m pytest ml -q`

### 2026-12-29: Quick chip values for a hint button, first small trial (branch `hint-network`)

**Goal.** `ml/discard_values.py` plays hundreds of hands to the end for every question. That is too slow for the hint button of the web demo. A
second network (`HintNet`) learns from such hands beforehand and gives the chips of every discard at once, from what the player sees.

**How.** The bot (`bppo_s0`) plays itself. At some moments every possible discard is thrown once and played to the end with the real hidden tiles
(`ml/train_hints.py`). The network only sees what the player saw, so it learns the average over everything that could be hidden.

**How we measure.** Against the exact tool on 2,000 other positions. "Explains" = the share of the gaps between discards that the network knows:
0% = calls all discards equal, 100% = as good as the exact tool with endlessly many worlds. The typical gap is 4.5 chips. Everything here ran on one CPU
core, with one training run per line.

| Network | Positions | Explains | Averaged over 12 versions |
|---|---|---|---|
| The bot's own scores, turned into chips (no training) | - | 17% ± 3% | |
| First try | 2,137 | 23% ± 3% | |
| First try | 4,243 | 29% ± 4% | |
| First try | 10,775 | 40% ± 5% | 41% ± 5% |
| ... ordinary squared error (luck that all discards share counts fully) | 10,775 | 19% ± 4% | |
| ... without swapping the suits | 10,775 | 31% ± 4% | |
| Trained longer (12 passes) | 10,775 | 42% ± 9% | 46% ± 8% |
| + also learns from the player's later turns | 10,775 | 49% ± 9% | 56% ± 8% |
| **+ judges a discard by how the next turns look, lambda 0.7** | 10,775 | **55% ± 7%** | **58% ± 6%** |
| ... lambda 0.4 | 10,775 | 47% ± 6% | 49% ± 5% |

**What helped**
- **More positions**, as expected.
- **Counting the shared luck less.** All discards of a position are tried with the same hidden tiles, so most of the luck is the same for all of them.
  The error is split into a shared part (weight 0.1) and what is left for each discard.
- **12 equal versions of every hand:** the suits change places and the numbers are turned round. Used in training, and also when asking: the average
  of the 12 answers is better than one answer (on the same positions +5 ± 3 points for the network with 12 passes).
- **The player's later turns** in the hands that were played out anyway: about 49 more examples per position, for free.
- **Lambda, like GAE in PPO** (`better_answers()`): most of the luck comes long after the discard. So a discard is also judged by what the network itself
  says about this player's next turns. Together with the later turns: +14 ± 6 points on the same positions. Lambda 0.4 trusts the network too much.

**Can it improve the bot?** No. In a duplicate match (2,048 deals, one player with the hint network against three normal bots, walls from 7,500,000),
always throwing the tile with the highest quick value lost 1.17 ± 0.35 chips per hand. Only following it when it saw more than 1 chip was level
(−0.01 ± 0.29). So `quick_values()` calls the bot's own choice the best one, unless another tile is clearly better. The quick values are for
explaining, not for playing.

### 2026-12-29: The processor and the graphics card work at the same time (branch `faster-learning`)

**Why.** While hands are played side by side (`ml/tables.py`), the work goes back and forth: the worker processes play until every hand has a
question for the network, then the graphics card answers them all. Until now they took turns, so one of them was always waiting.

**What changed.** Every worker now has two groups of hands. While one group waits for its answers, the worker plays on with the other one.
Nothing else is different, neither for the training nor for the matches.

**Measured** on the graphics card with 14 workers and the network `claims_s1`, each way twice:

| | Hands in one go | With two groups |
|---|---|---|
| The 2,048 hands of a training round | 2.1 s | **1.6 s** |
| A match of 3,000 deals | 12.7 s | **8.9 s** |

(Before the change in the next entry, the hands of a round took about 3.5 seconds.) With `--short-numbers` the playing takes 1.8 instead of 2.1
seconds. For small batches the 16-bit numbers don't help, they are for the learning.

**Checked**
- With 14 workers on the graphics card, 11,997 of 12,000 match hands ended exactly as before. The other three are ties: the graphics card rounds a
  little differently if other questions are in the same batch, so when two answers score almost the same, it can pick the other one.
- On the processor every hand is the same as when the hands are played one after another (`ml/test_tables.py`). That test also found a mistake in
  my first version: at a table without any network, half of the hands were not played.

**How to check:** `python -m pytest ml/test_tables.py -q`

### 2026-12-29: Playing a hand takes a third less time (branch `faster-learning`)

**Why.** With the faster learning step (next entry), playing the hands is half of a training round. Most of that time goes into
ordinary Python: which moves are legal, what a player sees, what the fixed rules would do. A profile (a list of where the time goes)
showed that a good part of it was not needed.

**What changed.** The games stay exactly the same, there is only less to calculate:
- *Is this hand a win?* (`engine/scoring.py`) No set mixes two suits. So first count the tiles of every suit: each one must have 0, 3, 6 ...
  tiles, and the one with the pair 2, 5, 8 ... Most hands fail that quick look, and don't have to be split into sets.
- *Is this move legal?* (`engine/game.py`) The list of legal moves was worked out twice for every move: once for the player's view, and
  again when the move was made. Now `apply()` takes the list from the view, if you give it.
- *Is this pong worth it?* (`bots/plan_bot.py`) The balanced bot also worked out which of two equally good tiles it would throw
  after the pong. It only needs to know how good the hand is.
- *The input grid* (`ml/encode.py`): a shorter way to write "I have 1, 2, 3, 4 copies of this tile".

**Measured** with recorded answers, so without the network: 9.7 milliseconds per hand before, 6.5 after (average of three runs each).
Matches get faster too, because they use the same code.

**Checked**
- 6,000 mixed hands (networks with and without chows, and all rule-based bots) with the old and the new code: every question to a
  network and every result is the same.
- New test: the quick look at the suits never misses a win. 5,000 random hands, half of them just miss, against a search that
  tries every split. With a mistake made on purpose the test fails.
- New test: a game goes on exactly the same if the legal moves are handed over, and an illegal move is still refused.

**How to check:** `python -m pytest engine bots ml -q`

### 2026-12-29: Learning from a batch takes a third of the time (branch `faster-learning`)

**Why.** One round of training takes 13.5 seconds: about 3.5 for playing 2,048 hands and 10 for learning from them. Since the
playing got faster, the graphics card is what we wait for. More rounds are what makes the bot better, so faster rounds
mean a better bot after the same night.

**What changed** (`ml/train_ppo.py`, `ml/model.py`)
- *Measure less.* After every pass over the hands, the training asked the network about all 104,000 answers again, only to
  see how far it had moved (for the log and for the `--target-kl` brake). Now it asks about 35,000 of them, spread evenly
  over the hands.
- *Shorter numbers*, with the new option `--short-numbers`. While the network plays and learns, its body calculates with
  16-bit numbers instead of 32-bit ones. A graphics card has special units for those. The weights, the heads, the checks
  and the saved network keep the normal 32-bit numbers, so nothing else has to know about it.

**Measured on the graphics card.** One real batch of 104,179 answers, starting from the end of the run `claims_s1`. "Alike"
compares how the weights moved with how the old code moves them (1 = exactly the same direction):

| Learning step | Seconds | Alike |
|---|---|---|
| Old code | 10.3 | 1 |
| Measure only a sample | 8.4 | 0.9996 |
| ... and 16-bit numbers (`float16`) | 4.8 | 0.996 |
| ... and the numbers of one tile next to each other in memory ("channels last") | **3.5** | 0.996 |
| The same with the other kind of 16-bit numbers (`bfloat16`) | 3.4 | 0.978 |
| Old code, but the rows shuffled differently | 10.0 | 0.967 |
| Old code, but other hands | 10.0 | 0.069 |

- The last two rows show what counts as small. Just shuffling the same rows differently changes the lesson ten times more than the
  short numbers do, and which hands were dealt changes nearly everything.
- `bfloat16` is as fast, but it rounds ten times more coarsely. It would pick another favourite tile in 0.33% of the
  answers, `float16` in 0.035%. So `float16` it is.
- *Tried, no gain:* Adam's own faster version, letting the graphics card search for the fastest way to calculate a
  convolution, and writing the 1x3 filters as one big matrix multiplication (105 instead of 62 milliseconds per step).

With the faster playing (the two entries above) a whole round should take less than half of the 13.5 seconds. The next training
run will show it.

**Checked**
- Measuring a sample gives exactly the same network as measuring everything (test, on the processor).
- One step with short numbers moves every part of the network in the same direction (alike > 0.999, test).
- A stopped run carries on exactly, also with short numbers, and the saved weights are 32-bit (test).
- 16-bit numbers end at 65,504. If a step ever goes beyond that, PyTorch leaves the step out. The log then stays normal and counts
  it (`left_out`), so that the queue doesn't stop a healthy run because of one infinite number (test).

**How to check:** `python -m pytest ml/test_ppo.py -q`. In a training run, look at "all ... s" in the log.

### 2026-12-29: The test of the side-by-side hands now covers kongs (branch `learn-chow`)

`ml/test_tables.py` checks that hands played side by side are exactly the hands played one after another. It uses tiny
untrained networks. The thread that works on the chip estimates found a gap: the network with pong/kong answers never took a kong in
those hands, so a mistake with a thrown fourth tile would have gone unnoticed. Now its random seed is chosen so that it takes
pongs and all three kinds of kong, the network with chows takes pongs and chows, and the test itself asks for that.

**Checked.** With the real code the test passes, so matches and training were right all along. With two mistakes made on purpose
(own kongs forgotten, a kong of a thrown tile turned into a pong) the new test fails. The old one missed the second mistake.

**How to check:** `python -m pytest ml/test_tables.py -q`

### 2026-12-29: Training can keep the fixed chow rule (branch `learn-chow`)

**Why.** The chow plan ends with a control run: the same training without the new thing, to see what the new thing brings.
In the first plan nobody ever chowed in that run. That comparison is too easy, because we know already that chowing by the fixed
rule is worth about 0.3 chips per hand. The real question is whether *learned* chows are better than that rule. And because
the network copies the rule badly, a bot that keeps the fixed rule might even be the stronger one.

**What changed.** `ml/train_ppo.py` can now start from a network that chows by a fixed rule (`chow_rule: balanced` in its
file). The network first says whether it wants a pong or a kong. If not, the rule decides about the chow. Before, training refused
such a network, because nobody would have chowed. The control run now starts from the same bot as the long runs, with the same
settings. The only difference is who decides the chows.

Matches use the same code: a fixed chow rule now works in the processes that play the hands, without asking the network again.

**Checked.** Training games with the fixed chow rule are exactly the games of four such bots at a table, both with the
network's own pongs and with a fixed pong rule. Two matches with a real network (200 hands) gave exactly the same hands as
before the change.

**How to check:** `python -m pytest ml/test_chow.py ml/test_ppo.py ml/test_tables.py -q`

### 2026-12-29: The fixed chow rule is right, but the network copied it badly (branch `learn-chow`)

**Why.** The chow training will start from a copy of a fixed rule: chow only if that brings the hand a full step closer
without losing a tai (`BalancedChowBot`). While the PC tuned PPO, one processor core checked two things: is that rule right,
and does the network copy it well?

**Is the rule right? Yes.** One of the round 3 bots (`r3_s0`, with quick copies of the better pong rule and of this chow rule)
played 25,000 practice hands against itself. Each of its 204,000 chances to chow was played to the end both ways on the same
wall (with the tool of pull request 15). Worth = chips after the chow minus chips after passing.

| The bot could chow, and ... | Per 100 hands | Worth of the chow |
|---|---|---|
| **the rule chows** | 60 | **+2.30 ± 0.45** |
| ... my hand is open already | 49 | +2.49 ± 0.49 |
| ... my hand is still closed | 11 | +1.27 ± 1.14 |
| **the rule passes** | 753 | **−3.20 ± 0.15** |
| ... closed hand, a step closer, but a tai lost (the closest call) | 220 | −0.70 ± 0.24 |
| ... open hand, no step closer | 70 | −1.36 ± 0.40 |

A looser rule that also takes those closest calls would cost 0.38 ± 0.13 chips per hand for each player, and never chowing
0.34 ± 0.07. So the limit of 1.5 in `bots/plan_bot.py` stays.

**Can the network learn better chows from these results? No.** Learning which answer brought more chips (the extra step of
pull request 15) made its chows worse than the rule: −0.09 ± 0.04 chips per question, and still −0.07 ± 0.04 if it could also see
the rule's own estimate of the hand. It is the same as with pongs, so that step stays out of this plan too.

**Does the network copy the rule well? No, and that was easy to miss.** After learning from 177,000 questions the new head gave
the rule's answer 95.7% of the time. That sounds good, but the rule chows at only 7 of 100 chances: a network that never chows
would score 92.6%. Of the rule's chows it found only 57%. (For pongs and kongs the same check is fine: 95% of the rule's
answers, and the few other answers cost nothing.)

| Way of copying | Finds of the rule's chows | Chows where the rule passes |
|---|---|---|
| as planned until now | 57% | 1.2% |
| bigger steps at the start, then smaller and smaller ones | 62% | 1.4% |
| ... with a quarter of the hands | 52% | 1.8% |
| ... and the whole network learns, pulled back to its old discards and pongs | 70% | 1.0% |

A bigger head, or learning the rule's own estimate first, brought almost nothing (57% to 65%).

**Changed in `tools/make_claim_clone.py`**
- The steps (the learning rate) start 3 times bigger and shrink toward 0. This is also for pongs and kongs.
- `--chow` learns from 100 more batches: 287,000 hands instead of 82,000. Only the chow questions of the extra hands are kept, so
  they need little memory. That takes about 10 minutes more, an estimate from the speed of the PPO runs.

Every time the hands doubled, the copy lost about a sixth of its mistakes. If that goes on, it will find about 80% of the
chows. That is a guess: `copy.json` will show the real number ("rule chows"). Letting the whole network learn stays out for now.
It would change 1% of the discards before the training has even started, more hands should bring as much, and PPO trains
the whole network anyway.

**How to check:** `python -m pytest tools/test_claims.py -q`. A new test makes sure that the extra hands bring exactly the same
questions as normal ones.


### 2026-12-29: Chip values for bots that decide pongs and kongs themselves (branch `discard-values-pong-kong`)

**Goal.** The new bots decide their own pongs and kongs (`claims_s0`, the first one, finished training today). The chip values come from
playing hands to the end with the bot, so the playouts must ask it about those too. This branch is `train-pong-kong` plus `discard-values`.

**What changed**
- `ml/playouts.py` now plays with a whole bot (`NetworkBot`) instead of a bare network. The network answers the questions of
  `ml/decisions.py`: "which tile do you throw?", and also "pass, pong or kong?" if the bot decides that itself. If not, the bot's fixed
  rule does (GreedyBot's or BalancedBot's).
- The tools take `--bot` with the same names as `tools/evaluate.py`: `net:FILE` plays the way the file says, `net-balanced:FILE` uses the
  balanced bot's pong/kong rule.

**How we know it works**
- The same 25 deals, once with these playouts and once with 4 `NetworkBot`s at an ordinary table: every event is the same. This is
  tested with a network that takes pongs and kongs, one that says no to every kong, and both fixed rules. (The first version of this
  test used a network that never took anything, so it proved too little. Now the test itself checks that pongs and kongs happened.)
- It runs with the real `claims_s0`: reader training on a tiny scale, and an example hand (below).
- The old bot (`bppo_s0`) gets exactly the same numbers as before (4 positions of the big check calculated again). It is about 8% slower, which is
  the price for using the same code for the input grid as everybody else.

**Can the hand reader read other players too?** `runs/reader.pt` learned from `bppo_s0`. How much better than dealing at random does it
guess the hands of others? ("Gain" = how much lower the surprise is; 800 new hands each. The player sits in all 4 seats.)

| Player | Surprise | Gain over random | of its own bot's gain |
|---|---|---|---|
| `bppo_s0` (the one it learned from) | 2.911 | 0.425 ± 0.010 | 100% |
| `r3_s2` (best discard bot) | 2.961 | 0.365 ± 0.010 | 86% |
| `r3_s2` with the balanced bot's pong/kong rule | 2.989 | 0.347 ± 0.009 | 82% |
| `claims_s0` (`r3_s2` after learning pongs and kongs) | 3.012 | 0.321 ± 0.009 | 76% |
| GreedyBot | 2.994 | 0.361 ± 0.010 | 85% |
| `balanced` | 3.008 | 0.352 ± 0.009 | 83% |
| `hightai` | 2.996 | 0.322 ± 0.009 | 76% |
| `defensive` | 3.022 | 0.318 ± 0.010 | 75% |

So most of what it learned holds for every sensible player, also for styles it has never seen. That matters for the learning platform, where
people play too. But on the new pong/kong bot it gains a quarter less (part of that may be that this bot is harder to read for anyone), so **that bot
gets its own reader**. The last time that took 15 minutes on the GPU, and more hands than 100,000 are not needed (its surprise was nearly the same
on the hands it learned from, 2.908, as on new ones, 2.922).

**The values of the pong/kong bot, for now with the old reader** (`claims_s0`, 400 positions, 32 worlds each, compared with the real hidden
hands): the values are right on average (+0.13 ± 0.67 chips off), and so are the gaps between discards (slope 1.01 ± 0.29; 1 is perfect). It
really wins 22.5% of these hands and throws a winning tile in 16.5%; the estimates say 22.2% and 15.9%. So a reader that has lost a quarter of
its skill still gives honest values. The bot's own reader should follow the real hands more closely; the same check will show it.

**Are the percentages right too?** `tools/explain_discards.py` also shows how often a hand is won or lost. From the 2,000 positions of the
big check (`bppo_s0`), for the bot's own discard:

| What happens | Really | Estimate minus really (percentage points) |
|---|---|---|
| I win | 23.7% | +0.6 ± 0.6 |
| I throw someone's winning tile, now or later | 18.3% | −0.3 ± 0.6 |
| ... with this very discard | 1.7% | −0.2 ± 0.6 |
| Someone else wins by self-draw | 17.7% | −0.5 ± 0.4 |
| Someone else wins from another player | 34.5% | −0.1 ± 0.6 |
| Nobody wins | 5.7% | +0.3 ± 0.3 |

All within about one percentage point.

**Tried and left out: throwing out imagined hands that can't be right.**
- *The last discard.* A real opponent threw a tile, so the bot must want to throw exactly that tile from an imagined hand too. That is true for 72%
  of the imagined hands (and for 100% of the real ones, as it should be). Keeping only those doesn't help: the imagined opponents go
  from a little too weak (+0.05 ± 0.02 steps further from ready than real ones) to a little too strong (−0.04 ± 0.03), and late in a hand
  they are ready too often (+5 ± 3 percentage points). 1,500 positions.
- *Tiles they let go by.* The bot always wins when it can, so nobody can be waiting for a tile that was thrown since their own last discard.
  In the imagined hands that happens in 0.4% of the cases (0.9% late in a hand). Too rare to add code for.

**The new bot found the better discard by itself.** On 2026-12-28 this tool said about an example hand (`--deal 800000017 --seat 1 --turn 3`) that
5s is better than the 4m the bot threw, because the fixed pong rule breaks hands that only need runs (ping hu, 5 tai). `claims_s0`, which
decides its own pongs, throws 5s there.

**When this is joined with the chow branch** (`learn-chow`): a bot there has `may_chow` and `rules` instead of `claim_rule`. `next_question()` and
`play_to_the_end()` in `ml/playouts.py` then need the same few lines about chows as `NetworkBot` has there. The test that compares the two shows
when it is right.

**Next:** when the best pong/kong bot is chosen, train a reader on its hands and repeat the check with 2,000 positions (together about 40 minutes with
14 workers). Then the example hands again.

### 2026-12-29: The bigger hand reader, and a check that can see small errors (branch `discard-values`)

**Goal.** The check of 2026-12-28 had 400 positions, so its own margin was ±0.7 chips: an error smaller than that
could hide in it. This time: a better hand reader, 5 times as many positions and twice as many worlds.

**The bigger reader** (`runs/reader.pt`) learned from 100,000 hands instead of 10,000 and has a bigger network (128
channels × 6 blocks). It took 15 minutes on the GPU. Its "surprise" (lower = better guesses) on new hands is 2.922. The
small reader has 2.987, and dealing at random 3.341.

**The check:** 2,000 random positions from self-play, 64 worlds each, compared with the REAL hidden hands.

| What the bot's own discard brings | Positions | Truth | Estimate | **Estimate minus truth** | Size of the gaps (slope, 1 = right) |
|---|---|---|---|---|---|
| Early in the hand | 771 | +0.04 | +0.51 | **+0.48 ± 0.37** | 0.88 ± 0.17 |
| Middle | 919 | −0.83 | −0.21 | **+0.62 ± 0.43** | 0.91 ± 0.17 |
| Late | 310 | +1.12 | +0.11 | **−1.01 ± 0.85** | 1.08 ± 0.20 |
| **All** | 2,000 | −0.19 | +0.12 | **+0.31 ± 0.28** | 0.99 ± 0.12 |

Two separate estimates agree within their margin 95% of the time, exactly as they should.

**What this means**
- (**Not true, see 2026-12-31:** the check picked its positions unfairly. The values are right on average.)
  **Correction:** on 2026-12-28 we wrote "right on average". That was too kind. The values are about 0.3 chips too high
  on average: about half a chip too high early and in the middle, and probably about 1 chip too low late in a hand (there the
  tool expects bigger losses than really happen). The first check was too small to see this.
- **The comparison between discards is fine.** An error like this moves all discards of a hand up or down together. The gaps
  between them have the right size (0.99 ± 0.12, and 1 is perfect). So trust the gaps, and read a value
  like "+2.6 chips" as "about 2 to 3", even when the margin of error is smaller.
- The bigger reader helps: on the same 400 positions the small one is off by +0.47 ± 0.64 and the bigger one by −0.11 ± 0.59.
  The bigger one gives values that are 0.58 ± 0.41 lower, so less rosy.

**Do the verdicts hold?** The discard with the best average is partly the best and partly lucky, and a gap that looks big is
partly luck as well. This is called the "winner's curse". To measure it, the verdict came from 32 worlds, and then the same
gap was measured again in 32 new worlds and with the real hidden hands:

| Verdict from the first 32 worlds | It said (chips worse) | In new worlds | In reality |
|---|---|---|---|
| Clearly worse | 14.5 ± 1.5 | 10.5 ± 1.7 | 10.3 ± 2.0 |
| Too close to call | 3.7 | 1.1 ± 0.2 | 1.1 ± 0.2 |

- "Clearly worse" is right about the direction, but with so few worlds the gap looks about 40% too big. New worlds and
  reality agree, so it is only the luck of the draw and not a mistake in the imagined hands. More worlds shrink it.
- A second check with 200 worlds (228 positions, small reader): of 443 discards called "clearly worse", 90% were
  really worse, by 6.4 chips on average (the tool said 8.2). Those that were "too close to call" were 1.1 chips worse.
- Always throwing the best-looking discard instead of the bot's own brought +0.25 ± 0.36 chips per decision there: no
  clear gain. So 200 worlds are not enough for advice.
- **Decision:** no correction formula. **Use at least 1,000 worlds for advice**, and keep saying "too close to call".

**The example hands again** (4,000 worlds each). The advice stays the same: the best discard is the same in all four hands, and of the
other 37 discards only one verdict changed.

| Position | Discard | Small reader | **Bigger reader** | Wins | Winning tiles thrown |
|---|---|---|---|---|---|
| Which wait? `--deal 800000015 --seat 3 --turn 12` | 3m: ready, 8 tiles finish the hand | +5.8 | **+6.1** | 70% | 6% |
| | 6m: ready, 4 tiles finish the hand | +3.6 | +4.1 | 56% | 10% |
| Quick or big? `--deal 800000024 --seat 0 --turn 9` | 9m: stay ready for a small hand (1.4 tai) | +2.6 | +2.3 | 44% | 16% |
| | 1p: give that up for a big hand (3.1 tai) | +3.1 | +2.8 (too close to call) | 15% | 18% |
| Push or give up? `--deal 800000029 --seat 1 --turn 12` | 6s: stay close to ready | −4.0 | −5.5 | 12% | 40% |
| | 3m: break the hand with a safe tile | −2.7 | **−3.0** | 2% | 6% |
| Keep the pairs? `--deal 800000017 --seat 1 --turn 3` | 4m: what the bot throws | +10.8 | +11.9 | 46% | 13% |
| | 5s: go for runs only (ping hu) | +16.3 | **+16.0** | 51% | 11% |

In "Push or give up?" the bigger reader sees the danger more clearly: 6s is somebody's winning tile in 33% of the worlds (small
reader: 24%).

**One file for "how the bot plays".** `ml/playouts.py` now holds everything that depends on that: play a hand to the end with
the network's favourite tiles and the fixed rules for wins, kongs and pongs. All the other files only call `play_to_the_end()`, so
if the bot learns something new there is one place to change. The reason: this code used parts of `ml/train_reinforce.py` and
`ml/encode.py` that have changed a lot on the branches for pong/kong, faster matches and PPO tuning, so it would have stopped
working after merging. It uses neither of those parts any more, and `ml/encode.py` is back to the shared version.
- New test: the same deals played this way and by 4 `NetworkBot`s at an ordinary table. Every event is the same.
- The new code gives exactly the old numbers: 8 positions of the big check calculated again (4,096 hands), all the same.

**Tried together with the newer branches** (in a throwaway copy, nothing pushed): this branch plus `ppo-tuning`, which contains the
pong/kong and the faster-matches branches. Only CLAUDE.md, PROGRESS.md and README.md clash, no code, and the tests of this part
pass there too. One thing has to be added when a bot decides pongs and kongs itself: the playouts must ask it. Until then
`fixed_rules()` in `ml/playouts.py` stops with a clear message, because playing such a bot by GreedyBot's rules would give wrong
numbers without anybody noticing.

**Next:** when the pong/kong bot is settled, train a new reader on its hands (more of them, as the small error may come from the
reader) and repeat the check. After that live hints: one fast network that learned from these playouts.

### 2026-12-29: Can the training learn more from the same hands? Measured: no (branch `train-pong-kong`)

**Why.** Every 300 rounds of PPO bring less than the 300 before. PPO learns from one question: did the hand go better than the
critic (the part that guesses the result) expected? Most of the answer is luck. So two ideas to make these lessons clearer were
measured on one processor core while the long runs went on. Nothing was built into the training.

**Idea 1: a better critic.** How much of the results does it explain, on hands it hasn't seen?

| What the critic sees | Explains |
|---|---|
| What it sees now | 7% |
| ... plus simple facts about its own hand: steps to go, tai, useful tiles left | 8% |
| ... plus the same facts about all 4 hands (hidden information, so only possible during training) | 10% |

Even a critic that sees all four hands can't explain more than a tenth. The rest is which tiles come next.

**Idea 2: take out the luck we can calculate.** During training we own the game. So for every draw, and every tile another
player throws, we know exactly how likely it was that the hand would end right there. Subtract "what happened minus what happens
on average", and the scores stay right on average but get calmer (poker programs do this; it is called AIVAT). It works, but
not by much: the variance (how much the scores jump around) falls by about 20%, which is worth 1.25 times as many hands.

**Do the lessons get better?** 42,000 hands of the starting network, in groups of 1,000. Every group gives a direction to
change the network in, and that is compared with a fair direction from the other groups (1 = the same, 0 = nothing in common):

| Scores | Discards | Pongs and kongs |
|---|---|---|
| As in training now | −0.002 ± 0.005 | 0.314 ± 0.067 |
| ... without the luck | the same (−0.000 ± 0.002) | +0.003 ± 0.002 more |
| A critic that sees all 4 hands | +0.005 ± 0.007 more | −0.003 ± 0.020 less |
| Both | +0.005 ± 0.008 more | +0.001 ± 0.019 more |

- For pongs and kongs the direction is clear already, and nothing makes it clearer.
- For discards, 1,000 hands say almost nothing about the direction, however they are scored. The discards have had 900
  rounds of PPO, so what is left to learn is small compared with the luck in 1,000 hands. The training gets there because it adds up
  600,000 hands per run.
- After the first 20 groups the critic that sees all hands looked better for discards (+0.014 ± 0.013). In the next 22 groups the
  difference was gone. A good example of why one hopeful number needs a second look.

**So the training stays as it is.** What still helps is more rounds, and more decisions to learn: chows are next.

### 2026-12-29: The pong/kong training starts: a better rule, a good copy, a healthy check run (branch `train-pong-kong`)

**The start.** The tuning of PPO is done, so pongs and kongs are next. All 26 jobs (the copy, a short check run, three long
runs, a control run and the matches) run one after another through `tools/run_queue.py`. They start from the best discard bot
`r3_s2.pt` and use the tuned settings: KL weight 0, temperature 8. Every match between networks now has 100,000 deals (margin
about ±0.05 chips per hand).

**1. The better fixed rule helps the new best bot too.** With the balanced bot's pong/kong rule, `r3_s2` beats itself with
GreedyBot's rule by **+0.343** chips per hand (95% CI +0.312 to +0.374). That is twice as much as the last 300 rounds of PPO
brought, and it needs no training. So there are two bots to compare with from now on:
- *parent* = `r3_s2` as it was, with GreedyBot's rule. Beating it is easy now: the new rule alone does it.
- *start* = `r3_s2` with the balanced rule. **Only beating this one shows that the training itself helps.**

**2. The copy of that rule** (the new head learns it from 81,920 hands, the discards stay exactly the same)

| Check | Result |
|---|---|
| Same answer as the rule on about 39,000 questions from other hands | 94.6% |
| ... where the rule passes / where it pongs / my own kongs | 92.6% / 96.2% / 93.3% |
| Tries another answer while training (needed to learn anything) | 17% of the questions |
| Lambda for pongs, measured again: how much of what happens later counts | 0.5, the same as for discards |
| The copy against the rule itself, 100,000 deals | −0.020 (95% CI −0.039 to +0.000): almost as strong |

**3. The check run: 60 rounds of PPO on discards, pongs and kongs.** With KL weight 0 nothing holds the answers near the copied
rule any more. So this run had to show whether they run away.

| Rounds | 1 | 2 to 6 | 7 to 15 | 16 to 30 | 31 to 45 | 46 to 60 |
|---|---|---|---|---|---|---|
| Answers that differ from the rule | 5.7% | 8.1% | 11.2% | 13.2% | 14.1% | 13.6% |
| Takes the tile (the rule on the same questions) | 60% (60%) | 57% (57%) | 54% (57%) | 52% (57%) | 52% (56%) | 54% (57%) |
| Distance from the copy (KL) | 0.01 | 0.06 | 0.14 | 0.20 | 0.22 | 0.22 |
| How unsure it is (entropy) | 0.34 | 0.26 | 0.19 | 0.15 | 0.14 | 0.13 |

They don't run away: the answers change quickly for about 30 rounds and then settle. And are they better or worse than the rule's?
The network plays against the same network with the fixed rule deciding its pongs again, so only the pongs and kongs differ:
**+0.029 chips per hand for its own answers (95% CI −0.001 to +0.058, 100,000 deals)**. So they are at least as good after only
60 rounds. The long runs keep KL weight 0.


### 2026-12-29: PPO round 3: the tuned settings confirmed, a new best bot (branch `ppo-tuning`)

**Runs.** 300 more rounds from the best bot (`r2_selfplay_s0.pt`), self-play only. Three seeds with the best pair of the
tuning (KL weight 0, temperature 8) and one control run with the old settings (KL weight 0.005, temperature 5). All runs
were healthy, about 55 minutes each.

**Final scores** (chips per hand; the first two columns are 100,000 deals with a margin of ±0.05, on deals never used before;
the others 10,000 deals with a margin of ±0.16 to ±0.24):

| Network | 3 of the bot it started from | 3 of the control run | 3 balanced | mixed table | 3 defensive | 3 GreedyBots | 3 hightai |
|---|---|---|---|---|---|---|---|
| New settings, `r3_s0` | +0.126 | +0.043 | +0.714 | +1.668 | +1.611 | +1.610 | +2.925 |
| New settings, `r3_s1` | +0.118 | +0.057 | +0.701 | +1.741 | +1.680 | +1.640 | +3.072 |
| **New settings, `r3_s2`** | **+0.163** | −0.002 | +0.652 | +1.725 | +1.594 | +1.575 | +3.056 |
| Old settings, `r3_old` | +0.086 | | +0.747 | +1.692 | +1.674 | +1.613 | +2.991 |

**What this shows**
- **All four bots beat the bot they started from**, by about 0.09 to 0.16 chips per hand. PPO still improves on discards.
- **Most of that comes from training longer, not from the new settings.** The new settings lead the old ones by 0.03 to 0.05
  on average, one of the three direct matches is level, and there is only one control run. So: not worse, perhaps
  slightly better. The +0.078 of the tuning was partly luck.
- **Against the balanced bot nothing changed that these tests can see** (+0.65 to +0.75, was +0.69).
- Best bot now: `runs/r3_s2.pt`, picked by the match against the starting bot. The three seeds are nearly equal.

**Decision:** use KL weight 0 and temperature 8 from now on. The gains per round are getting small, so the next step is letting
the network decide pongs and kongs.

### 2026-12-29: Tuning PPO on discards: KL penalty, exploration, reward scaling (branch `ppo-tuning`)

**Question:** round 2 gained little (+0.09 to +0.22). Are the settings holding PPO back?

**New options in `ml/train_ppo.py`:** `--normalize-advantage` (divide each batch's advantages by their spread) and
`--advantage-cap 3` (one freak hand cannot count for more than 3 spreads). The history file now also has the size of the
gradient and the spread of the advantages. The critic learns from ready-made summaries, because its body never changes:
the same lesson (tested), but 0.1 s a round instead of 4 s.

**How it was compared:** every run starts from `bppo_s0.pt` with seed 13, plays 200 rounds, and changes one thing. Then
it plays 100,000 deals (from deal 7,000,000, kept for choosing settings) against `r2_selfplay_s0_200.pt`, which is
today's settings at the same point: KL weight 0.005, temperature 5, no entropy bonus.

| Change | Chips per hand vs today's settings | 95% CI |
|---|---|---|
| KL weight 0 and temperature 8 | **+0.078** | +0.026 to +0.129 |
| normalized advantages, cap 3 | +0.047 | +0.002 to +0.093 |
| KL weight 0 | +0.044 | −0.005 to +0.094 |
| temperature 8 | +0.043 | +0.001 to +0.085 |
| entropy bonus 0.01 | +0.030 | −0.013 to +0.072 |
| KL weight 0, temperature 8, normalized, cap 3 | +0.014 | −0.037 to +0.065 |
| learning rate 1.5e-4 (3 times higher) | +0.009 | −0.035 to +0.053 |
| 2,048 different deals a round (was 256, each played 8 times) | +0.006 | −0.035 to +0.046 |
| nothing (seed 14 instead of 13) | −0.011 | −0.051 to +0.029 |

**What it says:** no setting makes a big difference, so the settings were not what held PPO back.

**How far to trust it:** the CI covers the luck of the deals, not the luck of the training run, and each row is a single
run. The best of nine is also partly the luckiest of nine, and adding a change that helped alone made the best pair look
worse. So the best pair had to prove itself again from another start, with other seeds and on other deals.

Not run: temperature 3 (more exploration was the better direction) and KL weight 0.02 (lost to 0.005 on 2026-12-23).

### 2026-12-29: The faster matches work with chows too (branch `learn-chow`)

The chow code now has `faster-matches` in it (the two entries below). New: a network player at the tables also says whether
it may chow, and which fixed rule could decide that (`NetSeat` in `ml/tables.py`).

**Checked, with small tests on the processor.** The old and the new chow code give exactly the same
- training games: 40,303 rows, for every way to decide about chows, with and without worker processes;
- matches, for all the names of `tools/evaluate.py` (`net-nochow`, `net-balancedchow`, ...);
- moves of the chow bot in 4,678 positions, and the same value for every possible chow.

All tests pass, except one that needs the graphics card and was skipped.

### 2026-12-29: The rule-based bots think faster, with the same choices (branch `faster-matches`)

**Why.** In a match against the balanced bot, that bot's own thinking took three quarters of the time, and the graphics
card can't help with it. GreedyBot uses the same calculations, and so does the "balanced" rule for pongs and kongs, which
is worked out for every pong/kong question during training.

**What changed**
- *A drawn tile only changes its own suit* (`engine/shanten.py`). To find the tiles that would help a hand, the old code
  worked out the whole hand again for every tile. Now the rest of the hand is worked out once, and only the suit of the
  drawn tile is tried again. Small patterns are remembered, because the same ones come up all the time.
- *The balanced and high-tai bots skip what can't matter* (`_better_draws` in `bots/plan_bot.py`). One tile brings a plan
  at most one step closer. So they only look at plans that would beat the hand's value now with one step less, and only at
  the tiles that help one of those plans.
- *Ping hu* (runs only) had its own copy of the shanten calculation. It now uses the normal one with pongs switched off.

**Checked, on one processor core**
- Old and new code side by side in 5,490 positions, with random players at some tables for strange hands: the same move
  every time for all five rule-based bots, and the same value for every plan.
- 240 whole hands between balanced, high-tai, GreedyBot and defensive: the same chips in every hand.
- New tests compare both short cuts with the slow way, which tries every tile.
- Time per decision: balanced from 2.9 to 0.4 milliseconds, GreedyBot from 1.4 to 0.1. A whole hand of rule-based bots:
  from 126 to 20 milliseconds, with half the memory.

**Checked on the graphics card** too: an old match against the balanced bot gives the same score again, in 95 instead of
634 seconds (table in the next entry).

### 2026-12-29: Faster test matches and lighter training games (branch `faster-matches`)

**Why.** A match of 10,000 deals takes 10 to 11 minutes, and the tuning of PPO needs many of them. About two thirds
of that time went into asking the network about one position at a time. But a network needs about as long for one
position as for hundreds of positions at once.

**What changed**
- *Hands are played side by side* (`ml/tables.py`). Every worker (one CPU core) plays up to 500 hands at the same time.
  When a network has to decide something, that hand waits and the worker goes on with the next one. When all its hands
  are waiting, the worker sends the questions to the main process. That one has the networks and answers the questions
  of all workers in one go, on the graphics card if there is one.
- *The workers no longer load PyTorch*. With it, a worker took 0.55 GB of memory (and reserved 1.45 GB) before it had
  played anything; now that is 0.02 GB. So 14 workers should save about 7 of the 12 GB that a training run took. For
  that, the input grid can now also be made without PyTorch, straight in its packed form (`encode_bytes` in
  `ml/encode.py`).
- *Self-play during training* already asked its questions in batches. It now uses the same tables, so there is only one
  copy of this code, and training needs less memory too.
- *"Same tile as GreedyBot"* is now only counted where the tested bot sits in seat 0. Working out GreedyBot's tile took
  a fifth of the time, and a quarter of the hands is still more than 100,000 discards in a big match.

The commands stay the same. New: `--device cpu` if the graphics card is busy.

**Checked, with small tests on the processor**
- Matches: hand for hand the same results as the old way, with one or two networks, with learned and fixed pongs and
  kongs, at a mixed table, and with random bots (`ml/test_tables.py`).
- Training games: with the same seed, every row (what the network saw, what it answered) is exactly the same as with the
  old code, for every way of deciding pongs and kongs, and with other bots at the table.
- The two ways to make the input grid give the same bytes in every position of 16 hands.
- A worker that makes a mistake or dies is reported. Before, the main process could wait forever.

**Checked on the graphics card.** Two old matches of the best bot (`r2_selfplay_s0`) again, 10,000 deals each, 14 workers:

| Match | Old way | New way |
|---|---|---|
| Against its parent `bppo_s0` | +0.222 ± 0.147 in 618 seconds | +0.219 ± 0.148 in 43 seconds |
| Against the balanced bot | +0.691 ± 0.179 in 634 seconds | +0.692 ± 0.179 in 95 seconds |

- The scores differ a tiny bit, as expected. The graphics card rounds a little differently, so when two answers score
  almost exactly the same, it can pick the other one. The shares of hands won and dealt in are the same.
- A training round takes 11.4 instead of 13.5 seconds, because playing takes 2.0 instead of 4.1. The rest is learning.
- A training run uses 4 GB of memory instead of 12.

**What this allows.** Matches that decide something can use 100,000 deals from now on (7 minutes against another network).
Ten times as many deals make the margin about three times smaller: ±0.05 instead of ±0.15 chips per hand.

### 2026-12-29: Pongs and kongs wait for the tuning of PPO (branch `learn-pong-kong`)

**On hold.** xiaopang decided that PPO is tuned on discards first (KL penalty, exploration, reward scaling; branch
`ppo-tuning`). Pongs, kongs and later chows are trained after that. This order makes sense: the pong/kong training
starts from the best discard bot and uses the same PPO settings, and the tuning may change both. The copy step had
only just started and was stopped, so nothing is lost. It has to run again from the new best bot, with a new `--out`
folder (the tool skips steps whose result is already in the folder).

**Two small changes while waiting**
- *The copy tool knows the temperature* (`tools/make_claim_clone.py --temperature`, default 5). The copy is meant to try
  another answer 10% of the time during PPO, but that only works out for the temperature it was made for: used at
  temperature 3, the same copy would try another answer only 2.5% of the time, and at temperature 8 it would be 20%.
  So if the tuning picks another temperature, the copy step gets the same one.
- *A calmer test for "training carries on exactly after a power cut"* (`ml/test_ppo.py`). It failed once by chance during
  the tuning. Carrying on works exactly right: on the processor, a run that is cut and resumed ends up equal to
  one in one go, down to the last digit. The graphics card adds numbers up in a slightly different order every time, and
  the old limit (0.00001 per weight) was too close to that rounding. The test now compares the gap between the two
  networks with the way they moved during the training, and allows 1%. Checked with mistakes made on purpose:

  | What goes wrong | Gap, as a share of the way moved |
  |---|---|
  | Nothing (processor) | 0 |
  | Only rounding-sized noise, as on the graphics card | at most 0.6% |
  | The critic's progress is forgotten | 4% to 7% |
  | Adam's memory is forgotten (the optimizer keeps running averages of the past steps) | 27% to 78% |
  | The random numbers start again | 49% to 70% |
  | The same deals are played again | 50% to 59% |
### 2026-12-28: Does it ever pay to pass on a win? Almost never (branch `learn-chow`)

**Why.** Winning is the last claim that still follows a fixed rule (always win). Before building anything for it, I measured
how much there is to gain. Four copies of the best round 2 bot (`r2_selfplay_s0`, with the better pong/kong and chow rules)
played 6,000 practice hands. At each of the 5,867 wins on offer, the hand was finished both ways on the same wall: winning
now, and passing, then winning at the next chance.

| Win on offer | Times | Win now | Passing brings |
|---|---|---|---|
| 1 tai | 1,356 | +4.4 | **−4.3 ± 1.0** |
| 2 tai | 1,857 | +8.8 | **−7.4 ± 0.7** |
| 3 tai | 1,138 | +17.9 | **−11.4 ± 1.2** |
| 4 tai | 585 | +35.6 | **−24.2 ± 2.4** |
| 5 tai | 931 | +71.3 | **−43.1 ± 2.8** |

After passing, the bot still wins the hand only 45% of the time, and mostly with the same tai. Even with more than 60 tiles
left, passing on 1 tai costs 2.0 ± 1.8 chips.

**One exception:** a closed hand that draws its own 1-tai win (95 times). Passing brought **+10.6 ± 7.0** there. Those hands are
nearly a ping hu: four runs and a plain pair, but the last tile filled a gap, so only 1 tai counts. If the hand is played on, it
can still win with 5 tai. I found this group by looking at many small groups, so the true gain may well be smaller.

**What it means:** training the network on wins isn't worth it for now. The exception comes up in 1 or 2 of 100 hands, which makes
about +0.04 chips per hand. The better pong/kong and chow rules brought +0.57 together. If we ever want it, one small fixed
rule for that kind of hand is enough. (Measured with a one-off script that isn't in the repo. A bot that builds bigger hands on
purpose after passing could gain a bit more than this test shows.)

### 2026-12-28: The network can decide chows too (branch `learn-chow`)

**Why.** Step 4 of the roadmap. Until now none of our bots ever chowed. This is the code, its tests and some small
measurements. **Nothing is trained yet:** the training starts from the best pong/kong bot, and that one has to be
trained and checked first.

**How the decision works.** It is still one question about one tile, now with up to three more answers: pass, pong, kong,
or chow with that tile as the lowest, the middle or the highest of the run. So when a tile could be a pong as well as
a chow, the network weighs them against each other. The new *chow head* is a fourth small part next to the claim head
(39,000 weights; the network is now 1.96M, or 1.99M with the critic; limit 2M). It judges the possible runs one by one,
from what the network knows about the run's three tiles, the table and my hand, and says how much better than passing
that chow is. That way, adding it changes nothing the network has learned about discards, pongs and kongs. Networks
without a chow head play exactly as before and never chow.

**When does a chow pay?** I asked that for two kinds of players: four balanced bots, which here chowed whenever their hand
looked better for it (1,000 practice hands), and four copies of the round 2 bot `r2_s0`, a network that never chows (2,000
hands). At every chance to chow, the hand was played to the end both ways on the same wall. "Worth" = my chips after the
chow minus my chips after passing.

| My hand | The chow brings it a step closer? | Worth for the balanced bots | Worth for the network |
|---|---|---|---|
| already open | yes | **+1.75 ± 1.30** | **+1.56 ± 1.18** |
| already open | no | −0.19 ± 0.94 | **−0.90 ± 0.87** |
| still closed | yes | −0.75 ± 0.99 | **−1.36 ± 0.58** |
| still closed | no | **−3.90 ± 1.05** | **−4.82 ± 0.56** |

A chow is worth less than a pong, for two reasons. Passing isn't giving up: I'm next, so instead of the chow I draw a
tile, and that may help just as much. And the first chow opens the hand, which costs the tai for a closed hand.

**The rule to start from** is a new bot, `BalancedChowBot`: chow only if the hand is worth at least 1.5 more afterwards,
so a full step closer (worth 2) without losing a tai. In the balanced bots' practice hands that was about one chow per hand,
and it brought +1.65 chips per hand (both added up over the 4 players). Without the limit it was 2.5 chows for only +0.81.

The rule fits the network too. The chows it picks would bring the network +2.39 ± 1.25 chips each, which makes +0.47 ± 0.28
chips per hand for one player, if every chow is counted on its own. In a real match over 4,000 practice deals, the network
with this rule beat itself without chows by **+0.23 ± 0.14 chips per hand**. So chowing helps even before any training, and
the training starts from there. For the balanced bot the rule brings even more, **+0.33 ± 0.12** over 4,000 practice deals:
`balanced_chow` is now our strongest rule-based bot.

**Both better rules together** (the balanced bot's rule for pongs and kongs instead of GreedyBot's, and this rule for chows)
make the round 2 bot **+0.57 ± 0.20 chips per hand** stronger than it is now, over 4,000 practice deals and without any
training. For comparison: the whole second round of PPO brought +0.09 to +0.22. So until the training is done, the best round 2
bot (`r2_selfplay_s0`) with these two rules is probably the best bot we have. To make one, save a copy of its file with two
entries changed: `torch.save(dict(torch.load("runs/r2_selfplay_s0.pt"), claim_rule="balanced", chow_rule="balanced"), "NEW.pt")`.

**Does the network know what to throw after a chow?** It has never seen one. In 250 practice hands with chows, the
round 2 bot chose the balanced bot's tile just as often as without a chow (71% to 75%), and it rarely threw a really bad
tile (3% with one chow, 5% with more, against 1%). So it needs no extra lessons first. PPO can repair the rest.

**Choices made** (all easy to change later)
- *First copy a rule, then PPO on everything*, exactly like pongs and kongs. `tools/make_claim_clone.py --chow` takes the
  best of the three pong/kong bots, and lets it play 10,000 deals with the chow rule against itself without chows. If the
  rule loses, the new head starts from "never chow".
- *The copy tries another answer about 10% of the time* in training, so PPO sees what both answers lead to.
- *One question with all answers*, instead of asking "pong?" first and "chow?" afterwards. Asked one by one, the network
  would have to say no to the pong without knowing whether the chow is any good.
- *The lambda for chows is measured on its own*, because the effect of a chow may show later than that of a discard.
- *What the new head looks at* was chosen by letting 18 designs copy the chow rule on the same 138,000 questions (a
  one-off script, not in the repo). The first design had one layer and only saw the tile on offer: it found 52% of the
  rule's chows. Seeing all three tiles of the run helped a bit (55%), a second layer helped more (65%). A third layer, more
  weights or other extra inputs brought nothing on top. The same test on the pong/kong head showed no gain from a second
  layer, so that one stays as it was.
- *The network only plays against copies of itself*, as in the pong/kong plan, because other bots at the training table
  didn't help in round 2. In self-play all four players chow, so the network also learns to play against people who chow.
- *Finished when* (the same rule as for pongs and kongs): the new bot beats its parent over 10,000 deals on 3 seeds. A
  control run gets the same extra training without chows, so we can tell "chows help" from "just more training".

**Checks**
- Old networks are untouched: with the old and the new code, one round of self-play and PPO gave exactly the same
  hands, chips and weights, for a discard network and for a pong/kong network.
- Asking the questions one by one and letting `BalancedChowBot` answer gives exactly the moves it makes by itself.
- Self-play with almost no randomness plays the same hands as 4 bots at a table, with its own chows and with the fixed rule.
- When a test pays the network to chow, PPO learns to chow; when it is paid to pass, it passes.
- Hidden tiles of the other players never change a question. All parts together stay under 2M weights.
- **A mistake found by a test:** the copy tool kept the epoch with the most equal answers. A rule that nearly always
  passes is matched at once, so it kept epoch 1, long before the head was sure of anything. It now keeps the epoch that
  fits the rule's answers *and* the wanted 10% of doubt best. (The pong/kong copy isn't affected: in a small run both ways
  of choosing picked the last epochs.)
- Rehearsal: all 24 commands of the training plan ran once in a tiny version on the processor, through
  `tools/run_queue.py`. The first try stopped at the control run, because a parent that wasn't made by PPO has no critic of
  its own. The copy tool now saves the starting critic in that case.

**To start the training later:** the 24 lines of `runs/chow_queue.jsonl` (in the folder `da-san-yuan-chow`) go into the
queue file: the copy, a check run of 60 rounds, 3 long runs, the tests and the control run. About 11 hours in all; that
is an estimate from the round 2 runs, nothing was timed on the graphics card.

### 2026-12-28: The network can decide pongs and kongs (branch `learn-pong-kong`)

**Why.** Until now the network only chose which tile to throw. Pongs and kongs followed GreedyBot's fixed rule:
take the tile if it scores tai or brings the hand closer to winning. Step 3 of the roadmap (22 Dec) hands those
decisions to the network. Winning (always) and chow (never) stay fixed, so one thing changes at a time.

**How the decision works.** Nothing changes in what the network sees. It gets a third small part (a *head*), next
to the ones for discards and for the critic. Whenever a pong or kong is possible, it is asked one question about one
tile: "pass, pong or kong?". The head looks at four things: what the network knows about that tile, a summary of the
whole table, the summary the discard part uses, and who the tile comes from. It gives 3 scores, answers that aren't
allowed are masked, and the highest score wins. Kongs on my own turn are asked first, one tile at a time, then the
discard follows. The head has 67,000 weights; the network is now 1.92M (limit: 2M). The code is in `ml/decisions.py`,
and self-play and the bot at the table both use it, so training and real games ask exactly the same questions.

**Training in two steps**, the same idea as for the discards:
1. *Copy a fixed rule* (`tools/make_claim_clone.py`). Only the new head is trained, the rest is frozen, so the
   discards stay exactly those of the parent (the best discard bot). An untrained head would pong at random,
   and PPO would first have to climb back to where we already are.
2. *PPO* (`ml/train_ppo.py`) then improves discards and claims together. An answer to a pong question is one more
   row in the batch, learned from in the same way: same clip, same pull to the starting network, same critic.

**Choices made** (all easy to change later):
- *Which rule to copy, GreedyBot's or the balanced bot's?* The tool lets the parent play 10,000 deals with
  each and copies the better one. The balanced bot's own rule may well be better: the full balanced bot beats
  GreedyBot by about 1.0, but with GreedyBot's claims only by about 0.7. The table below points the same way.
- *The copy tries another answer about 10% of the time* during training. A copy that is always sure would never
  see what happens after the other answer, so PPO couldn't learn anything.
- *GAE lambda for claims* (how much of what happens later counts when a pong is judged) is measured with the
  method used for the discards on 22 Dec, now `tools/compare_baselines.py --claims`.
- *The new head learns 4 times faster than the rest* (`--claim-lr 2e-4`, the rest stays at 5e-5). Only about 1 row in 10
  is a pong/kong question, so at the same rate the head would learn more slowly than the discards do.
- *The network only plays against copies of itself.* First the plan had the balanced, high-tai and defensive bots at the
  training table in half the games, as in round 2. The round 2 tests (next entry) then showed that they don't help: plain
  self-play did at least as well and needs a bit over half the time. So they were left out before the first run started.
- *The parent* is the round 2 bot with the best test scores. That will be `r2_selfplay_s0`.
- *Fair comparison:* a trained network also plays against itself with the fixed rule (`net-rule:FILE`), which shows
  what its own pongs and kongs bring. A control run trains the discards alone for the same number of rounds, so we
  can tell "better pongs" from "just more training".
- *Finished when* (rule from the roadmap): the new bot beats its parent over 10,000 deals on 3 seeds.

**Checks so far** (all small, because the PC was busy with the round 2 training)
- Without a claim head nothing changed: old and new code gave exactly the same hands, chips, critic and network
  weights after one PPO round.
- Self-play with almost no randomness plays exactly the same hands as 4 bots at a table.
- When a test pays the network to pong, PPO learns to pong; when it is paid to pass, it passes, and its discards
  hardly move.
- A pong/kong question comes up about 5 times per hand (all 4 players together), next to about 46 discards.
- Trained on only 6,000 hands of the round 2 bot, the new head gives the same answer as GreedyBot's rule in 96.5% of new
  questions, and as the balanced bot's rule in 93.2%. The real run uses 80,000 hands.
- GreedyBot's rule takes 69% of the tiles on offer, the balanced bot's rule 57%. They agree on 84% of the questions.
- Rehearsal: every command of the training plan ran once in a tiny version on the graphics card, through
  `tools/run_queue.py`, without errors.

**Which pongs pay?** (`tools/analyze_claims.py`, the round 2 bot `r2_s0` with GreedyBot's rule, 2,500 hands, 11,817
questions). Every question was played to the end both ways on the same wall, taking the tile and passing.
"Worth" = my chips after taking minus my chips after passing.

| Situation | Per 100 hands | GreedyBot's rule takes it | Balanced bot's rule | Worth (chips) |
|---|---|---|---|---|
| Pong of a dragon, my wind or the round wind | 72 | 100% | 88% | **+3.35 ± 1.32** |
| Pong of another wind | 35 | 76% | 61% | −0.62 ± 1.80 |
| Pong of a 1 or 9 | 84 | 71% | 60% | +0.31 ± 1.14 |
| Pong of a 2 to 8 | 224 | 61% | 53% | −0.51 ± 0.70 |
| Pong that brings the hand closer | 286 | 100% | 85% | **+1.77 ± 0.63** |
| Pong that doesn't | 130 | 8% | 9% | **−2.88 ± 0.93** |
| Pong with a hand that is still closed | 294 | 69% | 55% | **−0.91 ± 0.61** |
| Pong with a hand that is already open | 122 | 76% | 78% | **+3.27 ± 0.99** |
| Pong of a tile I already hold three of | 29 | 31% (pong or kong) | 11% (pong or kong) | **−2.35 ± 2.05** |
| Kong of a tile I already hold three of | 29 | 31% (pong or kong) | 11% (pong or kong) | **−2.75 ± 2.05** |
| My own kong, four in hand | 9 | 100% | 71% | +1.80 ± 3.06 |
| My own kong, fourth tile of my pong | 19 | 100% | 81% | +0.39 ± 1.88 |

- Compared with never taking anything, GreedyBot's rule brings +1.27 ± 0.48 chips per hand and the balanced bot's rule
  +1.55 ± 0.44. The balanced rule is better by **+0.28 ± 0.22**. So our bots have been playing with the weaker of the two
  rules, and switching could already help before any training. The 10,000-deal match in `make_claim_clone.py` checks this.
- What costs chips is opening a closed hand too easily, and breaking up a set of three. What pays is a tile that scores tai,
  and speeding up a hand that is already open. The fixed rules only see part of this, so there is something to learn.
- An example from real self-play (found with the chip estimates of `discard-values`, PR 12): the closed hand
  4577p 234557789s is close to a ping hu worth 5 tai. GreedyBot's rule pongs a 7p or a 5s, because then the hand is ready
  at once. But that open hand has no tai at all, so it isn't even allowed to win. The balanced bot's rule passes. The
  report of `tools/analyze_claims.py` now has a line for such pongs, so we'll see whether the network learns to avoid them.

### 2026-12-28: PPO round 2: a smaller gain, and style bots at the table don't help (branch `ppo-from-balanced`)

**The question.** Round 1 (`bppo_s0` to `bppo_s2`) beat every playstyle. Does training on make it better, and
does it help to train against the style bots instead of only against itself?

**Runs.** 300 more rounds from each round 1 bot, on new deals. The safety rope now pulls to the round 1 bot,
and the critic is the one that bot trained. Three runs had style bots in 2 seats of half of the games
(`--opponents balanced,hightai,defensive`); one control run, from `bppo_s0`, had self-play only.
Everything else is the same as in round 1. All runs were healthy: KL 0.14 to 0.15, about 11% of favourite tiles changed.

**Final scores** (chips per hand, 10,000 duplicate deals each; round 1 score in brackets):

| Network | 3 balanced | balanced + hightai + defensive | 3 of its round 1 bot | 95% CI of that | Training time |
|---|---|---|---|---|---|
| Style bots, seed 0 | +0.477 (+0.469) | +1.525 (+1.442) | +0.089 | −0.057 to +0.235 | 118 min |
| Style bots, seed 1 | +0.592 (+0.429) | +1.629 (+1.343) | +0.182 | +0.036 to +0.328 | 107 min |
| Style bots, seed 2 | +0.598 (+0.434) | +1.606 (+1.412) | +0.173 | +0.024 to +0.321 | 109 min |
| **Self-play only** (from `bppo_s0`) | **+0.691** (+0.469) | **+1.666** (+1.442) | +0.222 | +0.075 to +0.369 | 64 min |

The CIs are about ±0.18 against balanced and ±0.20 at the mixed table. Self-play against style bots seed 0,
head to head (both started from `bppo_s0`): +0.136 (CI +0.004 to +0.267).

**What this shows**
- **Round 2 still improves, but much less than round 1.** Three of the four bots beat the bot they started from;
  seed 0 is level with its own. The gain is 0.09 to 0.22 chips per hand. Round 1 gained 0.73 to 0.82 on its clone.
- **Style bots at the table did not help.** The self-play run did best in every test and trained in a bit over half
  the time. It is only one seed and its lead over seed 0 is barely outside luck, so this says "not worse", not "better".
- **The short checks were too kind.** Seed 0 scored +0.96 in its last 2,000-deal check and +0.48 over 10,000 deals.
  The checks use other deals and have a margin of about ±0.4. They are for spotting broken runs, not for scores.
- Best bot now: `runs/r2_selfplay_s0.pt`. It won all three tests, but it was also picked as the best of four, so its true
  lead is probably a bit smaller than it looks.

**Next:** discards alone are close to levelling off, so the next step is letting the network decide pongs and kongs
(PR 10). That starts from the best bot above.

### 2026-12-28: What is each discard worth, in chips? (branch `discard-values`)

**Goal.** The learning platform should be able to explain why one discard is better than another. Our
network gives every tile a score, but a score isn't a number of chips and it doesn't explain anything.
`ml/discard_values.py` gives for every possible discard: the average chips, a margin of error, and where
the chips come from (hands I win, winning tiles I throw, others' self-draws).

**How it works ("playouts").**
1. *Imagine* the tiles I can't see: three hidden hands and the wall. One made-up set is called a "world".
2. *Play:* in that world, throw tile A, and let the bot play the rest of the hand for all 4 players. Write
   down my chips. Go back, throw tile B in the same world, and so on.
3. *Repeat* in many worlds (1,000 is a good start) and take the averages.

The only input is a `PlayerView`, so the real hidden tiles can't get in. Tests check this: swap the hidden
tiles of a real game for others and the answer stays exactly the same.

**The hard part is step 1.** Dealing the unseen tiles at random looks fair, but it isn't: a real opponent has been
collecting for ten turns, while a random hand is a mess. Compared with the real hands:

| How the hidden hands are filled in (120 positions) | Tiles away from ready | Already ready |
|---|---|---|
| The real hands | 2.14 | 10.0% |
| Dealt at random | 3.45 | 0.1% |
| By the hand reader (small version) | 2.28 | 7.3% |

**The hand reader** (`ml/read_hands.py`, `ml/train_reader.py`) fixes that. It is a second network that learned from
self-play what players hold after certain discards. It fills in a hidden hand one tile at a time, each time
looking at the tiles it already filled in, so the hand fits together. The real hands are only used as the
right answers during training. Its input is the usual grid seen from that opponent's chair (with an empty
hand), plus when each tile was thrown.

**Tried and dropped:** working out the opponents' hands from the bot's own scores, without a new network. Make up
hundreds of hands, replay all discards, and keep the hands with which the bot would have made these
discards (a "particle filter"). Hardly any made-up hand explains ten discards in a row, so after a few turns
all guesses were copies of the same few hands: very sure, and wrong. Slow too (5 to 15 seconds per opponent).
Also tried: giving every imagined player their own row of tiles to draw, so that one pong doesn't change the luck of
the whole table. That made the margins only 8% smaller, so the simpler version stayed.

**Is it honest?** `tools/check_discard_values.py` compares the estimates with playouts that use the REAL hidden hands.
(A bigger check on 2026-12-29 seemed to show that the values are 0.3 chips too high. That was a mistake in the check, see 2026-12-31.)

400 random positions from self-play, 4 discards each, 32 worlds per discard:

| | Truth | Hand reader | Dealt at random |
|---|---|---|---|
| Chips of the bot's own discard | −0.10 | +0.31 | +5.42 |
| **Estimate minus truth** | | **+0.41 ± 0.68** | +5.52 ± 0.82 |
| Hands won | 23.2% | 24.2% | 36.4% |
| Winning tiles thrown | 19.3% | 17.8% | 12.7% |
| Size of the gaps between discards (slope, 1 = right) | | 1.01 ± 0.34 | 0.85 ± 0.31 |
| Two separate estimates agree within their margin (should be about 95%) | | 93% | 94% |

- With the hand reader the estimates are right on average (0 is inside the margin), the gaps have the right size,
  and the margins are honest. Without it, every position looks more than 5 chips better than it is.
- Weak spot: it still finds the table a little too safe, most of all late in a hand (17.0% winning tiles thrown,
  the truth is 21.6%). A bigger reader should help.
- Choosing the discard with the best average of only 32 worlds was 0.5 ± 0.4 chips per decision *worse* than what
  the bot throws. So few worlds are fine for this check but not for advice, and when it's too close to call, the
  bot's own choice (marked with *) is the safest answer.

**Margin of error.** One hand can be +96 or −64 chips, so averages are noisy. All discards are tried in the same
worlds, so a lucky wall is lucky for all of them, and the gap between two discards is what we look at. With 1,000
worlds a gap is known to about ±1.3 chips (±0.6 late in a small hand, ±2.2 early in a big one). 4 times as many
worlds = half the margin. A discard is only called "clearly worse" when the gap is more than 1.5 times its margin
(with ten discards to compare, one easily looks bad by luck). Everything else is "too close to call", and we say so.

**Speed.** One CPU core plays about 80 hands per second. Discards that are clearly worse after a quarter or half of
the worlds sit out the rest, so the time goes to the close calls. One position with 400 worlds takes about 50
seconds on one core; `--workers 14` shares it over 14 cores.

**Three example hands** (4,000 worlds each; `tools/explain_discards.py --worlds 4000` with these numbers shows everything):

| Position | Discard | Chips | Wins | Winning tiles thrown |
|---|---|---|---|---|
| **Which wait?** `--deal 800000015 --seat 3 --turn 12` | 3m: ready, 8 tiles finish the hand | **+5.8** | 69% | 7% |
| | 6m: ready, 4 tiles finish the hand | +3.6 | 56% | 10% |
| **Quick or big?** `--deal 800000024 --seat 0 --turn 9` | 9m: stay ready for a small hand (1.4 tai) | +2.6 | 46% | 14% |
| | 1p: give that up for a big hand (3.0 tai) | +3.1 (too close to call) | 18% | 18% |
| **Push or give up?** `--deal 800000029 --seat 1 --turn 12` | 6s: stay close to ready | −4.0 | 14% | 34% |
| | 3m: break the hand with a safe tile | **−2.7** | 2% | 6% |

In the last one the next player shows three sets, and 6s is somebody's winning tile in 24% of the worlds. All four
3m are visible (three in that player's set), so nobody can win with it.

**What it says about our bot.** 27 positions, 400 worlds each: the bot's own discard was the best one in 6, too
close to call in 20, and clearly worse in 1 (`--deal 800000017 --seat 1 --turn 3`: it throws 4m, but 5s brings
5.5 ± 2.0 chips more, checked with 1,000 new worlds). In that hand the bot could make a hidden "ping hu" (5 tai), but
it keeps three pairs and then pongs one of them, because GreedyBot's fixed rule pongs whenever that brings the hand
closer to ready. With pongs forbidden, 4m brings 2.1 ± 1.0 chips more. So the fixed pong rule costs real chips, one more
reason to let the network decide pongs.

**Good to know**
- The value means "if everybody plays on like the bot". It is not the value against a human or another style.
- The margin only covers luck. What the reader gets wrong about the hidden hands comes on top; the check above
  shows how much that is on average.
- The best discard is picked because its average is the highest, so its lead is on average a bit too big
  when the race is close. Another reason to say "too close to call".
- Train a new reader when the bot changes a lot (about 25 minutes): it reads the discards of one bot.
- New in the engine: `Game.log`, everything the whole table has seen, in order, and `PlayerView.history`, a copy
  of it. No hidden tiles in there (tested). `encode()` and the network's input did not change.

**Next:** train the bigger reader on the GPU and repeat the check. Then live hints: a network that learns the
chips of every discard from many playouts, so the platform gets an answer at once instead of after a minute.

### 2026-12-28: Long runs look after themselves (branch `ppo-from-balanced`)

`tools/run_queue.py` works through a list of runs and tests (`runs/queue.jsonl`), so the PC keeps working
overnight with nobody there. The next job starts when the one before it finishes. A crashed or hung job is
started again from its last save, with 2 fewer workers. A training run is stopped, and the reason saved in
`runs/NAME.stopped`, if its numbers break, it drifts too far from its start, it stops trying different
discards, or a check shows it is clearly worse than the bot it started from.

**Memory.** With 14 workers the PC had promised out 53.4 of its 55.4 GB. Each worker reserved about 0.5 GB for
maths threads it never uses; `OPENBLAS_NUM_THREADS=1` (set by the queue) removes that, about 7 GB in total.
The network and the hands it plays are not affected.

**What it can't survive:** a restart or shutdown of the PC. After that, start it again with the command in
CLAUDE.md; it skips finished jobs.

### 2026-12-26: PPO from the balanced-bot clone beats the balanced bot (branch `ppo-from-balanced`)

**Branch.** `ppo-from-balanced` = `ppo-looser-kl` (PR 8) + `balanced-clone` (PR 7, which has the
opponent bots of PR 5 and the special hands of PR 6). The code merged without conflicts, only the docs
clashed; 134 tests pass. `train_ppo.py` got `--check-vs` (opponents for the checks during training).
Everything below uses the new scoring.

**First: the weaker-pull PPO bots against the balanced bot** (3,000 deals each, new scoring, margin about ±0.29):
seeds 0/1/2 scored −0.642 / −0.601 / −0.597; the first PPO bot (seed 0) −1.084 (−1.108 under the
old scoring). So loosening the rope halved the gap, but every bot started from the GreedyBot clone still
loses to the balanced bot. They win more hands (27.3%) but cheaper ones (2.25 tai on average).

**The starting point:** the balanced-bot clone from the opponent bots thread
(`runs/balanced_clone/clone_with_critic.pt`, copied from that worktree). Same discard as its teacher in
98.3% of fresh positions; level with its teacher over 10,000 deals (−0.023); +0.628 vs GreedyBot
(teacher: +0.676); its critic explains 8.9% of chips (the old one: 4.4%). Its teacher is
`balanced_discards`: the balanced bot's discards with GreedyBot's rules for wins, kongs and pongs,
the same fixed rules our self-play uses.

**Settings:** the same as the best run so far (critic + GAE lambda 0.5, KL weight 0.005, temperature 5,
lr 5e-5, 3 passes per batch), 300 rounds, since 300 rounds did as well as 600 last time.

**Short check run** (60 rounds; checks against 3 balanced bots on 2,000 deals, margin about ±0.35):
+0.137 after 30 rounds and +0.415 after 60. This clone is less sure of itself than the GreedyBot
clone (entropy 0.65 at temperature 5 against 0.20), so the first rounds moved further (about 3% of
discards hit the clip in round 1, then under 1%). It settled within 20 rounds. Passed, so the long
runs started with the same settings.

**Long runs** (300 rounds × 3 seeds, about 70 minutes each; checks vs 3 balanced bots, 2,000 deals):

| Seed | 100 | 200 | 300 | KL to clone at 300 | Favourite tile changed |
|---|---|---|---|---|---|
| 0 | +0.469 | +0.425 | +0.674 | 0.46 | 18.0% |
| 1 | +0.312 | +0.421 | +0.471 | 0.45 | 18.2% |
| 2 | +0.231 | +0.490 | +0.302 | 0.45 | 17.8% |

**Final scores** (10,000 duplicate deals from wall 5,000,000, last checkpoint of every run):

| Network | Against | Chips per hand | 95% CI | Won | Dealt in | Avg tai of wins |
|---|---|---|---|---|---|---|
| Seed 0 | 3 balanced bots | **+0.469** | +0.300 to +0.637 | 25.5% | 17.4% | 2.57 |
| Seed 1 | 3 balanced bots | **+0.429** | +0.261 to +0.598 | 25.3% | 17.4% | 2.58 |
| Seed 2 | 3 balanced bots | **+0.434** | +0.265 to +0.603 | 25.3% | 17.7% | 2.60 |
| Seed 0 | 3 balanced-bot clones | +0.820 | +0.663 to +0.977 | 25.3% | 17.3% | 2.57 |
| Seed 1 | 3 balanced-bot clones | +0.728 | +0.570 to +0.885 | 25.0% | 17.5% | 2.58 |
| Seed 2 | 3 balanced-bot clones | +0.785 | +0.628 to +0.941 | 25.2% | 17.4% | 2.58 |
| Seed 0 | 3 GreedyBots | +1.339 | +1.188 to +1.490 | 23.7% | 18.0% | 2.53 |
| Seed 1 | 3 GreedyBots | +1.347 | +1.197 to +1.498 | 23.3% | 18.0% | 2.55 |
| Seed 2 | 3 GreedyBots | +1.273 | +1.121 to +1.424 | 23.4% | 18.1% | 2.53 |

**What this shows**
- **The RL bot now beats our strongest hand-written bot**, with every seed, by about 0.43 to 0.47
  chips per hand. All three CIs are well above 0. The 3 seeds agree closely.
- Starting point mattered most: the same PPO from the GreedyBot clone lost to the balanced bot by 0.6.
- Against GreedyBot it more than doubles what the clone did (+1.27 to +1.35 against +0.63).
- It beats its own starting clone by more (+0.73 to +0.82) than it beats the balanced bot. The
  balanced bot uses its own pong rule, while the clone uses GreedyBot's fixed rules like our bot does.
- It deals in less often than the clone and the balanced bot (17.4% against about 18%) and wins
  bigger hands than the old PPO bots (2.57 tai against 2.20).
- The checks during training were close to the final numbers this time (+0.30 to +0.67 against
  +0.43 to +0.47), unlike the last run, where they were about double.
- **Against every playstyle** (10,000 duplicate deals each, run on 26–27 Dec; the PC was shut down after
  the first matchup, the cut-off one was rerun from the start):

| Opponents | Seed 0 | Seed 1 | Seed 2 | 95% CI (widest) | Won / dealt in (seed 0) |
|---|---|---|---|---|---|
| 3 balanced | +0.469 | +0.429 | +0.434 | ±0.17 | 25.5% / 17.4% |
| 3 hightai | +2.676 | +2.662 | +2.811 | ±0.24 | 39.0% / 10.6% |
| 3 defensive | +1.378 | +1.380 | +1.323 | ±0.16 | 23.5% / 18.9% |
| balanced + hightai + defensive | +1.442 | +1.343 | +1.412 | ±0.19 | 28.5% / 16.1% |
| 3 GreedyBots | +1.339 | +1.347 | +1.273 | ±0.15 | 23.7% / 18.0% |

  **The goal from 22 Dec is met for these opponents:** every seed beats every playstyle, every CI
  is well above 0. The closest matchup is still the balanced bot.
- New in `train_ppo.py` for the next round: `--critic` / `--critic-head` (carry on from an earlier
  PPO bot, keeping the critic it trained; the bot itself has no value head) and `--opponents` /
  `--opponent-share` (style bots in 2 seats of a share of the training games; their seats give no
  training rows). Tests in `ml/test_ppo.py` and `ml/test_reinforce.py`.

### 2026-12-23: PPO with a weaker pull toward the clone (branch `ppo-looser-kl`)

**Why.** The first PPO bots still picked GreedyBot's tile 98% of the time, and their distance
from the clone (KL) was still rising when training ended. That suggested the rope to the clone
(`--kl-weight 0.02`) was holding them back. This run loosens it; everything else is unchanged
(critic + GAE lambda 0.5, temperature 5, lr 5e-5, 3 passes per batch).

**Resuming after a power cut.** The PC turned off during two earlier long runs.
`ml/train_ppo.py` now saves everything needed to carry on (network, critic, both optimizers,
which deals come next, random numbers) every 10 rounds to `runs/NAME_resume.pt`, writing a
temporary file first so a power cut can't leave a broken one. Run the same command again with
`--resume`. The test runs 3 rounds straight through and 2 rounds plus a resumed 3rd, and gets
the same network to within 1e-5 (the GPU adds numbers in a slightly different order each time).
It was also tried for real: a run killed at round 16 carried on from round 11. `runs/resume_looser.sh`
reruns only the steps that have no result yet.

**Short runs** (100 rounds each, checks on 2,000 deals from wall 6,000,000):

| KL weight | After 50 | After 100 | KL to clone at 100 | Favourite tile changed |
|---|---|---|---|---|
| 0.02 (Week 3) | +0.123 | +0.118 | 0.034 | 1.4% |
| 0.005 | +0.307 | +0.395 | 0.22, levelling off | 6.5% |
| 0 (no rope) | +0.601 | +0.461 | 2.2, still rising fast | 39% |

Checked again on 4,000 other deals (from wall 7,000,000, kept apart from the final test):
0.005 scored +0.350 vs GreedyBot and +0.096 vs Week 3's PPO seed 0. No rope scored +0.386 and
+0.167, but its CIs were wider and it was still drifting away from the clone at full speed.
**0.005 was chosen** as the safer setting with about the same gain.

**Long runs:** KL weight 0.005, 600 rounds, 3 seeds, about 2 hours each. Checks during training
(2,000 deals, margin about ±0.25):

| Seed | 150 | 300 | 450 | 600 | Same tile as GreedyBot at 600 |
|---|---|---|---|---|---|
| 0 | +0.508 | +0.568 | +0.867 | +0.800 | 87.5% |
| 1 | +0.562 | +0.562 | +0.625 | +0.679 | 87.6% |
| 2 | +0.454 | +0.558 | +0.693 | +0.760 | 87.3% |

**Final scores** (10,000 duplicate deals from wall 5,000,000, last checkpoint of every run):

| Network | Against | Chips per hand | 95% CI | Won | Dealt in |
|---|---|---|---|---|---|
| Weak rope, seed 0 | 3 GreedyBots | +0.386 | +0.275 to +0.497 | 25.2% | 18.4% |
| Weak rope, seed 1 | 3 GreedyBots | +0.413 | +0.301 to +0.524 | 25.3% | 18.2% |
| Weak rope, seed 2 | 3 GreedyBots | +0.474 | +0.364 to +0.584 | 25.4% | 18.2% |
| Weak rope, seed 0, after 300 rounds | 3 GreedyBots | +0.377 | +0.272 to +0.482 | 25.5% | 18.2% |
| Weak rope, seed 0 | 3 Week 3 PPO seed 0 | +0.266 | +0.159 to +0.374 | 25.0% | 18.6% |
| Weak rope, seed 1 | 3 Week 3 PPO seed 1 | +0.158 | +0.052 to +0.264 | 24.9% | 18.5% |
| Weak rope, seed 2 | 3 Week 3 PPO seed 2 | +0.279 | +0.173 to +0.385 | 25.0% | 18.4% |

(Week 3 PPO for comparison: +0.152 to +0.159 vs GreedyBot, won 24.8%, dealt in 18.5–18.6%.)

**What this shows**
- **The rope was the limit.** With a weaker rope every seed beats GreedyBot by about 2.7 times
  as much as before, and beats the Week 3 PPO bot of the same seed head to head.
- **Longer training hardly helped.** Seed 0 after 300 rounds (+0.377) and after 600 (+0.386) are
  the same. So "looser" mattered, "longer" didn't (at this rope).
- **The checks during training overstated the gain** (+0.68 to +0.87 against +0.39 to +0.47
  over 10,000 deals), for all 3 seeds in the same direction. The checks use the same 2,000
  deals every time, which seem to suit these bots. Only the big test counts.
- The bots now pick a different tile from GreedyBot in about 12% of positions. They win a bit
  more often and deal in a bit less often, and win with slightly more tai (2.20 against 2.15).
- **Not tested yet:** the new playstyle bots. `balanced` beat the Week 3 PPO bot by 1.1 chips
  per hand, so that's the real test. These networks were trained with the old scoring (before
  the new special hands).
- The extra 600-round run with no rope was taken out of the queue so the PC could rest; it can run another day.

### 2026-12-23: Getting ready to clone the balanced bot (branch `balanced-clone`)

**Why.** xiaopang chose to start the next RL run from a copy of the balanced bot, which is much
stronger than GreedyBot. This branch has the opponent bots and the special hands together, so
the clone and the RL run after it use the same scoring.

**The teacher is `balanced_discards`**: BalancedBot's discards, with GreedyBot's rules for wins,
kongs and pongs. Our networks only decide discards and follow GreedyBot's rules for the rest, so
the teacher plays the same way. Otherwise the clone would learn from hands it never meets itself.
Under the new scoring the teacher scores **+0.733** chips per hand against 3 GreedyBots (CI +0.495 to
+0.971, 3,000 deals). That is about the best a perfect clone could do.

**Can the network see everything the teacher uses?** Yes, as far as tested: the teacher's discard was
rebuilt from the 49 × 34 grid alone for 547 out of 547 positions. One known gap: the grid doesn't
show whether my own kong was concealed, which can matter for 1 tai. That didn't come up in the sample.

**One command for the real run:** `tools/make_balanced_clone.py` collects 100,000 training hands and
5,000 test hands, trains the clone (20 epochs) and its critic, checks for leaks, and plays the
10,000-deal matches. Finished steps are skipped if the PC turns off halfway. A `--tiny` run
(120 hands) went through every step; its 46% accuracy says nothing about the real run.

**Time:** the teacher needs about 2.3 times GreedyBot's computing time per hand, so about 45 minutes to
collect, about 50 to train and 25 to check: 2 to 2.5 hours in all (an estimate).

**What to expect:** the balanced bot's choice is harder to copy than GreedyBot's (it compares up to 10
plans), so the accuracy may be below the 99% of the old clone. The match against the teacher
matters more: level with it means a good copy.

### 2026-12-23: Opponent bots with their own playstyle (branch `playstyle-bots`)

**Why.** GreedyBot is one style. xiaopang wants the RL bot to beat fast, high-tai and balanced
players consistently before we call it the best, so we need those players. GreedyBot already is
the fast one. Three new bots, all rule-based, none of them trained:

| Bot | Rules in short | Code |
|---|---|---|
| `balanced` | For every plan the hand could go for (any hand, half/full flush, all pongs, ping hu, thirteen orphans): value = tai − 2 × steps away. Goes for the best value | `bots/plan_bot.py` |
| `hightai` | Same, but a step only costs 0.7 tai, so it accepts slower hands. Passes on wins under 3 tai while more than 50 tiles are left | `bots/plan_bot.py` |
| `defensive` | Plays like GreedyBot until someone looks close to winning (sets on the table, tiles left), then throws the safest tile it can, or gives up on a bad hand | `bots/defensive_bot.py` |

They only see what their seat can see, and never chow. `balanced` and `hightai` also have their own
pong/kong rule: only if the hand is worth more afterwards.

**Do they play their style?** Each against 3 GreedyBots, 10,000 duplicate deals from wall 5,000,000:

| Bot | Chips per hand | 95% CI | Won | Threw the winning tile | Average tai of wins |
|---|---|---|---|---|---|
| greedy (the baseline) | 0 | | 24.4% | 18.7% | 2.13 |
| **balanced** | **+0.986** | +0.844 to +1.128 | 21.7% | 18.8% | 2.56 |
| hightai | −0.293 | −0.460 to −0.126 | 9.0% | 21.9% | **3.77** |
| defensive | +0.035 | −0.021 to +0.091 | 23.3% | **16.5%** | 2.12 |

- Yes. `hightai` wins far less often but much bigger. `defensive` throws the winning tile less often
  than GreedyBot (16.5% against 18.7%), but that is worth very little here: it scores level.
- **`balanced` is clearly the strongest bot we have**: it wins slightly fewer hands than GreedyBot, but
  each win is worth more (one more tai doubles the chips).

**First look at our RL bot against them** (PPO seed 0, `runs/ppo_s0.pt`, trained only against itself;
3,000 deals each, so the margins are wide):

| PPO seed 0 against | Chips per hand | 95% CI | |
|---|---|---|---|
| 3 GreedyBots (10,000 deals, from 2026-12-22) | +0.155 | +0.093 to +0.217 | ahead |
| 3 defensive | +0.143 | −0.013 to +0.299 | level |
| 3 hightai | −0.005 | −0.371 to +0.361 | level |
| 3 balanced | **−1.108** | −1.380 to −0.836 | **behind** |
| one each of balanced, hightai, defensive | −0.440 | −0.722 to −0.157 | behind |

- So the RL bot does **not** beat every style yet. Beating GreedyBot was too easy a test.
- **Can better discards alone fix that?** The network only decides discards, while `balanced` also has
  its own pong/kong rule. With `balanced` discards and GreedyBot's fixed win/pong/kong rules (a one-off
  test, 3,000 deals) it still scores +0.756 (±0.234), against +0.967 (±0.252) for the full bot
  on the same deals. So most of the lead comes from discards, which the network does control. RL
  has found only a small part of it.
- Likely reason (not tested): the RL bot starts as a copy of GreedyBot, still throws the
  same tile 98% of the time, and is held close to the clone by the KL rope.

**How the settings were chosen.** On practice deals only (from wall 7,000,000, 1,500 deals each),
never on the deals used for the scores above:

| Setting | Tried (chips per hand vs GreedyBot, margin ±0.33 to ±0.43 unless given) | Kept |
|---|---|---|
| `balanced`: cost of one step, in tai | 1: −0.01, 1.5: +0.69, 2: +0.71, 3: +0.69 | 2 (1.5 to 3 can't be told apart) |
| `hightai`: cost of one step | 0.5: −1.54 (wins 5%), 0.7: −0.36, 1: −0.14 | 0.7, for the style: 3.75 tai per win |
| `hightai`: pass on small wins | no: 3.48 tai, yes: 3.75 tai, chips level | yes |
| `defensive`: when it gets careful | late: +0.20 ± 0.10, middle: +0.21 ± 0.16, early: −0.04 ± 0.20 | middle: threw the winning tile 16.4%, against 17.6% for late |

The defensive bot's +0.21 on practice deals shrank to +0.035 on the 10,000 fresh deals: another
reminder to trust only the big evaluation.

**Which tiles are risky?** Measured, not guessed: 900 hands from wall 8,000,000 between greedy,
balanced and hightai bots. For every tile a player could throw, how often would it have given
a ready opponent the win? Thrown earlier by that opponent: 0.5%. Honours: 0 to 2.4%. Middle tiles
with no copies visible elsewhere: 8 to 9%. An opponent with 3 sets on the table is ready about 80% of the time.
These numbers are the `RISK` table in `bots/defensive_bot.py`. Measuring looked at hidden hands;
the bot itself never does.

**Tools.** `tools/evaluate.py` and `tools/play_bots.py` know the new names. `--vs` also takes three
names for a mixed table: `--vs balanced,hightai,defensive`.

**Next (not decided):** (a) train the RL bot against these styles, keeping one for testing only;
(b) start RL from a clone of `balanced` instead of GreedyBot, since it is a much stronger teacher;
(c) from now on report scores against `balanced` as well as GreedyBot.

### 2026-12-23: Special hands from the Seedly guide (branch `seedly-hands`)

xiaopang asked for the hands in <https://blog.seedly.sg/mahjong-probability-guide-singapore/>.
Most were already there. Added:

| Hand | Tai |
|---|---|
| Mixed terminals and honours | 2 (plus 2 for all pongs) |
| All terminals | 5 |
| Pure green | 5 |
| Kong on kong | 5 |
| Eight flowers (wins at once) | 5 |
| Seven flowers robbing the eighth (wins at once) | 5 |
| Winning on the tile that replaces a flower or animal | 1 |
| Complete animal set | 1 extra, so 5 for all four animals |

Code: `engine/scoring.py` and `engine/game.py`, with 12 new tests (114 in all pass).

**Check against the old scoring:** the same 4,000 deals, 4 GreedyBots, old engine and new engine.
98 hands (2.5%) differ, and every one of them contains a new pattern: 89 wins on a
flower/animal replacement tile and 9 complete animal sets. In 5 of the 98 the hand itself
ended differently, because the bot could now win a hand that used to have no tai. The six rare hands
didn't come up in 4,000 deals, so only the tests cover them.

**Effect on training:** probably small (chips changed in 89 of the 4,000 deals), but not measured. The PPO runs
that were going at the time used the old scoring. RL from here on should start from this version.


### 2026-12-22: PPO from the clone, compared with REINFORCE (branch `week3-ppo`)

**What PPO changes.** Self-play, the fixed rules for wins/kongs/pongs, temperature 5 and the
KL rope to the clone are the same as REINFORCE. REINFORCE takes one small step per batch of
2,048 hands and throws the batch away. PPO goes through the batch 3 times in mini-batches of
8,192 discards (33 steps per batch). It stops rewarding a change once a discard's
probability has moved more than 20% (the clip), and skips the rest of a batch if the network
has moved too far from the one that played (`--target-kl 0.01`). Code: `ml/train_ppo.py`,
7 tests in `ml/test_ppo.py`. One test checks that PPO with one pass and one mini-batch takes
exactly the same step as the REINFORCE code.

**Step 1: which advantage?** (`tools/compare_baselines.py`, nothing trained.) A reference
learning direction from 204,800 hands, then 20 normal batches of 2,048 hands, each scored
every way. Cosine = how well a batch's direction matches the reference (1 = same).

| Way of scoring a discard | Match | Without "be more sure" |
|---|---|---|
| Raw chips | +0.273 | +0.148 |
| Same deal (REINFORCE's baseline) | +0.315 | +0.168 |
| Critic, GAE lambda 1 | +0.278 | +0.155 |
| Critic, GAE lambda 0.95 | +0.350 | +0.208 |
| Critic, GAE lambda 0.8 | +0.513 | +0.341 |
| **Critic, GAE lambda 0.5** | **+0.630** | **+0.446** |
| Critic, GAE lambda 0 | +0.647 | +0.461 |

(Margins about ±0.04.) Most of the reference direction (cosine +0.76) is just "be more sure
of your favourite tile". That is true, because the odd tiles thrown at temperature 5 are
usually bad, but it can't improve real play, where the bot always throws its favourite.
So the second column removes that direction. Either way, the critic with a low lambda is
about 2.5 times clearer than the same-deal baseline. Lambda 0.5 was chosen over 0, because
0 trusts the critic completely and the critic only explains 4.4% of chips.

**Step 2: sanity runs** (100 rounds each, checks on 2,000 deals from wall 6,000,000, margin about ±0.11):
critic baseline +0.123 after 50 and +0.118 after 100; same-deal baseline +0.104 and +0.091.
Stable: about 0.3% of discards hit the clip, the network moved about 0.0003 (KL) per batch,
and the target-KL brake never triggered. Both baselines work. The critic was kept, based on step 1.

**Step 3: full runs**, 3 seeds each, about 1 hour per run on the same PC:
PPO 300 rounds (614,400 hands); REINFORCE 600 rounds (1,228,800 hands, the Week 3 settings;
seed 0 is the Week 3 run). Checks during training (2,000 deals, margin about ±0.13):

| Run | 100 | 150 | 200 | 300 | 450 | 600 |
|---|---|---|---|---|---|---|
| PPO seed 0 | +0.251 | | +0.258 | +0.155 | | |
| PPO seed 1 | +0.156 | | +0.220 | +0.212 | | |
| PPO seed 2 | +0.246 | | +0.297 | +0.321 | | |
| REINFORCE seed 0 | | +0.117 | | +0.167 | +0.176 | +0.183 |
| REINFORCE seed 1 | | +0.006 | | +0.145 | +0.135 | +0.163 |
| REINFORCE seed 2 | | +0.018 | | +0.167 | +0.172 | +0.183 |

**Final scores** (last checkpoint of every run, 10,000 duplicate deals from wall 5,000,000):

| Network | Against | Chips per hand | 95% CI | Won | Same discard as GreedyBot |
|---|---|---|---|---|---|
| PPO seed 0 | 3 GreedyBots | +0.155 | +0.093 to +0.217 | 24.8% | 97.8% |
| PPO seed 1 | 3 GreedyBots | +0.159 | +0.095 to +0.223 | 24.9% | 97.7% |
| PPO seed 2 | 3 GreedyBots | +0.152 | +0.090 to +0.214 | 24.8% | 97.9% |
| REINFORCE seed 0 | 3 GreedyBots | +0.137 | +0.080 to +0.194 | 24.7% | 98.1% |
| REINFORCE seed 1 | 3 GreedyBots | +0.120 | +0.062 to +0.177 | 24.8% | 97.9% |
| REINFORCE seed 2 | 3 GreedyBots | +0.148 | +0.088 to +0.208 | 24.9% | 97.7% |
| PPO seed 0 | 3 clones | +0.188 | +0.128 to +0.248 | 24.9% | |
| PPO seed 1 | 3 clones | +0.212 | +0.151 to +0.274 | 25.0% | |
| PPO seed 2 | 3 clones | +0.210 | +0.150 to +0.269 | 24.9% | |
| PPO seed 0 | 3 REINFORCE seed 0 | +0.019 | −0.039 to +0.077 | 24.5% | |
| PPO seed 1 | 3 REINFORCE seed 1 | +0.015 | −0.040 to +0.070 | 24.5% | |
| PPO seed 2 | 3 REINFORCE seed 2 | −0.027 | −0.083 to +0.029 | 24.3% | |

**What this shows**
- Every RL run beats both GreedyBot and the clone, with every seed. That settles the
  Week 3 worry that the REINFORCE result was one lucky seed.
- **PPO and REINFORCE end up level.** Against GreedyBot PPO averages +0.155 and
  REINFORCE +0.135, but each CI is about ±0.06, and head to head all 3 CIs include 0.
- **PPO learns faster.** After 100 rounds (204,800 hands) PPO already scored +0.16 to +0.25,
  while REINFORCE was still near 0 at 150 rounds (except seed 0). PPO needs half the hands
  for the same final result. In time it is about even, because PPO spends longer learning
  from each batch (12 s per round against 6 s).
- PPO's 3 seeds are very close (+0.152 to +0.159). The 2,000-deal checks made seed 2 look
  much better (+0.321), but over 10,000 deals it was the same as the others. That is a
  reminder to judge only on the big evaluation.
- The clip hardly ever acted (about 0.3% of discards), so here PPO behaves like REINFORCE with
  more, smaller steps and a better advantage. The safety limits matter more when the network moves faster.
- All bots still match GreedyBot on about 98% of discards. The gain comes from about 2% of
  positions. KL to the clone was still rising at the end (0.04 to 0.05), so the rope
  (`--kl-weight 0.02`) may be what holds them close to the clone.

**The PC turned off during the night.** All 3 PPO runs had finished. REINFORCE seed 1 was
cut off halfway (it can't resume), so it was run again from the start. The partial files are in
`runs/cut_off/`. `runs/resume.sh` reruns only the steps that have no result yet.

**Next (not decided):** (a) a weaker KL rope or longer PPO runs, to see whether the gain
keeps growing; (b) let the network decide pong/kong claims, the next item in the plan; (c) DQN
as a second family of algorithms (Weibin's suggestion).

### 2026-12-21: First RL results: REINFORCE from scratch and from the clone (branch `week3-reinforce`)

**What REINFORCE does.** The network plays itself in all 4 seats and picks tiles
at random, following its own probabilities. If a hand ends with more chips than
expected, the discards of that seat become a bit more likely; if fewer, less
likely. No GreedyBot answers are used for discards. Wins, kongs and pongs still
follow GreedyBot's fixed rules, also for the from-scratch network.

**Final scores** (duplicate matches; walls from 5,000,000, never used in training or in the
checks during training; the last checkpoint of each run, not the best-looking one):

| Network | Against | Deals | Chips per hand | 95% CI | Won |
|---|---|---|---|---|---|
| Untrained (random weights) | 3 GreedyBots | 3,000 | −4.41 | −4.59 to −4.22 | 0.4% |
| From scratch, run A (round 500) | 3 GreedyBots | 10,000 | −2.00 | −2.14 to −1.86 | 5.4% |
| From scratch, run B (round 500) | 3 GreedyBots | 10,000 | −2.13 | −2.26 to −1.99 | 5.6% |
| From scratch, run A (round 500) | 3 clones | 3,000 | −2.19 | −2.44 to −1.94 | 5.1% |
| Clone, before RL (Week 2) | 3 GreedyBots | 10,000 | −0.024 | −0.058 to +0.010 | 24.4% |
| Clone + RL, temperature 3 | 3 GreedyBots | 10,000 | +0.002 | −0.039 to +0.042 | 24.5% |
| **Clone + RL, temperature 5** | 3 GreedyBots | 10,000 | **+0.137** | +0.080 to +0.194 | 24.7% |
| **Clone + RL, temperature 5** | 3 clones | 10,000 | **+0.174** | +0.120 to +0.229 | 24.8% |

**From scratch: it learns, then gets stuck.** Checks during training (1,000 deals from
wall 6,000,000, margin about ±0.4):

| Run | Setting | 0 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|---|
| A | 64 deals × 8 plays, entropy bonus 0.01 | −4.07 | −1.80 | −2.18 | −2.08 | −1.97 | −2.31 |
| B | as A, entropy bonus 0.002 | −4.07 | −2.15 | −2.21 | −2.15 | −2.01 | −1.74 |
| C | as B, 512 different deals × 1 play, no baseline | −4.07 | −2.84 | −2.32 | −1.98 | −2.24 | −2.26 |

- One round = 512 hands. In self-play, drawn hands fell from 97% to about 50%
  between rounds 40 and 80: the network found out how to win.
- **What it found:** collect pairs and win with all pongs (pong pong hu, 2 tai). In
  a sample of 200 deals, 50 of run A's 57 wins were all-pongs hands (run B: 54 of 64).
  It hardly ever wins with runs, and matches GreedyBot on only 18% of discards.
- **Likely reason (not proven):** our fixed rules claim pongs but never chow, so pairs get
  help from other players' discards and runs don't. All pongs also always has
  enough tai to win. Runs only pay off once several choices are right together.
- I guessed the entropy bonus was drowning out the small early gains from runs.
  Runs B and C tested that and it was wrong: all three settle at about −2.
- Run A was planned for 1,500 rounds and stopped by hand at about 560, because it
  had been flat since round 100. Longer training is therefore untested.
- "Same deal" baseline: useless from scratch (noise 105–115% of raw chips, because
  the 8 plays of a deal go completely different ways), but it removes 65% (temperature 3)
  or 37% (temperature 5) of the noise when starting from the clone.

**From the clone: a small, real improvement.** Two runs of 600 rounds (2,048 hands
each, learning rate 2e-4, KL weight 0.02), one with temperature 3 and one with 5. Higher
temperature = tries more unusual tiles. Only temperature 5 beat GreedyBot; it
changed its favourite tile in only about 1.4% of positions. It has been run with
one seed only.

**Next:** PPO from the clone. From-scratch training answers "does RL work here?" (yes),
but the clone is a much better starting point.

### 2026-12-15: Value head (critic) for RL (branch `week2-eval`)

**What and why.** RL needs two things from the network: which tile to throw
(the *actor*, already trained by cloning) and a guess of how many chips the hand
will bring from here (the *critic*). RL judges a move by "did things go better
than the critic expected?", which is far less noisy than raw chips. All three
networks now take `value_head=True`: a small extra head on the same body
(`forward_with_value()`), predicting chips / 16. Plain `model(state, mask)` is
unchanged, so `NetworkBot` and old files work as before.

**Try 1: train both heads together from scratch** (`--value-weight 0.5`, same
15,000 hands and settings as Week 1). It did not work well:

| Model | Discard test accuracy (Week 1 → with critic) | Critic: explained variance at the end |
|---|---|---|
| suitgrid | 99.23% → 99.07% | +6% at epoch 5, then down to 0% |
| team ResNet | 98.43% → 97.86% | +5% at epoch 1, then down to −6% |

The critic memorised: its training error kept falling while its test error rose.
Each hand gives about 42 rows with the *same* chips result, and that result is
mostly luck, so with 15,000 hands the network can learn "this exact hand won 32
chips" instead of anything general. Because the body is shared, that also cost
the discard head accuracy.

**Try 2 (kept): freeze the finished clone and train only a new value head on
80,000 more hands** (`--init runs/suitgrid_nobn.pt --value-only`, files
`greedy_20k_part1..4`, 3.4M rows, 4 epochs, about 4 minutes). Tested on the
fresh 5,000-hand file (`tools/analyze_value.py`):

| Model | Explains (all, 95% CI) | Early (80+ tiles left) | Middle (50–79) | Late (under 50) | Discard accuracy |
|---|---|---|---|---|---|
| suitgrid + critic | **4.4%** (3.8–4.9%) | 2.7% | 5.2% | 4.1% | 99.23% (unchanged) |
| team ResNet + critic | 2.4% (2.0–2.8%) | 1.2% | 3.3% | 1.0% | 98.43% (unchanged) |
| Baseline: table of average chips by shanten × tiles left × dealer | 2.6% | | | | |

- **Is 4.4% any good?** "Explained variance" = how much of the spread in chips
  the critic predicts (0% = always guessing the average). Most of a hand's
  result is luck nobody can see yet (what the wall holds, what the others hold),
  so the ceiling is low. The critic beats a hand-made baseline that knows how
  close the hand is to winning (2.6%), and its CI (re-drawing whole hands 1,000
  times) is well above 0, so it has learned something real. It points the right
  way: it guesses +1.3 chips on average for seats that go on to win and −0.6
  for those that don't.
- The test that checks this: with `--value-only` the saved file's discard scores
  are exactly the clone's (`ml/test_model.py`).
- **`bc_model.pt` is now `runs/suitgrid_vonly.pt`** (suitgrid clone + critic).
  The 10,000-deal duplicate match gives exactly the same result as before
  (−0.024 chips per hand), as it should with identical discards.
- During RL the critic keeps learning from the RL games; this is only a warm
  start so the first updates aren't driven by a random critic.

### 2026-12-14: Duplicate evaluation and Milestone 1 (branch `week2-eval`)

**What duplicate evaluation is.** Every *deal* (one shuffled wall, one dealer,
one round wind) is played 4 times. Each time the tested bot sits in a different
seat, with GreedyBot in the other three. Over the 4 plays it has held every hand
of the deal once, so the luck of the deal cancels out. Score per deal = its
chips averaged over the 4 seats. 0 = level with GreedyBot. Deals use wall numbers
from 5,000,000 (never a training or test hand). Script: `tools/evaluate.py`.

**Sanity checks** (also in `tools/test_evaluate.py`):
- GreedyBot vs 3 GreedyBots: exactly +0.000, CI +0.000 to +0.000 (all 4 plays
  are the same game, and mahjong is zero-sum).
- RandomBot vs 3 GreedyBots, 200 deals: −4.63 chips per hand (CI −5.37 to −3.90).
- Same deals in, same numbers out (repeatable).

**Results, 10,000 deals (40,000 hands) per clone vs 3 GreedyBots:**

| Clone | Chips per hand | 95% CI | Changed the outcome of | Same discard as GreedyBot |
|---|---|---|---|---|
| suitgrid | −0.024 | −0.058 to +0.010 | 11.9% of deals | 99.2% of 424,365 |
| team ResNet | −0.018 | −0.057 to +0.021 | 17.3% of deals | 98.4% of 424,517 |

- **Milestone 1 met:** both CIs include 0, so both clones play level with
  GreedyBot. They can't be told apart from each other either.
- **How much luck the method removes:** the same 40,000 hands treated as
  ordinary hands (as `play_bots.py` does) give ±0.141; duplicate gives ±0.034.
  That is about 4x narrower, the same as playing about 17x more ordinary hands.
  (With RandomBot the gain disappears, because it changes every deal.)
- 10,000 deals take about 4.5 minutes on 14 cores.

### 2026-12-14: Combined with the team's Stage 4 work (branch `week1-clone`)

**Correction:** the earlier entries below say the 95.5% ResNet's code "was not
in the repo". It was on GitHub `main` all along (commits c9d3e96 and 99c949d:
`DiscardResNet`, `NetworkBot`, `merge_data.py`). The local checkout was just 2
commits behind. Lesson: `git fetch` before starting work. In the 2026-12-14
entries below, "ResNet" means the Week 1 grid network (now `suitgrid`, at the
time with BatchNorm), not the team's `DiscardResNet`.

What changed when combining:
- The team's models stay exactly as they were. The Week 1 network is added as a
  third option, `--model suitgrid` (`SuitGridResNet` in `ml/model.py`); the
  table summary is always on (`--no-table-summary` turns it off).
- It was retrained **without BatchNorm** to follow the team rule (same behaviour
  in training and play, safe for RL). That cost about 0.35 points (99.58% → 99.23%).
- `NetworkBot` loads any saved model through `ml.model.load_model`.
- `collect_data.py` keeps the team's memory-saving packing and adds `--workers`
  and `--first-game-id`.

**Fair comparison** (rule in CLAUDE.md: same hands, same split, two numbers).
Both trained the same way: 15,000 hands of `greedy_20k.pt`, 20 epochs, same GPU
script. Tested on the fresh 5,000-hand file, then 1,000 hands at the table
(3 GreedyBots + the network, `play_bots.py --seed 7`):

| Model | Weights | Fresh test (95% CI) | Same as GreedyBot at the table | Points/hand at the table |
|---|---|---|---|---|
| Team `resnet` (DiscardResNet) | 343k | 98.43% (98.37–98.49%) | 98.4% of 10,552 discards | +0.48 ± 0.43 |
| `suitgrid`, dropout 0.1 | 1.85M | **99.23%** (99.19–99.27%) | **99.2%** of 10,509 discards | +0.09 ± 0.41 |

- Both play level with GreedyBot on points (the differences are within the ± error).
- The team ResNet also does much better on the GPU with 15,000 hands (98.4%) than it
  did on 5,000 hands (95.5%), so the extra data helped it too.
- `suitgrid` wins on both numbers by about 0.8 points, but it is 5.4x bigger.
  CLAUDE.md says a bigger model is kept only if it *clearly* beats the simpler
  one on both. **Decided:** keep both, swap later if size is a problem (see
  "Decisions and why"). `bc_model.pt` is the suitgrid one for now.
- The team ResNet's train score (99.9%) is well above its test score (98.4%), so
  it is memorising a little. Dropout or more data may close that gap; not tried yet.

### 2026-12-14: 99.6%: the fix was the network, not the data

- **100,000 hands, no dropout:** 94.63%. Turning dropout off didn't help either,
  so neither data nor dropout was the limit.
- **Idea:** GreedyBot's choice depends on the *whole* hand (shanten splits all 14
  tiles into sets and a pair across every suit). The ResNet's 1×3 filters only
  look at neighbours within one suit, and only the very last layer saw the whole
  table. So each block got a **whole-table summary** ("squeeze and excitation":
  average every feature over all tiles, and use that to turn features up or down
  everywhere). Now every tile's column knows things like "this hand already has
  its pair". Code: `TableSummary` in `ml/model.py` (now part of `--model suitgrid`).
- **Results** (trained on 15,000 hands of `greedy_20k.pt`, dropout 0.1, 20 epochs, about 8 min):

| Model | Weights | Same-file test (5,000 hands) | Fresh test file (5,000 hands) |
|---|---|---|---|
| ResNet 128×6 (before) | 1.80M | 88.93% | 88.83% (88.68–88.98%) |
| ResNet 128×6 + table summary | 1.85M | 99.62% | **99.58% (99.55–99.61%)** |
| ResNet 192×10 + table summary | 4.21M | 99.76% | 99.71% (99.69–99.74%) |

- **Checks on the new model:** 0 test hands or positions in training; seeds 0/1/2
  give 99.62% / 99.65% / 99.65%; with scrambled answers it falls to 15.0% (train
  score creeps from 10.0% to 13.9% as it memorises noise, as expected); of
  20,000 held-out discards 99.59% match, 0.14% are a different but equally good tile,
  0.27% have fewer useful tiles, and **none** make the hand worse (shanten).
- **Saved as `bc_model.pt`:** the 128×6 + table summary model (`runs/se_128x6.pt`).
  It is smaller and faster than 192×10, which matters for RL self-play, and only
  0.1 points behind. *(Later replaced by the BatchNorm-free version, 99.23%; see the entry above.)*
- **Lesson:** the 15k→100k data gains were real (88.9%→94.8%), but they were
  making up for a network that couldn't see the whole hand. Fixing what the
  network can see was worth more than 13x the data. The extra 180,000 hands
  are kept for later.

### 2026-12-14: Checking the results are real, not luck

Method and tools: `tools/verify_bc.py` (leak check, baselines, margin of error),
`ml/train_bc.py --shuffle-labels` and `--seed`.

| Check | What it shows | Result |
|---|---|---|
| Test hands in training? | Test hands are numbered from 1,000,000 and training hands 0–99,999. Each hand's wall is shuffled from its number, so the hands are different deals | 0 shared hands |
| Test positions seen in training? | Every test grid fingerprinted and looked up in all 4.25M training grids | 0 of 211,920 |
| Random legal discard | Score with no learning at all | 10.0% |
| Untrained network | Same ResNet, random weights | 12.4% |
| Scrambled answers | Same training, but every answer replaced by a random legal tile. Train score stays at 10% (nothing to learn); test score wobbles between 10% and 23% by chance and ends at 15% | Collapses, as it should |
| Different random seeds | 15,000-hand ResNet trained 3 times with different starting weights | 88.9%, 88.2%, 88.7% (spread about ±0.4) |
| Margin of error | 95% confidence interval, re-drawing the 5,000 test hands 1,000 times | 100k model: 94.78% (94.68–94.90%). 15k model: 88.83% (88.68–88.98%). MLP: 74.94% (74.74–75.14%) |

Conclusion: the agreement comes from real learning. The test is fair (no
overlap), the margin of error is about ±0.1 points, and changing the random seed
moves the score by less than half a point. The jump from 88.9% to 94.8% is far
bigger than either, so it comes from the extra data.

One caveat: `train_bc.py` keeps the epoch with the best test score, which can
flatter a result slightly. For the 100k run the best epoch was the last one, so
it makes no difference there.

### 2026-12-14: Scaling up the data to reach 95%

Goal: the clone matches GreedyBot 88.9% on new hands and 95% on hands it trained
on, which is a sign of memorising (overfitting). More data is the usual fix.

- **Check: can 100% be reached at all?** Yes. GreedyBot's discard was rebuilt
  exactly from the 49 × 34 grid alone for 5,000 out of 5,000 random rows, so the
  network sees everything it needs. Whatever it gets wrong, it is a learning
  problem, not missing information.
- **Packed storage** (`ml/packed.py`): the grid is stored as bits (205 bytes
  instead of 3,332) while training, so 100,000+ hands fit on the GPU. Unpacking
  gives back exactly the same grid (tested).
- `train_bc.py` now takes several data files and a separate `--test-data`
  file. `collect_data.py` has `--first-game-id` so each file has its own hand
  numbers.
- Collecting: a fresh 5,000-hand test file (`greedy_test5k.pt`, hands numbered
  from 1,000,000) and 80,000 more training hands (`greedy_20k_part1..4.pt`).
- **Learning curve on the first 20,000 hands** (same 5,000 test hands, ResNet, dropout 0.1, 20 epochs):
  3,750 training hands 76.7%, 7,500 hands 77.7%, 15,000 hands 88.9%. The big jump
  between 7,500 and 15,000 suggests the network needs enough examples (and
  training steps) before it "gets" how shanten works.
- **100,000 training hands** (tested on the fresh 5,000-hand file): **94.78%**
  held-out match, top-3 99.6%. Train match (with dropout on) was 94.1%, lower
  than test, so it is no longer memorising. About 2 minutes per epoch, 45 minutes in all.
  Saved as `runs/data100k_drop10.pt`.
- **200,000 training hands** (another 100,000 hands, `part5..9`, same settings):
  **94.11%** (95% CI 94.00–94.24%). That is *not* better than 100,000 hands. The
  "train" score (93.0%, measured with dropout on) is below the test score, so
  the network can't even fit its own training hands fully: it is now
  *underfitting*. Data is no longer what holds it back; the model and the
  dropout are. Next try: 100,000 hands with no dropout (94.63%, see above).

### 2026-12-14: Winter Week 1, data and the discard clone

**Setup**
- Training moved from Colab to the local PC. System Python 3.14 had the
  CPU-only PyTorch, so the repo has a `.venv` with PyTorch 2.14.1 built for
  CUDA 13.0 (needed for RTX 50-series cards).
- `collect_data.py` got `--workers`: 20,000 hands now take 3.8 minutes on 14
  cores instead of about 35 minutes on one.

**Data**: 20,000 hands, 850,343 discards, 2.9 GB (`datasets/greedy_20k.pt`, seed 0).
97% of hands end in a win.

**Training** (15,000 hands to train on, 5,000 held out, 20 epochs each, ~6 min per ResNet run)

| Model | Dropout | Train match | Held-out match |
|---|---|---|---|
| MLP | none | 85.9% | 74.1% |
| MLP | 0.3 | 72.7% | 75.0% |
| ResNet | none | 95.3% | 88.0% |
| ResNet | 0.3 | 82.4% | 82.8% |
| ResNet | 0.05 | 92.0% | 88.6% |
| ResNet | **0.1** | 90.7% | **88.9%** (saved as `bc_model.pt`) |

**What kind of mistakes** (`tools/analyze_bc.py`, 20,000 held-out discards, best model)
- 88.7% exact match with GreedyBot
- 4.3% a different tile that is just as good (same shanten and useful tiles; only the tie-break differs)
- 6.3% same shanten but fewer useful tiles
- 0.7% worse shanten (a real mistake)
- So 93.0% of its discards are as good as GreedyBot's.

**What we learned**
- The ResNet beats the MLP by about 14 points. Looking at tiles of a suit side by
  side (1-2-3 next to each other) matters.
- Without dropout the ResNet memorises: 95% on its own hands, 88% on new ones.
  Dropout 0.3 is too strong (it can't even fit its own hands); 0.1 is best.
- *(Wrong, see the correction above:)* "The old 95.5% clone's code was not on
  the PC or in the repo." It was on GitHub `main`; the local copy was behind.

## Decisions and why

- **2026-12-22, roadmap** (xiaopang, agreed in the project chat): 1) finish the discard network;
  2) special-hand scoring and tougher opponents (older bots, other styles), plus a defence check
  (how often the bot throws the winning tile); 3) hand the network pong and kong decisions;
  4) chow; 5) explanations (chips per discard) and the web demo. One addition at a time, so if
  play gets worse we know which change caused it. Each stage needs a "finished" rule, for
  example: the new bot beats the previous one over 10,000 deals on 3 seeds, or longer training
  stops helping. Special-hand scoring comes early because the bot learns from chips: changing
  the payouts later would mean everything learned before used the wrong rewards. Claims are due
  by Term 2 Week 8 and the project in April, so time on discards is limited.

- **2026-12-23, next RL run starts from a clone of the balanced bot** (xiaopang), not from the GreedyBot
  clone. The old `bc_model.pt` is kept.
- **2026-12-23, start with 100,000 hands for the new clone**: 15,000 were enough to copy GreedyBot, but this teacher's
  rules are more complicated, and more data also gives a better critic.
- **2026-12-23, opponent bots may have their own pong/kong rules**: a high-tai player who pongs like
  GreedyBot isn't a high-tai player. The network's bots keep GreedyBot's fixed rules until the
  network learns to claim. None of the bots chow.
- **2026-12-23, `hightai` is tuned for style, not for chips**: a slightly faster version lost less, but
  we want an opponent that really goes for big hands.
- **2026-12-23, keep the team's tai values where the Seedly guide differs** (xiaopang): only
  missing hands were added; full flush stays at 5 and seven pairs stays out. RULES.md has
  the full list of differences.

- **2026-12-22, PPO uses the critic with GAE lambda 0.5**: in `tools/compare_baselines.py` its
  learning direction matched the reference about 2.5 times better than the same-deal baseline.
  Lambda 0 was about as good, but it would trust a critic that explains only 4.4% of chips.
- **2026-12-22, compare RL algorithms at equal training time, with 3 seeds each**: PPO 300 rounds
  and REINFORCE 600 rounds both take about 1 hour. One seed was not enough to trust a result.
- **2026-12-15, critic trained on a frozen clone**: training both heads together
  from scratch let the critic memorise and cost the discard head 0.2–0.6 points;
  freezing the clone and training only the critic on 80,000 hands keeps the
  discards exactly as cloned and gives the better critic. Kept for both models.
- **2026-12-14, evaluation = duplicate matches**: 10,000 deals per comparison by
  default; "level with" means the 95% CI includes 0. Fixed dealer/round-wind
  cycle per deal (not the dealer rule) so all 4 rotations of a deal match.

- **2026-12-14, keep both discard clones** (xiaopang): keep the team ResNet
  (`resnet`, 343k weights, 98.4%) and `suitgrid` (1.85M weights, 99.2%) side by
  side. Use `suitgrid` for now; swap to the smaller ResNet later if size becomes
  a problem (for example for the web demo or fast RL self-play).

- **2026-12-14, work on branches** (xiaopang): every piece of work goes on its own
  branch with a pull request to `main`, so nobody's work gets overwritten.
- **2026-12-14, data and models stay out of Git**: a 20,000-hand file is 2.9 GB,
  so they are shared through Google Drive or regenerated (same seed = same data).

- **2026-12-14, claim rules stay fixed while cloning** (team reply to Weibin):
  discards first, then pong/kong, then chow, so if something goes wrong we know
  which addition caused it. GreedyBot always wins if allowed; kongs or pongs only
  for a tile that scores tai or lowers shanten; never chows. Chowing opens the
  hand and loses the concealed-hand tai, and a hand with no tai can't legally
  win, so we don't want the clone to copy that habit. Chow is left for RL.
- **2026-12-14, a second RL algorithm** (Weibin's feedback: the plan is split
  between game/web work and RL, so put more weight on RL and try at least one
  algorithm besides PPO to build intuition). Suggestion: REINFORCE with a
  baseline first (PPO is REINFORCE plus safety limits, so it shows why those
  limits matter), DQN as a contrast from a different family. Plan not changed yet.
- **2026-12-14, test split**: 5,000 held-out hands, kept the same size as the old
  95.5% benchmark so numbers can be compared.
