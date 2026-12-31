# Singapore Mahjong RL

A bot that learns Singapore mahjong: first by copying a rule-based greedy bot
(behavioral cloning), then by improving through self-play reinforcement learning.

## About the developer

I'm new to machine learning and still learning Python. When working with me:
- Explain ML terms in plain language the first time they come up.
- Prefer simple, readable code with comments over clever or compact code.
- Make one change at a time and tell me how to check it worked.
- If a request skips ahead of the current stage, say so before building it.

## Working as a team (Git)

- **Never commit to `main` directly.** Start every piece of work on a new branch
  from the latest `main` (`git fetch`, then `git checkout -b <name> origin/main`),
  push it, and open a pull request so teammates can look first.
- Fetch before you start and before you say what is "in the repo": teammates
  push to `main` too.
- After every step, add a dated entry to [PROGRESS.md](PROGRESS.md): what was
  done, the results, and why decisions were made.
- Data files and models (`*.pt`) are not in Git (too big). Share them through
  Google Drive, or regenerate them with the commands below (same seed = same data).

## Plan (do the stages in order)

1. **Game engine** — Singapore rules: deal, draw, discard, pong/chow/kong, win
   detection, tai counting, payouts, bonus tiles (flowers, animals).
2. **Rule-based bots** — `RandomBot` (tests the engine, lowest benchmark) and
   `GreedyBot` (teacher + main benchmark).
3. **Data collection** — 4 greedy bots play; every discard is saved as a row.
4. **Behavioral cloning (supervised learning)** — network learns to copy GreedyBot.
5. **Reinforcement learning (PPO)** — start from the BC weights, self-play,
   reward = chips won/lost per hand, KL penalty toward the BC model.
6. **Evaluation** — duplicate mahjong (same shuffled walls, seats rotated),
   measured in average chips per hand vs GreedyBot.

Current status: **stages 1–3 built and tested** (engine, bots, data collection).
Stage 4 (behavioural cloning): both models trained on the same 5,000 hands and
the same test split. MLP: 61.3% test accuracy (best epoch 9, then overfits),
51% agreement at the table. ResNet: 95.5% test accuracy (still improving at epoch
19), 94.9% agreement at the table, points level with GreedyBot. ResNet kept.
Winter Week 1 (GPU, 15,000 training hands, 5,000 fresh test hands): ResNet 98.43%
(98.4% at the table); new `suitgrid` model 99.23% (99.2% at the table). Both
level with GreedyBot on points. Both are kept; `suitgrid` is used for now, and we
swap to the smaller ResNet later if size becomes a problem.
Winter Week 2: duplicate evaluation (`tools/evaluate.py`): both clones are level
with GreedyBot over 10,000 deals (suitgrid −0.024, CI −0.058 to +0.010 chips per
hand), so Milestone 1 is met. All three networks can carry a value head
(critic); `bc_model.pt` is now the suitgrid clone plus a critic trained on
80,000 hands (explains 4.4% of chips per hand; discard play unchanged), ready
to load into RL. Details in PROGRESS.md.
Winter Week 3 (stage 5 started with REINFORCE, before PPO): `ml/train_reinforce.py`.
Starting from the clone it beats GreedyBot by +0.137 chips per hand (CI +0.080 to
+0.194, 10,000 deals). Starting from random weights it learns (−4.41 to −2.00) but gets
stuck on all-pongs hands. Details in PROGRESS.md.
PPO from the clone (`ml/train_ppo.py`, critic + GAE lambda 0.5, 3 seeds): +0.155,
+0.159 and +0.152 chips per hand vs GreedyBot over 10,000 deals each; REINFORCE with 3 seeds:
+0.137, +0.120, +0.148. Head to head, PPO and REINFORCE are level (+0.019, +0.015, −0.027,
every CI includes 0). PPO gets there on half the hands and learns faster early on, in the
same training time (about 1 hour per run).
With a weaker pull to the clone (`--kl-weight 0.005`, 600 rounds, 3 seeds) PPO beats GreedyBot
by +0.39 to +0.47 chips per hand and the first PPO bots by +0.16 to +0.28 (10,000 deals each).
Opponent bots (2026-12-23): `balanced`, `hightai` and `defensive`, each with its own playstyle.
Against 3 GreedyBots over 10,000 deals: balanced +0.986, defensive +0.035 (level), hightai −0.293.
**`balanced` is the strongest bot we have.** PPO seed 0 is level with defensive and hightai but loses
to balanced (−1.108, CI −1.380 to −0.836), so beating GreedyBot alone is no longer enough.
The balanced bot was cloned (`tools/make_balanced_clone.py`: 98.3% same discard, level with its teacher).
**PPO from that clone (new scoring, KL weight 0.005, 300 rounds, 3 seeds) beats the balanced bot by +0.43
to +0.47 chips per hand and GreedyBot by +1.27 to +1.35** (10,000 deals each).
Round 2 (300 more rounds from those bots, 2026-12-28) gained only +0.09 to +0.22 on them. Style bots at the training
table did not help: self-play only was at least as good and faster. It gave `runs/r2_selfplay_s0.pt`, +0.69 vs the
balanced bot. Checks during training (2,000 deals) are only for spotting broken runs; quote 10,000-deal scores.
Tuning PPO (2026-12-29: KL penalty, exploration, reward scaling, learning rate) gave no big win. The best pair, KL weight 0
and temperature 8, is at most slightly better than KL 0.005 and temperature 5. Round 3 (300 more rounds with it, 3 seeds) beats
the round 2 bot by +0.12 to +0.16 (100,000 deals each). **Best bot: `runs/r3_s2.pt`.**
Pong and kong (2026-12-28, step 3 of the roadmap): the code for letting the network decide them is ready and
tested (`ml/decisions.py`, `tools/make_claim_clone.py`). The training runs come next, with the tuned settings. Details in PROGRESS.md.
Chow (2026-12-28, step 4): the code is ready and tested too. Its training waits until the pong/kong bots have been
checked, because it starts from the best of them. The fixed chow rule was checked on 204,000 questions played out both ways: it
is right, and hard to beat. The network copies it badly from few hands, so `--chow` learns from 287,000.
Equal views and a better judge (2026-12-31): the network now treats the three suits and both directions the same (`equalviews`), and the critic learns with all of its weights
(`ml/critic.py`). Three training steps with that, half an hour together, beat the best bot of the night before by +0.47 (100,000 deals). **Best bot: `runs/long_3.pt`.**
The order of the discards (2026-12-31, xiaopang decides if it stays): 12 more input lines show when each tile was thrown. 10 minutes of training with them bring +0.17 chips per
hand (50,000 deals). After half an hour that bot is level with one that trained for an hour and a half without them. **But against the balanced bot it is clearly worse (+1.45 instead of +1.98),
because it trained only against copies of itself. Don't build on it until that is solved** (PROGRESS.md). So a new bot needs three matches: against its parent (100,000 deals), against `balanced`
(40,000) and against `balanced,hightai,defensive` (20,000).
The old Rust project lives on the `old` branch.

## Decisions already made

- **Language:** Python for everything, including the engine. Only rewrite hot
  spots (e.g. shanten) in Rust/Numba later, if profiling shows the engine is
  the bottleneck. (Dec 2026: working suit by suit made the bots' shanten questions
  about 10 times faster in plain Python, so that isn't needed now.)
- **Network decides discards only at first.** Claims follow fixed rules:
  always win if allowed; kong > pong; never chow. Hand claims to the network
  later, one at a time (pong/kong first, chow next, win last), as extra
  outputs on the same network with masking.
- **Pong and kong: a claim head on the same network** (`suitgrid` only, `claim_head=True`, +67k weights, 1.92M in
  all). Every pong/kong moment is one question about one tile: "pass, pong or kong?" (`ml/decisions.py`; choices
  34, 35, 36 after the 34 tiles). Kongs on my own turn are asked first, one tile at a time, then the discard. The
  tile and who gives it go straight into the claim head, so **the 49-line input grid didn't change**. Win (always)
  is still fixed. The claim head first copies a fixed rule (`tools/make_claim_clone.py`: discards
  stay exactly the parent's), then PPO trains discards and claims together. A network file without a claim head
  plays with a fixed rule, exactly as before.
- **Chow: a chow head next to the claim head** (`chow_head=True`, needs a claim head, +39k weights: 1.96M, or 1.99M
  with the critic). A chow is one more answer to the same question, so pong and chow of one tile are weighed against each
  other. Choices 37, 38, 39 = the offered tile is the lowest, middle, highest of the run. The head judges one run at a
  time, from what the body knows about its three tiles. Its score means "how much better than passing", so adding it
  changes no discard, pong or kong. It is trained like the claim head (`tools/make_claim_clone.py --chow`, then PPO on
  everything). A network file without a chow head never chows, unless the file says `chow_rule: balanced`: then
  `BalancedChowBot`'s rule decides whenever the network passes, at the table and in training.
- **"Greedy"** = picks the discard that keeps the hand closest to winning
  (lowest shanten), no lookahead, no defence, ignores tai.
- **Model:** start with a simple MLP (`DiscardNet`). Switch to a 1-D/2-D
  convolutional ResNet over the 4×9 suit layout only when training on real
  engine data and BC accuracy plateaus. Compare both on the same test split.
- **Convolutional model (`DiscardResNet`):** the 27 suited tiles become 3 rows of 9;
  a 1×3 window slides inside each row only (never 9m→1p) and is shared by all
  suits. Honours get a 1×1 kernel in their own branch (East and South are not
  neighbours). Table-wide lines (winds, wall, bonus, dealer) reach every tile
  through a flattened input, and each block adds a whole-hand summary.
- **No BatchNorm.** No network uses it, so behaviour is identical in training
  and play mode (RL-safe). If normalisation is ever needed, use LayerNorm.
- **Size limit:** the model must stay small for the web demo — a few million
  weights at most (tested: under 2 million).
- **Discard order: 12 more input lines, no GRU/transformer (2026-12-31).** From the 49 lines a network can't tell when a tile was
  thrown, so it was afraid of tiles that are completely safe. With `order=True` ("equalviews" only) it also sees, for each
  opponent: the tiles thrown since their hand last changed (they can't win on those), the last two tiles they threw from their
  hand, and how many tiles in a row they threw right after drawing them. That is about 85% of what the whole order can tell
  (measured, see PROGRESS.md). The new lines have weights of their own that start at 0. So a trained network can get
  them later (`train_ppo.py --order`): at first it plays exactly as before.
- **`SuitGridResNet` ("suitgrid", Winter Week 1):** the 34 tiles as a 4×9 grid
  (3 suits + honours padded to 9), 1×3 convolutions along each row, and a
  whole-table summary (squeeze-and-excitation) at the end of every block.
  128 channels × 6 blocks, 1.85M weights, no BatchNorm, dropout 0.1 while
  training. See PROGRESS.md for how it was found and checked.
- **`EqualViewsNet` ("equalviews", 2026-12-31):** the three suits are worth the same, and 1 to 9 is the same as 9 to 1, so every table can be
  shown in 48 equal ways ("views", `ml/views.py`). This network gives the same answer in all 48, because of how it is built: one set of weights
  for all suits, every filter is also used turned around, and the hand layer reads all suits and directions with the same weights. Same input grid,
  same heads (value, claim, chow), 0.84M weights instead of 1.92M. It starts by copying a trained `suitgrid`
  network: `tools/teach_views.py --new-network`. With `same_honours=True` the names of the winds, dragons and flowers don't matter
  either: 2,304 equal views. Train it with half the learning rate of `suitgrid`: `--lr 1.05e-4 --claim-lr 1.05e-4` with `--epochs 1`.
- **Comparing models:** same games, same test split, and two numbers — test
  accuracy and agreement with GreedyBot at the table. A bigger model is only kept
  if it clearly beats the simpler one on both. Always keep "save the best epoch".
- **Value head (critic), Winter Week 2:** every network can be built with
  `value_head=True`: a small extra head on the same body that guesses this seat's
  chips for the hand, in chips / 16 (`VALUE_SCALE`). Train it on a finished,
  frozen clone (`train_bc.py --init clone.pt --value-only`, on lots of hands);
  training both heads together from scratch (`--value-weight 0.5`) made the
  critic memorise and cost discard accuracy (see PROGRESS.md, Week 2).
  `model(state, mask)` still returns discard scores only, so bots don't change;
  RL calls `model.forward_with_value(state, mask)`. `load_model(path,
  value_head=True)` adds a fresh critic to an older discard-only checkpoint.
- **Evaluation = duplicate matches (Winter Week 2):** each deal (wall, dealer,
  round wind) is played 4 times with the tested bot in each seat and the
  baseline in the other three; score = its chips averaged over the 4 seats,
  with a 95% CI over deals. Deals start at wall number 5,000,000 (never a
  training or BC test hand). Dealer = deal % 4, round wind = (deal // 4) % 4.
  "Level with" a baseline means the CI includes 0.
  On the PC with the graphics card 10,000 deals take 1 to 2 minutes (margin about ±0.15). Use 100,000 for close
  calls (±0.05). To see which of two bots does better against the same players, use `--save-deals` and
  `tools/compare_matches.py`: it compares deal by deal, which is as precise as about 3 times as many deals.
- **No human game data.** All training data comes from bots.
- **Rules:** RULES.md is the rulebook (min 1 tai, max 5, payment table, draw at
  15 live tiles, no instant kong/animal payments).
- **Special hands follow the Seedly guide (Dec 2026):** RULES.md lists the hands and the few
  values where the team's own were kept (full flush stays 5, seven pairs stays out). Networks
  and data made before branch `seedly-hands` used the older scoring, so compare bots only when
  both are played with the same engine version.
- **A hand can end without a decision:** eight flowers, or seven robbing the eighth, ends it at
  once, even during the deal. Any loop over a `Game` must check `is_over()` before `to_act()`.
- **Hands:** played one after another with the dealer rule (dealer stays after a
  dealer win or a drawn hand with no kong; otherwise the deal passes; the round
  wind moves on after 4 dealers). Data therefore covers every seat and round wind.
- **GreedyBot details:**
  - Discard: lowest shanten; ties broken by most useful tiles (counting only
    copies the bot holds itself), then by lowest tile number. Fully predictable.
  - Win whenever allowed (at least 1 tai, bonus tiles count).
  - Pong/kong a discard only if the tile scores tai (dragon, own seat wind,
    prevailing wind) or it lowers shanten. Never chow.
  - Always declare own kongs (concealed, or adding to own pong).

- **Opponent bots (playstyles):** rule-based, never trained, only use `PlayerView`, never chow (except
  `balanced_chow`).
  - `balanced` / `hightai` (`PlanBot`): value of a plan = tai (max 5) − `step_cost` × steps away;
    `step_cost` 2.0 / 0.7. Discard, pong and kong all follow the best value. `hightai` passes on
    wins under 3 tai while more than 50 tiles are left.
  - `defensive`: GreedyBot until an opponent looks close to winning, then the safest tile
    (measured `RISK` table).
  - `balanced_discards`: balanced discards with GreedyBot's rules for everything else. The teacher for
    the balanced clone, because our networks also only decide discards.
  - `balanced_chow`: balanced, plus chows that make the hand worth at least 1.5 more: a full step closer without
    losing a tai. That is the chow rule the network starts from. Beats `balanced` by +0.33 ± 0.12 chips per hand (4,000
    practice deals), so it is our strongest rule-based bot.
  - Tune them on walls from 7,000,000, never on the evaluation walls (5,000,000 up).
- **Guests: made-up players (`bots/guest_bot.py`, 2026-12-31).** The number of a guest decides its style: fast or slow, careful or
  brave, a favourite kind of hand, chows, mistakes. `guests` (0 to 31) may sit at the training tables: `train_ppo.py --opponents guests`.
  `strangers` (three of 100 to 131, other ones in every deal) are only for matches: `evaluate.py --vs strangers`. **Never train with
  the strangers**, they show how a bot does against somebody it has never met. A bot that only met copies of itself can win against
  them and still be weak against everybody else, so a new bot counts as better only if it does well in both kinds of matches.

## Conventions

### Tile numbering (0–33)
| Range | Tiles |
|---|---|
| 0–8 | 1m–9m (characters) |
| 9–17 | 1p–9p (dots) |
| 18–26 | 1s–9s (bamboo) |
| 27–33 | E, S, W, N, Red, Green, White |

Bonus tiles (flowers, animals) are not among the 34; they're counted separately.

### Players are relative
Every per-player feature is ordered **me, next, opposite, previous** — never
by absolute seat. Seat 0 is East (dealer).

### Input grid: 49 lines × 34 tiles, or 61 lines with the order of the discards (built by `encode()` in `ml/encode.py`)
| Lines | Feature |
|---|---|
| 0–3 | My hand: have ≥1, ≥2, ≥3, 4 copies |
| 4–19 | Discards, 4 lines per player (me, next, opposite, previous) |
| 20–35 | Exposed melds, 4 lines per player |
| 36–39 | Copies visible anywhere (hand + all discards + melds) |
| 40 | Last tile discarded (one-hot) |
| 41 | My seat wind (one-hot; worked out from who the dealer is) |
| 42 | Prevailing wind (one-hot) |
| 43 | Tiles left in wall ÷ 148 (same value across the line) |
| 44–47 | Bonus tiles shown, one line per player: columns 0–11 = f1–f4, g1–g4, a1–a4 (1 = has it); columns 12–33 always 0 |
| 48 | Dealer: columns 0–3 = me, next, opposite, previous (1 = dealer); rest 0 |
| 49–60 | Only with `order=True`, 4 lines per opponent (next, opposite, previous): the tiles anyone threw since this player's hand last changed; the tile they threw when it changed (one-hot); the one from the time before (one-hot); how many tiles in a row they threw right after drawing them (columns 0–11 = at least 1–12) |

All other networks only look at lines 0–48, so old ones work as before.

**Never change the line order** once data has been collected — old data and
saved models depend on it. Add new features only at the end, and re-collect.

### Training data file (`greedy_games.pt`, saved with `torch.save`)
| Key | Shape | Notes |
|---|---|---|
| `game_id` | (N,) | used to split train/test by game |
| `states` | (N, 49, 34) float16 | the grid above |
| `masks` | (N, 34) bool | legal discards |
| `labels` | (N,) int 0–33 | tile the bot discarded |
| `seat`, `turn`, `won`, `points` | (N,) | extras for debugging / RL; ignored by BC. `points` = what that seat won or lost in the hand |

One row per discard, from all 4 bots, each from that bot's own point of view.

## Rules that must not be broken

- **No hidden information in the input.** Never encode opponents' hands or the
  wall order. The network must only see what that seat could see.
- **Split train/test by game, not by row.** Rows from the same game are
  near-duplicates; splitting by row inflates test accuracy.
- **Keep the input shape identical from BC to RL** so `bc_model.pt` loads into
  the RL network. Include features (e.g. discards) even if the greedy bot
  ignores them — RL needs them for defence.
- **Always apply the legal-move mask** before softmax/loss.
- **Engine correctness first.** Every rules change gets a test, especially win
  detection and tai counting.

## Files

| File | Purpose |
|---|---|
| `engine/tiles.py` | Tile numbers, names, the 148-tile set, `parse_tiles("123m E E f1")`. |
| `engine/scoring.py` | Win detection, every tai pattern, payments. |
| `engine/game.py` | One hand step by step (`Game`), and the dealer rule between hands (`TableState`). |
| `engine/shanten.py` | Shanten (tiles from ready), which tiles would lower it, and useful tiles. Works suit by suit and remembers its answers, so it is fast. |
| `engine/view.py` | `PlayerView`: what one seat may see. Bots and the network only get this. |
| `engine/test_*.py`, `bots/test_bots.py` | Tests. Run before every commit. |
| `bots/random_bot.py` | `RandomBot`: wins when it can, otherwise random legal moves. Lowest benchmark. |
| `bots/greedy_bot.py` | `GreedyBot`: the teacher, rules under "GreedyBot details" above. |
| `bots/plan_bot.py` | `BalancedBot` and `HighTaiBot`: weigh tai against speed. `BalancedChowBot` also chows. Tests in `bots/test_plan_bot.py`. |
| `bots/defensive_bot.py` | `DefensiveBot`: stops throwing risky tiles when someone looks close to winning. Tests in `bots/test_defensive_bot.py`. |
| `bots/guest_bot.py` | `GuestBot`: made-up players with their own styles, some for the training and some only for matches. Tests in `bots/test_guest_bot.py`. |
| `tools/play_bots.py` | Bots play each other; prints points per hand, wins, deal-ins, tai. |
| `tools/analyze_value.py` | How well a value head predicts chips, early/middle/late in the hand, with a 95% CI (whole hands re-drawn). |
| `tools/evaluate.py` | Duplicate evaluation: tested bot vs 3 baseline bots on the same deals, seats rotated. Chips per hand with a 95% CI. `--vs a,b,c` plays a mixed table, `--vs strangers` three made-up players. `net-rule:FILE` = that network with the fixed rules it started from, `net-nochow:FILE` = the same network without its chows. The networks run on the graphics card if there is one (`--device`). Tests in `tools/test_evaluate.py` and `ml/test_tables.py`. |
| `tools/compare_matches.py` | Two bots played the same deals against the same players (`evaluate.py --save-deals`): which one did better, deal by deal? |
| `tools/merge_data.py` | Combine data files (renumbers game_id so the split by game stays honest). |
| `tools/crosscheck_old_data.py` | One-off check that the engine (and shanten, with `--shanten`) matches the old Rust engine on its recorded games. |
| `ml/encode.py` | `encode(view)`: the 49 × 34 input grid and the legal-discard mask. With `order=True`: 61 lines. `encode_bytes(view)`: all 61 lines packed into 256 bytes, faster and without PyTorch. |
| `data/collect_data.py` | 4 copies of the teacher (`--teacher greedy` or `balanced_discards`) play hands with the real engine; every discard saved as a row. |
| `tools/make_balanced_clone.py` | Makes the clone of the balanced bot in one command: collect, train, critic, checks, matches. Skips finished steps when run again. |
| `ml/test_encode.py` | Checks every grid line, no hidden information, and that the data file loads in `train_bc.py`. |
| `ml/model.py` | The networks: `DiscardNet` ("mlp"), `DiscardResNet` ("resnet"), `SuitGridResNet` ("suitgrid") and `EqualViewsNet` ("equalviews"). `load_model(path)` loads any saved one. Training, bots and RL all import from here. |
| `ml/train_bc.py` | Behavioral cloning. Loads one or more data files (packed onto the GPU), splits by game or uses a separate `--test-data` file, trains `--model mlp/resnet/suitgrid`, saves the best model by test accuracy. Also `--seed` and `--shuffle-labels` (sanity check). Value head: `--value-weight` (both heads together) or `--init clone.pt --value-only` (frozen clone, critic only). |
| `ml/train_reinforce.py` | REINFORCE self-play. `--init bc_model.pt` starts from the clone, `--init scratch` from random weights. Writes a learning-curve file (`runs/NAME.jsonl`) and, with `--check-every`, plays duplicate deals during training. Tests in `ml/test_reinforce.py`. |
| `ml/train_ppo.py` | PPO self-play from the clone: same self-play as REINFORCE, but each batch is learned from in several passes, with the clip and a `--target-kl` brake. `--baseline critic` (GAE, `--gae-lambda`, default 0.95; 0.5 was used) or `deal`. `--normalize-advantage` and `--advantage-cap` scale the rewards (tried, no gain). `--short-numbers`: learn with 16-bit numbers in the body, so a round takes about half the time on a graphics card. `--skip-sure 0.99`: don't learn from answers where the network was more than 99% sure (more than half of them, with 1% of what there is to learn; only with `--kl-weight 0`). `--deals 512` with half as many rounds is faster than 256 deals. `--calm-network 0.97`: save the running average of the network as `NAME.pt` (the network itself is `NAME_last.pt`; `--calm-start` lets both go on in the next run). `--order`: the network and its critic also see when the tiles were thrown. `--order-lr`: a higher learning rate for the new weights that look at that. Also learns pongs and kongs if `--init` has a claim head, and chows if it has a chow head; otherwise the fixed rules in its file decide those (`--claim-lambda`, `--chow-lambda`, `--claim-lr`, `--only-claims`). Tests in `ml/test_ppo.py`. |
| `ml/critic.py` | The critic (also called the judge): how it scores the answers, and what it learns from. All its options are explained at the top: `--train-critic`, `--only-critic`, `--critic-results`, `--critic-lambda`, `--calm-critic`. It sees only what its seat sees. Tests in `ml/test_critic.py`. |
| `tools/compare_baselines.py` | Measures which way of scoring discards (same deal, critic with different GAE lambdas) gives a learning direction closest to the true one. `--claims`: the same for pongs and kongs, `--chows`: for chows. `--everything` with two critics: which one is the better judge? Trains nothing. |
| `tools/run_queue.py` | Runs a list of long jobs one after another, unattended: restarts crashed ones from their last save, stops unhealthy training runs. The queue file format is at the top of the script. Tests in `tools/test_run_queue.py`. |
| `ml/views.py` | The 2,304 equal ways to look at a table (48 for the suits, times 48 for winds, dragons and flowers): renames the tiles in a grid, and turns the scores back. `average_scores` = a network's average answer over several views. Tests in `ml/test_views.py`. |
| `tools/teach_views.py` | A network plays hands, its scores averaged over 8 views are the answers, and a network learns them: itself, or with `--new-network` a fresh "equalviews" network. `--same-honours`: from now on the winds, dragons and flowers have equal views too. Tests in `tools/test_teach_views.py`. |
| `tools/grow_network.py` | Gives a trained "equalviews" network (and its critic) more blocks. The new blocks do nothing at first, so it plays exactly as before, and the training goes on from there. Tests in `tools/test_grow_network.py`. |
| `ml/packed.py` | Packs the grid into 205 bytes (bits), or 256 with the order of the discards, so 100k+ hands fit on the GPU while training; unpacks it exactly. |
| `ml/tables.py` | Plays hundreds of hands side by side in worker processes, so that a network answers many questions in one go. Used by the matches and by self-play. No PyTorch in here or in what it imports: every worker would need about 0.5 GB more memory (and reserve 1.4 GB). Tests in `ml/test_tables.py`. |
| `tools/verify_bc.py` | Checks a clone's score is real: no test hands in training, baselines (random legal tile 10.0%, untrained 12.4%), 95% confidence interval. |
| `tools/analyze_bc.py` | Sorts a clone's disagreements with GreedyBot: same quality (tie-break only), fewer useful tiles, worse shanten. |
| `PROGRESS.md` | Dated log of what was done, results and decisions. Add to it after every step. |
| `bots/network_bot.py` | `NetworkBot`: a trained model chooses discards, pongs/kongs if it has a claim head (otherwise a fixed rule), and chows if it has a chow head (otherwise never). Always wins when allowed. Reports how often its discards match GreedyBot's. |
| `ml/decisions.py` | The questions a network is asked (which tile to throw, or "pass, pong, kong or chow?") and how its answer becomes a move. Used by self-play and by `NetworkBot`, so training and real play ask the same things. Tests in `ml/test_decisions.py` and, for chows, `ml/test_chow.py`. |
| `tools/make_claim_clone.py` | Gives a discard network a claim head that copies a fixed pong/kong rule: the start for PPO on claims. Chooses the parent, the rule and the GAE lambda for claims by measuring. `--chow`: the same for chows, from a network that has learned pongs and kongs. `--only-head`: for the training with the better judge, which gets ready by itself (`train_ppo.py --only-critic`), so nothing for the critic. Skips finished steps when run again. Tests in `tools/test_claims.py`. |
| `tools/analyze_claims.py` | What a network does with pongs and kongs (`--chows`: and chows) compared with the fixed rules, and whether each kind pays: every question is played out both ways on the same wall. |
| `ml/test_model.py` | Network masking, NetworkBot legality, and a tiny end-to-end training run. |
| `bc_model.pt` | Saved BC weights: `{"state_dict", "num_planes", "model_type", "dropout", "size", "value_head", "value_scale"}` (the last two only in Week 2+ files). Load with `ml.model.load_model`. Loaded by the RL stage. |

Layout (planned parts marked *):
```
engine/   tiles.py, game.py, scoring.py, shanten.py, view.py, test_*.py
bots/     random_bot.py, greedy_bot.py, plan_bot.py, defensive_bot.py, guest_bot.py, network_bot.py,
          test_bots.py, test_plan_bot.py, test_defensive_bot.py, test_guest_bot.py
data/     collect_data.py
ml/       encode.py, model.py, views.py, decisions.py, packed.py, tables.py, train_bc.py, train_reinforce.py, train_ppo.py,
          critic.py, test_encode.py, test_model.py, test_decisions.py, test_chow.py, test_tables.py, test_reinforce.py,
          test_ppo.py, test_critic.py, test_views.py
tools/    crosscheck_old_data.py, play_bots.py, merge_data.py, verify_bc.py, analyze_bc.py,
          evaluate.py, compare_matches.py, test_evaluate.py, analyze_value.py, compare_baselines.py, run_queue.py,
          make_balanced_clone.py, make_claim_clone.py, analyze_claims.py, test_claims.py, teach_views.py,
          test_teach_views.py, grow_network.py, test_grow_network.py
```

## Commands

```bash
pip install -r requirements.txt
python -m pytest engine bots ml tools -q        # all tests (about 2 minutes, longer while training runs)
python tools/play_bots.py --hands 1000 --bots greedy,greedy,random,random
python data/collect_data.py --games 5000 --out greedy_games.pt
python ml/train_bc.py greedy_games.pt --epochs 20 --model mlp      # or --model resnet
python tools/play_bots.py --hands 400 --bots greedy,greedy,greedy,net --model bc_model.pt
```

Week 1 recipe (the current `bc_model.pt`), on a PC with an NVIDIA GPU:
```bash
python data/collect_data.py --games 20000 --workers 14 --out datasets/greedy_20k.pt
python data/collect_data.py --games 5000 --workers 14 --first-game-id 1000000 --out datasets/greedy_test5k.pt
python ml/train_bc.py datasets/greedy_20k.pt --model suitgrid --dropout 0.1 --test-fraction 0.25 --out bc_model.pt
python tools/verify_bc.py --train datasets/greedy_20k.pt --test datasets/greedy_test5k.pt --models bc_model.pt
python tools/analyze_bc.py datasets/greedy_20k.pt bc_model.pt --test-fraction 0.25
```
Week 2 (value head + duplicate evaluation):
```bash
python ml/train_bc.py datasets/greedy_20k.pt --model suitgrid --dropout 0.1 --test-fraction 0.25 --out runs/suitgrid_nobn.pt
python ml/train_bc.py datasets/greedy_20k_part1.pt datasets/greedy_20k_part2.pt datasets/greedy_20k_part3.pt datasets/greedy_20k_part4.pt --test-data datasets/greedy_test5k.pt --init runs/suitgrid_nobn.pt --value-only --epochs 4 --out bc_model.pt
python tools/analyze_value.py datasets/greedy_test5k.pt bc_model.pt          # how good is the critic?
python tools/evaluate.py --bot net --model bc_model.pt --vs greedy --deals 10000 --workers 14
python tools/evaluate.py --bot greedy --vs greedy --deals 200     # sanity check: must print exactly +0.000
```
Week 3 (REINFORCE):
```bash
python ml/train_reinforce.py --init bc_model.pt --iterations 600 --temperature 5 --lr 2e-4 --workers 14 --check-every 150 --out runs/reinforce.pt      # about 1 hour
python ml/train_reinforce.py --init scratch --deals 64 --iterations 500 --workers 14 --check-every 100 --check-deals 1000 --out runs/scratch.pt       # about 25 minutes
python tools/evaluate.py --bot net --model runs/reinforce.pt --vs net:bc_model.pt --deals 10000 --workers 14      # one network against another
```
Week 3 (PPO):
```bash
python tools/compare_baselines.py --model bc_model.pt --workers 14      # which advantage is clearest? about 13 minutes
python ml/train_ppo.py --init bc_model.pt --baseline critic --gae-lambda 0.5 --iterations 300 --seed 0 --workers 14 --check-every 100 --out runs/ppo_s0.pt      # about 1 hour
python tools/evaluate.py --bot net --model runs/ppo_s0.pt --vs net:runs/rf_s0.pt --deals 10000 --workers 14      # PPO against REINFORCE
python ml/train_ppo.py --resume --init bc_model.pt --baseline critic --gae-lambda 0.5 --kl-weight 0.005 --iterations 600 --seed 0 --workers 14 --check-every 150 --out runs/ppo_kl005_s0.pt      # about 2 hours; the best setting so far
```
PPO training can be stopped at any time (power cut, closing the window): run the same command
again with `--resume` and it carries on from its last save (every 10 rounds).
Clone of the balanced bot (about 2 to 2.5 hours; run it again if it gets cut off):
```bash
python tools/make_balanced_clone.py --workers 14      # result: runs/balanced_clone/full/clone_with_critic.pt
```
PPO from the balanced-bot clone (about 70 minutes per seed):
```bash
python ml/train_ppo.py --resume --init runs/balanced_clone/clone_with_critic.pt --baseline critic --gae-lambda 0.5 --kl-weight 0.005 --iterations 300 --seed 0 --workers 14 --check-every 100 --check-vs balanced --out runs/bppo_s0.pt
python tools/evaluate.py --bot net --model runs/bppo_s0.pt --vs balanced --deals 10000 --workers 14
```
PPO round 2, carrying on from an earlier PPO bot with the critic it trained (about 65 minutes):
```bash
python ml/train_ppo.py --resume --init runs/bppo_s0.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/bppo_s0_resume.pt --baseline critic --gae-lambda 0.5 --kl-weight 0.005 --iterations 300 --seed 13 --workers 14 --check-every 100 --check-vs balanced --out runs/r2_selfplay_s0.pt
```
PPO round 3 with the tuned settings (about 55 minutes; the best bot so far):
```bash
python ml/train_ppo.py --resume --init runs/r2_selfplay_s0.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/r2_selfplay_s0_resume.pt --baseline critic --gae-lambda 0.5 --kl-weight 0 --temperature 8 --iterations 300 --seed 32 --workers 14 --check-every 100 --check-vs balanced --out runs/r3_s2.pt
```
Pong and kong (first the copy of a fixed rule, about 70 minutes; then PPO on discards and claims, about 80 minutes per seed).
If PPO uses another `--temperature` than 5, give the copy tool the same one:
```bash
python tools/make_claim_clone.py --parent runs/r2_selfplay_s0.pt --critic runs/balanced_clone/clone_with_critic.pt --out runs/claims --workers 14
python ml/train_ppo.py --resume --init runs/claims/clone.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/claims/critic_head.pt --baseline critic --gae-lambda 0.5 --kl-weight 0.005 --claim-lr 2e-4 --iterations 300 --seed 21 --workers 14 --check-every 100 --check-vs net:runs/claims/parent_rule.pt --out runs/claims_s0.pt
python tools/evaluate.py --bot net:runs/claims_s0.pt --vs net:runs/claims/parent.pt --deals 10000 --workers 14      # better than the bot it started from?
python tools/evaluate.py --bot net:runs/claims_s0.pt --vs net-rule:runs/claims_s0.pt --deals 10000 --workers 14      # what do its own pongs and kongs bring?
python tools/analyze_claims.py runs/claims_s0.pt --hands 10000 --workers 14      # which pongs and kongs does it take, and do they pay?
```
Move a trained network into the "equalviews" design (about 15 minutes), then train it on like any other network. `--critic-head` takes its critic along:
```bash
python tools/teach_views.py --new-network --init runs/claims2_3.pt --critic-head runs/claims2_3_resume.pt --out runs/equal_0.pt --hands 100000 --passes 10 --lr 0.001 --workers 14
python tools/evaluate.py --bot net:runs/equal_0.pt --vs net:runs/claims2_3.pt --deals 100000 --workers 14      # is the copy as strong?
python tools/teach_views.py --same-honours --init runs/equal_0.pt --critic-head runs/equal_0_resume.pt --out runs/equal_0h.pt --hands 40000 --passes 6 --workers 14      # winds, dragons and flowers too
```
Training with the better judge (the way since 2026-12-31). First only the judge learns, until it knows the bot (100 rounds, about 9 minutes). Then both learn, 100 rounds at a
time (about 10 minutes). `runs/long_1.pt` is the average over the last rounds, and `runs/long_1_last.pt` is the network itself. The next step goes on with both of them, and with the judge.
In every step the learning rate gets a little smaller (× 0.97) and the temperature a little higher (× 1.02):
```bash
python ml/train_ppo.py --resume --init runs/equal_ab.pt --critic runs/equal_ab.pt --baseline critic --kl-weight 0 --temperature 16 --short-numbers --deals 4096 --repeats 1 --train-critic 1 --critic-results --critic-lambda 0.8 --calm-critic 0.9 --only-critic --iterations 100 --seed 140 --workers 14 --out runs/long_judge.pt
python ml/train_ppo.py --resume --init runs/equal_ab.pt --critic runs/equal_ab.pt --critic-head runs/long_judge_resume.pt --baseline critic --gae-lambda 0.5 --claim-lambda 0.5 --kl-weight 0 --temperature 16 --short-numbers --skip-sure 0.99 --epochs 1 --lr 1.05e-4 --claim-lr 1.05e-4 --deals 4096 --repeats 1 --train-critic 0.5 --critic-results --critic-lambda 0.8 --calm-critic 0.9 --calm-network 0.97 --iterations 100 --seed 110 --workers 14 --check-every 100 --check-deals 4000 --check-vs net:runs/equal_ab.pt --out runs/long_1.pt
python ml/train_ppo.py --resume --init runs/long_1_last.pt --calm-start runs/long_1.pt --critic runs/equal_ab.pt --critic-head runs/long_1_resume.pt --baseline critic --gae-lambda 0.5 --claim-lambda 0.5 --kl-weight 0 --temperature 16.3 --short-numbers --skip-sure 0.99 --epochs 1 --lr 1.02e-4 --claim-lr 1.02e-4 --deals 4096 --repeats 1 --train-critic 0.5 --critic-results --critic-lambda 0.8 --calm-critic 0.9 --calm-network 0.97 --iterations 100 --seed 111 --workers 14 --check-every 100 --check-deals 4000 --check-vs net:runs/long_1.pt --out runs/long_2.pt
```
Show a trained "equalviews" network when each tile was thrown (`--order`). It plays exactly as before at first. First the judge finds out what the new lines are good for (30 rounds),
then both learn. The next steps go on as above: the order stays on, because it is saved with the network.
```bash
python ml/train_ppo.py --resume --init runs/long_9_last.pt --critic-head runs/long_9_resume.pt --temperature 19.1 --train-critic 1 --only-critic --order --order-lr 0.0004 --iterations 30 --critic runs/equal_ab.pt --baseline critic --kl-weight 0 --short-numbers --deals 4096 --repeats 1 --workers 14 --critic-results --critic-lambda 0.8 --calm-critic 0.9 --seed 147 --out runs/eyes_judge.pt
python ml/train_ppo.py --resume --init runs/long_9_last.pt --calm-start runs/long_9.pt --critic-head runs/eyes_judge_resume.pt --gae-lambda 0.5 --claim-lambda 0.5 --temperature 19.1 --skip-sure 0.99 --epochs 1 --lr 7.98e-05 --claim-lr 7.98e-05 --order --order-lr 0.0004 --train-critic 0.5 --calm-network 0.97 --iterations 50 --critic runs/equal_ab.pt --baseline critic --kl-weight 0 --short-numbers --deals 4096 --repeats 1 --workers 14 --critic-results --critic-lambda 0.8 --calm-critic 0.9 --seed 141 --out runs/eyes_1.pt
```
A bigger network from a trained one (from 6 to 10 blocks: 0.84M weights become 1.09M). Then train it like any other network of the last recipe, with
`--critic runs/big_0.pt --critic-head runs/big_0_resume.pt`, because its critic grows too:
```bash
python tools/grow_network.py --start runs/long_18 --blocks 10 --out runs/big_0
```
Chow (the same steps, starting from the best network that has learned pongs and kongs):
```bash
python tools/make_claim_clone.py --chow --parent runs/claims_s0.pt runs/claims_s1.pt runs/claims_s2.pt --critic runs/balanced_clone/clone_with_critic.pt --out runs/chow --workers 14
python ml/train_ppo.py --resume --init runs/chow/clone.pt --critic runs/balanced_clone/clone_with_critic.pt --critic-head runs/chow/critic_head.pt --baseline critic --gae-lambda 0.5 --kl-weight 0.005 --claim-lr 2e-4 --short-numbers --iterations 300 --seed 31 --workers 14 --check-every 100 --check-vs net:runs/chow/parent_rule.pt --out runs/chow_s0.pt
python tools/evaluate.py --bot net:runs/chow_s0.pt --vs net:runs/chow/parent.pt --deals 10000 --workers 14      # better than the bot it started from?
python tools/evaluate.py --bot net:runs/chow_s0.pt --vs net-nochow:runs/chow_s0.pt --deals 10000 --workers 14      # what do its chows bring?
python tools/analyze_claims.py runs/chow_s0.pt --chows --hands 5000 --workers 14      # which chows does it take, and do they pay?
```
Many long runs in a row, unattended (the queue file format is explained at the top of the script):
```bash
python tools/run_queue.py runs/queue.jsonl      # what it is doing now: runs/queue_status.txt; everything it did: runs/queue.log
```
Opponent bots:
```bash
python tools/evaluate.py --bot balanced --vs greedy --deals 10000 --workers 14      # also: hightai, defensive
python tools/evaluate.py --bot net --model runs/ppo_s0.pt --vs balanced --deals 3000 --workers 14
python tools/evaluate.py --bot net --model runs/ppo_s0.pt --vs balanced,hightai,defensive --deals 3000 --workers 14      # mixed table
python tools/evaluate.py --bot net:runs/long_3.pt --vs strangers --deals 20000 --workers 14      # made-up players it has never met
python tools/evaluate.py --bot net:runs/a.pt --vs strangers --deals 20000 --workers 14 --save-deals runs/a_strangers.json      # the same for bot b, then:
python tools/compare_matches.py runs/a_strangers.json runs/b_strangers.json      # which of the two does better against strangers?
```
Don't edit the training or evaluation scripts while a run is going: the checks start new
processes, which would load the edited code.

`--workers` = CPU cores to use. `--first-game-id` gives a file its own range of
hand numbers (and so different walls); use it for every extra file so files can
be trained on together (`train_bc.py a.pt b.pt --test-data test.pt`).

GPU setup (Windows, RTX 50-series): the normal `pip install torch` is CPU-only.
Make a venv and install the CUDA build:
```bash
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install numpy pytest
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Data size: about 3.4 KB per discard and about 42 discards per hand, so 5,000 hands ≈ 725 MB
(about 10 minutes to collect on one core). 20,000 hands with `--workers 14`
take about 4 minutes and make a 2.9 GB file (850,343 discards). While training,
`ml/packed.py` shrinks each grid to 205 bytes, so 100,000 hands use about 1 GB of GPU memory.

## Glossary

- **BC (behavioral cloning):** supervised learning that copies a teacher's moves.
- **Supervised learning:** every example comes with the correct answer (label).
- **RL / PPO:** learning from rewards (chips) instead of answers; PPO is the algorithm.
- **Agent / environment:** the network / the engine plus the other three players.
- **State / observation:** the full game vs. what one seat can see (the 49×34 grid).
- **Equal views:** ways to look at a table that change nothing but the names: other names for the suits, winds or dragons, or 9 to 1 instead of 1 to 9.
- **Mask:** marks legal actions; illegal ones get probability 0.
- **Adam:** the optimizer that adjusts weights; `lr` is its step size.
- **Shanten:** number of tiles away from a ready hand.
- **Duplicate evaluation:** replay the same walls with rotated seats to cancel out luck.
- **95% confidence interval (CI):** the range the true average very likely lies in. If it includes 0, the two bots can't be told apart yet.
- **REINFORCE:** the simplest RL algorithm: make discards from better-than-expected hands more likely, the others less likely.
- **PPO (proximal policy optimization):** REINFORCE that learns from each batch several times. It stops rewarding a change once a discard's probability has moved more than 20% (the *clip*), because the old hands no longer describe the new network well.
- **GAE (generalized advantage estimation):** scores a discard by how the critic's guess changed right after it, plus a shrinking share (lambda) of later changes. Lambda 1 = final chips minus the guess; lower lambda = calmer, but leans on the critic.
- **Entropy:** how unsure the network is. 0 = always the same tile. An entropy bonus rewards staying unsure, so it keeps trying things.
- **Temperature:** divides the scores before picking a tile; above 1 = more random choices during training.
- **Claim:** taking a tile someone else threw (pong, kong, chow or win). In the code "claims" means the pong/kong decisions, kongs on my own turn included. Chows have their own word: "chows".
- **Head:** a small last part of the network that turns what the shared body knows into one kind of answer. Ours has up to four: discard head, claim head (pass, pong, kong), chow head (three possible runs) and value head (the critic).
- **Actor / critic:** the discard head (picks moves) / the value head (guesses how many chips the hand will bring). RL uses the critic's guess as a baseline: a move is good if things went better than the critic expected.
- **Judge:** another word for the critic, used in PROGRESS.md since 2026-12-31: it judges the moves of the training. It is never used when the bot plays a match.
- **Running average (of a network):** a second set of weights that moves a small step towards the training network after every round. The random parts of the last rounds cancel out in it.
- **Explained variance:** how much of the spread in results the critic predicts. 0% = no better than always guessing the average; 100% = perfect.
