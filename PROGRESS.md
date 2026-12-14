# Progress log

A dated record of what was done, what came out of it, and why decisions were
made. Newest entries go at the top of each section. Plan and conventions live in
[CLAUDE.md](CLAUDE.md); this file is the history.

## Tasks by week

### Winter Week 1 (from 2026-12-14): more data, retrain the discard clone locally

| Task | Status |
|---|---|
| Train on the local GPU (RTX 5070) instead of Colab | Done: CUDA PyTorch in the repo's `.venv` |
| Collect 15,000+ GreedyBot hands | Done: 20,000 hands, 850,343 discards |
| Retrain the ResNet clone with dropout, report held-out agreement | Done: suitgrid 99.23%, team ResNet 98.43% on 5,000 fresh hands (see below) |
| Explore one RL algorithm besides PPO (mentor feedback) | Suggested REINFORCE first, DQN as a contrast; not started |
| Reach 95% held-out agreement | Done: both models pass it when trained on 15,000 hands on the GPU |
| Save the work on a branch + PR, update docs for teammates | Done: branch `week1-clone` |

## Log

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
