# Singapore Mahjong RL

A bot that learns Singapore mahjong: first by copying a rule-based greedy bot (behavioural cloning), then by improving through self-play reinforcement learning.

- **The plan, decisions and conventions:** [CLAUDE.md](CLAUDE.md)
- **The rules the engine follows:** [RULES.md](RULES.md)
- **The previous Rust-based version** is on the `old` branch.

## Setup

```bash
pip install -r requirements.txt
python -m pytest engine bots ml tools -q   # should print "250 passed, 1 skipped", or "251 passed" with an NVIDIA graphics card
```

To train on an NVIDIA GPU, install the CUDA build of PyTorch (see "GPU setup"
in [CLAUDE.md](CLAUDE.md)). What has been done so far, with results and the
reasons for each decision, is in [PROGRESS.md](PROGRESS.md).

**Working together:** never commit to `main`. Make a branch from the latest
`main`, push it, and open a pull request.

## Try the engine

```python
from engine.game import Game, WIN
import random

game = Game(dealer=0, prevailing=0, seed=1)
rng = random.Random(1)
while not game.is_over():
    seat = game.to_act()
    options = game.legal_actions(seat)
    game.apply(seat, WIN if WIN in options else rng.choice(options))
print(game.result)
```

## Watch the training

Double-click `live_view.bat` (or run `python tools/live_view.py`) and a page opens at http://localhost:8123. It shows
charts of how the bot learns, and a mahjong table where its newest save plays practice hands: every step, and how strongly
it favoured each tile. It only reads the training files, so it can stay open while training runs.

## Progress

| Stage | Status |
|---|---|
| 1. Game engine | Built and tested; special hands follow the [Seedly guide](https://blog.seedly.sg/mahjong-probability-guide-singapore/) (see RULES.md) |
| 2. Rule-based bots | Built and tested. GreedyBot (fast), plus three other playstyles: balanced (strongest so far, +0.986 chips per hand vs GreedyBot), high tai and defensive |
| 3. Data collection | Built and tested |
| 4. Behavioural cloning | Copies GreedyBot on 98.4% (ResNet) / 99.2% (suitgrid) of discards in fresh hands |
| 5. Reinforcement learning | REINFORCE (`ml/train_reinforce.py`) and PPO (`ml/train_ppo.py`) from the clone both beat GreedyBot: PPO +0.152 to +0.159 chips per hand over 3 seeds, REINFORCE +0.120 to +0.148, level with each other; PPO with a weaker pull to the clone +0.386 to +0.474, and it beats the first PPO bots. **PPO from a clone of the balanced bot beats the balanced bot by +0.43 to +0.47 and GreedyBot by +1.27 to +1.35** (3 seeds). 300 more rounds of self-play: +0.69 vs the balanced bot (1 seed). 300 more with tuned settings: another +0.12 to +0.16 against that bot (3 seeds), the best so far. Next steps: the network also decides pongs and kongs, then chows (`ml/decisions.py`, code ready for both, training to come) |
| 6. Evaluation | Duplicate matches built (`tools/evaluate.py`); both clones level with GreedyBot over 10,000 deals |
