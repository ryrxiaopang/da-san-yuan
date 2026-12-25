# Singapore Mahjong RL

A bot that learns Singapore mahjong: first by copying a rule-based greedy bot (behavioural cloning), then by improving through self-play reinforcement learning.

- **The plan, decisions and conventions:** [CLAUDE.md](CLAUDE.md)
- **The rules the engine follows:** [RULES.md](RULES.md)
- **The previous Rust-based version** is on the `old` branch.

## Setup

```bash
pip install -r requirements.txt
python -m pytest engine bots ml tools -q   # should print "133 passed"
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

## Progress

| Stage | Status |
|---|---|
| 1. Game engine | Built and tested; special hands follow the [Seedly guide](https://blog.seedly.sg/mahjong-probability-guide-singapore/) (see RULES.md) |
| 2. Rule-based bots | Built and tested. GreedyBot (fast), plus three other playstyles: balanced (strongest so far, +0.986 chips per hand vs GreedyBot), high tai and defensive |
| 3. Data collection | Built and tested |
| 4. Behavioural cloning | Copies GreedyBot on 98.4% (ResNet) / 99.2% (suitgrid) of discards in fresh hands. A newer clone copies the stronger balanced bot on 98.3% and scores +0.628 chips per hand vs GreedyBot |
| 5. Reinforcement learning | REINFORCE (`ml/train_reinforce.py`) and PPO (`ml/train_ppo.py`) from the clone both beat GreedyBot: PPO +0.152 to +0.159 chips per hand over 3 seeds, REINFORCE +0.120 to +0.148; level with each other head to head. The PPO bot still loses to the balanced bot (−1.108) |
| 6. Evaluation | Duplicate matches built (`tools/evaluate.py`); both clones level with GreedyBot over 10,000 deals |
