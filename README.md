# Singapore Mahjong RL

A bot that learns Singapore mahjong: first by copying a rule-based greedy bot (behavioural cloning), then by improving through self-play reinforcement learning.

- **The plan, decisions and conventions:** [CLAUDE.md](CLAUDE.md)
- **The rules the engine follows:** [RULES.md](RULES.md)
- **The previous Rust-based version** is on the `old` branch.

## Setup

```bash
pip install -r requirements.txt
python -m pytest engine bots ml tools -q   # should print "313 passed" (without an NVIDIA card "312 passed, 1 skipped")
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
| 4. Behavioural cloning | Copies GreedyBot on 98.4% (ResNet) / 99.2% (suitgrid) of discards in fresh hands |
| 5. Reinforcement learning | REINFORCE (`ml/train_reinforce.py`) and PPO (`ml/train_ppo.py`) from the clone both beat GreedyBot: PPO +0.152 to +0.159 chips per hand over 3 seeds, REINFORCE +0.120 to +0.148, level with each other; PPO with a weaker pull to the clone +0.386 to +0.474, and it beats the first PPO bots. **PPO from a clone of the balanced bot beats the balanced bot by +0.43 to +0.47 and GreedyBot by +1.27 to +1.35** (3 seeds). 300 more rounds of self-play: +0.69 vs the balanced bot (1 seed). 300 more with tuned settings: another +0.12 to +0.16 against that bot (3 seeds). **The network now also decides pongs and kongs** (`ml/decisions.py`): another +0.16 to +0.18 against its start, and +1.24 to +1.27 against the balanced bot (3 seeds). Next step: chows |
| 6. Evaluation | Duplicate matches built (`tools/evaluate.py`); both clones level with GreedyBot over 10,000 deals |
| 7. Explaining discards | `tools/explain_discards.py` gives every possible discard a value in chips, with a margin of error and the reason, by playing the hand out many times with imagined hidden tiles. Checked on 2,000 positions with two bots: the gaps between discards have the right size, and the values are right on average |
