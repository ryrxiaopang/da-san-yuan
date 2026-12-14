"""
The neural networks. Kept in one place so training, the bots and (later) RL all
build exactly the same network.

Every network has a discard head (the "actor" or "policy": one score per tile).
Built with value_head=True it also has a value head (the "critic"): one number
that guesses how many chips this seat will win or lose in the hand, from what it
can see right now. Both heads share the same body, so what the body learns for
one helps the other. RL (PPO, REINFORCE with a baseline) needs both.

    logits = model(state, mask)                          # discard scores only
    logits, value = model.forward_with_value(state, mask)  # both heads

The value is in chips / VALUE_SCALE (so typical values are between -1 and +1);
multiply by VALUE_SCALE to get chips.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_TILE_TYPES = 34
VALUE_SCALE = 16.0      # value head predicts chips / 16 (chips per hand: std about 14, range -64..+96)


def _value_head(width, hidden):
    """The critic: a small network that turns the body's summary into one number."""
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def _value(head, summary):
    """[batch, width] -> [batch] value, or an error if the network was built without a critic."""
    if head is None:
        raise ValueError("this network has no value head (build it with value_head=True)")
    return head(summary).squeeze(1)


class DiscardNet(nn.Module):
    """
    A simple MLP ("multi-layer perceptron": layers of numbers connected to each other).

    Input:  game state [batch, P, 34]   (P = 49 lines, see ml/encode.py)
    Output: one score ("logit") per tile type [batch, 34]; higher = more likely to discard
    """

    def __init__(self, num_planes, value_head=False):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),                                   # 49 x 34 grid -> one row of 1,666 numbers
            nn.Linear(num_planes * NUM_TILE_TYPES, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, NUM_TILE_TYPES),
        )
        self.value_head = _value_head(256, 64) if value_head else None

    def forward(self, state, legal_mask):
        return self.forward_with_value(state, legal_mask, want_value=False)[0]

    def forward_with_value(self, state, legal_mask, want_value=True):
        body = self.layers[:-1](state)                      # everything but the last layer: [batch, 256]
        logits = self.layers[-1](body)
        value = _value(self.value_head, body) if want_value else None
        # Action masking: tiles you can't discard get probability ~0.
        return logits.masked_fill(~legal_mask, -1e9), value


# --------------------------------------------------------------------------
# Convolutional model
# --------------------------------------------------------------------------
class _ResBlock(nn.Module):
    """
    One residual block. Suited tiles: a window of 3 neighbouring tiles slides along each
    suit (shared by all three suits). Honours: each tile on its own (they can't form runs).
    A summary of the whole hand is added to every tile first, so suits can "talk".
    The block's result is ADDED to its input (that's what makes it "residual").
    """

    def __init__(self, channels):
        super().__init__()
        self.summary = nn.Linear(channels, channels)
        self.suit_conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.suit_conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.honour_conv1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.honour_conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, suits, honours):
        # suits: [batch * 3, channels, 9]    honours: [batch, channels, 7]
        batch, channels = honours.shape[0], honours.shape[1]
        everything = torch.cat([suits.reshape(batch, 3, channels, 9).permute(0, 2, 1, 3).reshape(batch, channels, 27),
                                honours], dim=2)
        summary = self.relu(self.summary(everything.mean(dim=2)))          # [batch, channels]

        s = suits + summary.repeat_interleave(3, dim=0)[:, :, None]
        s = self.suit_conv2(self.relu(self.suit_conv1(s)))
        h = honours + summary[:, :, None]
        h = self.honour_conv2(self.relu(self.honour_conv1(h)))
        return self.relu(suits + s), self.relu(honours + h)


class DiscardResNet(nn.Module):
    """
    Convolutional ResNet over the suit layout.

    Input:  game state [batch, P, 34]   (same grid as DiscardNet)
    Output: one score per tile type [batch, 34], illegal tiles masked
    """

    def __init__(self, num_planes, channels=64, num_blocks=6, value_head=False):
        super().__init__()
        self.channels = channels
        self.suit_in = nn.Conv1d(num_planes, channels, kernel_size=3, padding=1)
        self.honour_in = nn.Conv1d(num_planes, channels, kernel_size=1)
        # The whole grid, flattened, gives every tile the table-wide information
        # (winds, wall, bonus tiles, dealer), which isn't laid out tile by tile.
        self.table_in = nn.Linear(num_planes * NUM_TILE_TYPES, channels)
        self.blocks = nn.ModuleList([_ResBlock(channels) for _ in range(num_blocks)])
        self.suit_out = nn.Conv1d(channels, 1, kernel_size=1)
        self.honour_out = nn.Conv1d(channels, 1, kernel_size=1)
        self.relu = nn.ReLU()
        self.value_head = _value_head(channels, 64) if value_head else None

    def forward(self, state, legal_mask):
        return self.forward_with_value(state, legal_mask, want_value=False)[0]

    def forward_with_value(self, state, legal_mask, want_value=True):
        batch, planes = state.shape[0], state.shape[1]
        # [batch, P, 27] -> three suits of 9, stacked as separate rows: [batch * 3, P, 9]
        suits = state[:, :, :27].reshape(batch, planes, 3, 9).permute(0, 2, 1, 3).reshape(batch * 3, planes, 9)
        honours = state[:, :, 27:34]
        table = self.relu(self.table_in(state.flatten(1)))                  # [batch, channels]

        s = self.relu(self.suit_in(suits) + table.repeat_interleave(3, dim=0)[:, :, None])
        h = self.relu(self.honour_in(honours) + table[:, :, None])
        for block in self.blocks:
            s, h = block(s, h)

        suit_logits = self.suit_out(s).reshape(batch, 27)                   # back to 1m..9s order
        honour_logits = self.honour_out(h).reshape(batch, 7)
        logits = torch.cat([suit_logits, honour_logits], dim=1)
        value = None
        if want_value:
            # Average every feature over all 34 tiles: a summary of the whole table.
            suit_sum = s.reshape(batch, 3, self.channels, 9).sum(dim=(1, 3))
            summary = (suit_sum + h.sum(dim=2)) / NUM_TILE_TYPES             # [batch, channels]
            value = _value(self.value_head, summary)
        return logits.masked_fill(~legal_mask, -1e9), value


# --------------------------------------------------------------------------
# Suit-grid ResNet with a table summary in every block (Winter Week 1)
# --------------------------------------------------------------------------
def to_suit_grid(state):
    """[batch, P, 34] -> [batch, P, 4, 9]: one row per suit, numbers 1-9 across.
    Row 0 = characters, 1 = dots, 2 = bamboo, 3 = the 7 honours plus 2 empty
    spots. A 1x3 filter sliding along a row sees runs like 3-4-5 of one suit,
    and never mixes the end of one suit with the start of the next."""
    padded = F.pad(state, (0, 2))                  # 34 -> 36 columns, last 2 are 0
    return padded.view(state.shape[0], state.shape[1], 4, 9)


def from_suit_grid(grid):
    """[batch, C, 4, 9] -> [batch, C, 34]: undo to_suit_grid (drop the padding)."""
    return grid.flatten(2)[:, :, :NUM_TILE_TYPES]


class TableSummary(nn.Module):
    """"Squeeze and excitation": average each feature map over all 36 tile spots,
    pass that summary through a tiny network, and use the result to turn each
    feature map up or down everywhere. It tells every tile's column what is
    going on in the other suits (e.g. "this hand already has its pair").
    Without it this network copied GreedyBot 88.9% of the time; with it, 99.6%."""

    def __init__(self, channels, squeeze=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // squeeze)
        self.fc2 = nn.Linear(channels // squeeze, channels)

    def forward(self, x):
        summary = x.mean(dim=(2, 3))                                   # [batch, channels]
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(summary))))
        return x * scale[:, :, None, None]


class _GridBlock(nn.Module):
    """Two 1x3 convolutions, a table summary, and a skip connection.
    No BatchNorm (team rule): the network behaves the same in training and play."""

    def __init__(self, channels, dropout, table_summary):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1))
        self.conv2 = nn.Conv2d(channels, channels, (1, 3), padding=(0, 1))
        self.drop = nn.Dropout2d(dropout)          # drops whole feature maps while training
        self.summary = TableSummary(channels) if table_summary else None

    def forward(self, x):
        out = self.drop(F.relu(self.conv1(x)))
        out = self.conv2(out)
        if self.summary is not None:
            out = self.summary(out)
        return F.relu(out + x)


class SuitGridResNet(nn.Module):
    """
    Convolutional ResNet over the 4 x 9 suit grid ("suitgrid").

    1. A 1x3 convolution turns the P input lines into `channels` feature maps.
    2. `blocks` residual blocks refine them; each ends with a whole-table summary.
    3. A 1x1 convolution gives one score per tile, plus a small fully connected
       layer that sees every column at once.

    dropout: chance each feature map is zeroed while training (0.1 worked best).
    """

    def __init__(self, num_planes, dropout=0.0, channels=128, blocks=6, table_summary=True,
                 value_head=False):
        super().__init__()
        self.stem = nn.Conv2d(num_planes, channels, (1, 3), padding=(0, 1))
        self.blocks = nn.Sequential(*[_GridBlock(channels, dropout, table_summary)
                                      for _ in range(blocks)])
        self.tile_head = nn.Conv2d(channels, 1, 1)
        self.global_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4 * 9, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_TILE_TYPES),
        )
        self.value_head = _value_head(channels, 256) if value_head else None

    def forward(self, state, legal_mask):
        return self.forward_with_value(state, legal_mask, want_value=False)[0]

    def forward_with_value(self, state, legal_mask, want_value=True):
        x = self.blocks(F.relu(self.stem(to_suit_grid(state))))
        per_tile = from_suit_grid(self.tile_head(x)).squeeze(1)    # [batch, 34]
        logits = per_tile + self.global_head(x)
        # Value: average each feature map over the 34 real tile spots (a summary
        # of the whole table), then the small critic network.
        value = _value(self.value_head, from_suit_grid(x).mean(dim=2)) if want_value else None
        return logits.masked_fill(~legal_mask, -1e9), value


MODELS = {"mlp": DiscardNet, "resnet": DiscardResNet, "suitgrid": SuitGridResNet}


def build_model(model_type, num_planes, dropout=0.0, value_head=False, **size):
    """Make a network by name: "mlp" (DiscardNet), "resnet" (DiscardResNet) or
    "suitgrid" (SuitGridResNet). dropout and size (channels=, blocks=,
    table_summary=) only apply to "suitgrid". value_head=True adds the critic."""
    if model_type == "suitgrid":
        return SuitGridResNet(num_planes, dropout=dropout, value_head=value_head, **size)
    return MODELS[model_type](num_planes, value_head=value_head)


def load_model(path, device="cpu", value_head=None):
    """Load a checkpoint saved by ml/train_bc.py, ready to play (eval mode).
    Older checkpoints don't say which network they are; those are all the MLP.

    value_head: None = build it exactly as saved. True = make sure it has a
    critic: if the checkpoint has none (an older discard-only clone), a fresh,
    untrained value head is added and the rest is loaded as usual (for RL)."""
    checkpoint = torch.load(path, map_location=device)
    saved_value = checkpoint.get("value_head", False)
    want_value = saved_value if value_head is None else value_head
    model = build_model(checkpoint.get("model_type", "mlp"), checkpoint["num_planes"],
                        checkpoint.get("dropout", 0.0), value_head=want_value,
                        **checkpoint.get("size", {}))
    state = checkpoint["state_dict"]
    if not want_value:                                   # drop a saved critic we were asked to leave out
        state = {k: v for k, v in state.items() if not k.startswith("value_head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"checkpoint has weights this network doesn't: {unexpected}"
    assert all(k.startswith("value_head.") for k in missing), f"weights missing from checkpoint: {missing}"
    return model.to(device).eval()
