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

Built with claim_head=True ("suitgrid" only) it can also answer "here is a tile: pass, pong or
kong?". That puts 3 more scores behind the 34 discard scores (ml/decisions.py explains the questions):

    scores = model.all_scores(state, allowed, tile, giver)     # [batch, 37]: 34 tiles, pass, pong, kong

With chow_head=True as well, the answers can also be a chow, in 3 ways: [batch, 40].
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


def _claim_head(width, hidden=128):
    """Pass, pong or kong: a small network that turns what the body knows into those 3 scores."""
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 3))


def _chow_head(width, hidden=48):
    """One run in, one score out: how much better than passing is this chow? Two layers copied the chow rule
    clearly better than one, and more than 48 numbers per layer didn't help (PROGRESS.md, 2026-12-28)."""
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))


def _about(columns, tile):
    """What the body knows about one tile. columns: [batch, channels, 34], tile: [batch] -> [batch, channels].
    A tile number outside 0-33 (from a run that doesn't exist, like 9-10-11) gives some other tile: that
    answer is masked anyway."""
    tile = tile.clamp(0, NUM_TILE_TYPES - 1)
    return columns.gather(2, tile[:, None, None].expand(-1, columns.shape[1], 1)).squeeze(2)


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

    claim_head=True adds a third head, for pong and kong. It looks at four things: what the body
    knows about the tile on offer (that tile's column), the average over the whole table, the
    discard head's own summary of the hand (256 numbers), and who the tile comes from.

    chow_head=True (only together with claim_head) adds a fourth head, for chows. It judges one run at a time,
    so all 3 possible runs share the same weights. It looks at what the body knows about the three tiles of the
    run, the average over the whole table, and the summary of the hand. Its score says how much better than
    passing that chow is. So 0 means "just as good as passing", and adding this head changes nothing about
    the pongs, kongs and discards.
    """

    def __init__(self, num_planes, dropout=0.0, channels=128, blocks=6, table_summary=True,
                 value_head=False, claim_head=False, chow_head=False):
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
        if chow_head and not claim_head:
            raise ValueError("a chow head needs a claim head next to it: it scores a chow against passing")
        self.claim_head = _claim_head(channels + channels + 256 + 4) if claim_head else None
        self.chow_head = _chow_head(3 * channels + channels + 256) if chow_head else None

    # The type of number the body calculates with. None = the normal 32-bit numbers. With --short-numbers, ml/train_ppo.py
    # switches to 16-bit numbers while it plays and learns, because a graphics card is much faster with those.
    body_type = None

    def body(self, state):
        """What the network knows about the table: [batch, channels, 4, 9]. The heads get normal numbers again."""
        grid = to_suit_grid(state)
        with torch.autocast(grid.device.type, self.body_type, enabled=self.body_type is not None):
            x = self.blocks(F.relu(self.stem(grid)))
        return x.float()

    def forward(self, state, legal_mask):
        return self.forward_with_value(state, legal_mask, want_value=False)[0]

    def all_scores(self, state, allowed, tile, giver):
        """Scores for the choices of ml/decisions.py: 34 tiles to throw, then pass, pong, kong, and with a
        chow head the 3 chows. allowed: [batch, 37] or, to ask about chows as well, [batch, 40] True/False,
        the rest gets probability ~0.
        tile, giver: [batch] the tile on offer and who offers it (not used when a tile must be thrown)."""
        if self.claim_head is None:
            raise ValueError("this network has no claim head (build it with claim_head=True)")
        x = self.body(state)
        hand = self.global_head[:-1](x)                             # the discard head's summary: [batch, 256]
        discards = from_suit_grid(self.tile_head(x)).squeeze(1) + self.global_head[-1](hand)
        columns = from_suit_grid(x)                                 # [batch, channels, 34]
        table = columns.mean(dim=2)
        who = F.one_hot(giver, 4).to(x.dtype)
        claims = self.claim_head(torch.cat([_about(columns, tile), table, hand, who], dim=1))
        scores = [discards, claims]
        if allowed.shape[1] > NUM_TILE_TYPES + 3:                   # chows may be asked too
            if self.chow_head is None:
                raise ValueError("this network has no chow head (build it with chow_head=True)")
            passing = claims[:, :1]
            for low in (tile, tile - 1, tile - 2):                  # the lowest tile of each run I could make
                run = [_about(columns, low), _about(columns, low + 1), _about(columns, low + 2)]
                scores.append(passing + self.chow_head(torch.cat([*run, table, hand], dim=1)))
        return torch.cat(scores, dim=1).masked_fill(~allowed, -1e9)

    def forward_with_value(self, state, legal_mask, want_value=True):
        x = self.body(state)
        per_tile = from_suit_grid(self.tile_head(x)).squeeze(1)    # [batch, 34]
        logits = per_tile + self.global_head(x)
        # Value: average each feature map over the 34 real tile spots (a summary
        # of the whole table), then the small critic network.
        value = _value(self.value_head, from_suit_grid(x).mean(dim=2)) if want_value else None
        return logits.masked_fill(~legal_mask, -1e9), value


MODELS = {"mlp": DiscardNet, "resnet": DiscardResNet, "suitgrid": SuitGridResNet}


def build_model(model_type, num_planes, dropout=0.0, value_head=False, claim_head=False, chow_head=False, **size):
    """Make a network by name: "mlp" (DiscardNet), "resnet" (DiscardResNet) or
    "suitgrid" (SuitGridResNet). dropout and size (channels=, blocks=,
    table_summary=) only apply to "suitgrid". value_head=True adds the critic,
    claim_head=True the pong/kong head and chow_head=True the chow head ("suitgrid" only)."""
    if model_type == "suitgrid":
        return SuitGridResNet(num_planes, dropout=dropout, value_head=value_head, claim_head=claim_head,
                              chow_head=chow_head, **size)
    if claim_head or chow_head:
        raise ValueError(f'only "suitgrid" can have a claim head, not "{model_type}"')
    return MODELS[model_type](num_planes, value_head=value_head)


def load_model(path, device="cpu", value_head=None, claim_head=None, chow_head=None):
    """Load a checkpoint saved by ml/train_bc.py, ready to play (eval mode).
    Older checkpoints don't say which network they are; those are all the MLP.

    value_head: None = build it exactly as saved. True = make sure it has a
    critic: if the checkpoint has none (an older discard-only clone), a fresh,
    untrained value head is added and the rest is loaded as usual (for RL).
    False = leave the critic out.
    claim_head, chow_head: the same three options for the pong/kong head and the chow head.

    model.claim_rule names the fixed pong/kong rule that fits this network ("greedy" or "balanced"): the
    rule it plays with if it has no claim head, or the rule its claim head started as a copy of.
    model.chow_rule: the same for chows ("never" or "balanced")."""
    checkpoint = torch.load(path, map_location=device)
    heads = {"value_head": value_head, "claim_head": claim_head, "chow_head": chow_head}
    heads = {name: checkpoint.get(name, False) if want is None else want for name, want in heads.items()}
    model = build_model(checkpoint.get("model_type", "mlp"), checkpoint["num_planes"],
                        checkpoint.get("dropout", 0.0), **heads, **checkpoint.get("size", {}))
    state = checkpoint["state_dict"]
    for name, want in heads.items():
        if not want:                                     # drop a saved head we were asked to leave out
            state = {k: v for k, v in state.items() if not k.startswith(name + ".")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"checkpoint has weights this network doesn't: {unexpected}"
    assert all(k.startswith(("value_head.", "claim_head.", "chow_head.")) for k in missing), \
        f"weights missing from checkpoint: {missing}"
    model.claim_rule = checkpoint.get("claim_rule", "greedy")
    model.chow_rule = checkpoint.get("chow_rule", "never")
    return model.to(device).eval()
