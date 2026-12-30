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
# Every result a seat can have at the end of a hand, in chips (see the table with the points in RULES.md)
RESULTS = [-64, -32, -16, -8, -4, -2, 0, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
# What a player pays for throwing the tile that wins a hand with 0 (nobody wins), 1, 2, 3, 4 or 5 tai, in chips / VALUE_SCALE
PRICES = [0.0, -4 / 16, -8 / 16, -16 / 16, -32 / 16, -64 / 16]


class ResultsHead(nn.Module):
    """A critic that guesses how likely each of the 17 RESULTS is. Its value is their average, so it can be used like any other value head.
    It learns more from the same hands than a critic that only guesses the average: that one is pulled about by a few very big
    hands. value_head="results" builds a network with this head."""

    def __init__(self, width, hidden):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, len(RESULTS)))
        self.register_buffer("worth", torch.tensor(RESULTS) / VALUE_SCALE, persistent=False)
        self.scores = None                                     # of the last call: [batch, 17], for the lesson (ml/train_ppo.py)

    def forward(self, summary):
        self.scores = self.layers(summary)
        return (torch.softmax(self.scores, dim=1) @ self.worth)[:, None]


class DangerHead(nn.Module):
    """For a critic: what happens if I throw this tile? Six scores for every tile: nobody wins on it, or somebody wins with 1, 2, 3, 4
    or 5 tai. It learns that from hands where all tiles were turned over at the end (--danger in ml/train_ppo.py). But like every other
    head, it only gets to see what its seat can see: it has to guess the danger from the open tiles."""

    def __init__(self, channels, about, hidden=64):
        super().__init__()
        self.tile, self.table, self.out = nn.Linear(channels, hidden), nn.Linear(about, hidden), nn.Linear(hidden, 6)
        with torch.no_grad():                                  # start with the usual danger of a tile: about 3 in 100
            self.out.bias.copy_(torch.tensor([0.97] + 5 * [0.006]).log())
        self.scores = None                                     # of the last call: [batch, 34, 6], for the lesson (ml/train_ppo.py)

    def forward(self, ways, table, places=None):
        """ways: what the body knows about every tile in both directions, 2 x [batch, channels, 34]. table: [batch, about].
        places: where every real tile is in there (see EqualViewsNet._look)."""
        table = self.table(table)[:, None]
        scores = sum(self.out(F.relu(self.tile(way.transpose(1, 2)) + table)) for way in ways) / 2
        self.scores = scores if places is None else scores.gather(1, places[:, :, None].expand_as(scores))
        return self.scores


def _value_head(width, hidden, kind=True):
    """The critic: a small network that turns the body's summary into one number. kind: True, or "results" (ResultsHead)."""
    if kind == "results":
        return ResultsHead(width, hidden)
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
        self.value_head = _value_head(channels, 256, value_head) if value_head else None
        if chow_head and not claim_head:
            raise ValueError("a chow head needs a claim head next to it: it scores a chow against passing")
        self.claim_head = _claim_head(channels + channels + 256 + 4) if claim_head else None
        self.chow_head = _chow_head(3 * channels + channels + 256) if chow_head else None

    # The type of number the body calculates with. None = the normal 32-bit numbers. With --short-numbers, ml/train_ppo.py
    # switches to 16-bit numbers while it learns, because a graphics card is much faster with those.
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


# --------------------------------------------------------------------------
# A suit-grid network that gives the same answer in all 48 equal views (December 2026)
# --------------------------------------------------------------------------
# The three suits are worth the same, and the numbers of a suit can be read from 1 to 9 or from 9 to 1. That makes 48
# equal views of every table (ml/views.py). "suitgrid" doesn't know that and throws other tiles in other views. This
# network can't do that, because of how it is built:
#   1. Every suit goes through the same weights.
#   2. Every filter reads a suit twice, from 1 to 9 and from 9 to 1. So the feature maps come in two halves: the first half
#      belongs to the one direction, the second half to the other. Turn a suit around, and the halves change places.
#   3. Everything about the whole table is an average over the three suits and both directions.
# With same_honours=True the names of the winds, dragons and flowers don't matter either (normal_honours below).
TILE_LINES = 44          # lines 0-43 of the input grid have a column per tile type, or the same number everywhere (the wall)
BONUS_COLUMNS = 12       # lines 44-48 (bonus tiles, dealer) only use the first 12 columns, and those aren't tiles
MY_WIND_LINE = 41


def _read_as_number(flags):
    """Turns lists of zeros and ones into one number each: [batch, how many flags, k] -> [batch, k]. The first flags count most.
    Two lists get the same number only if they are the same."""
    worth = 0.5 ** torch.arange(flags.shape[1], device=flags.device, dtype=torch.float64)
    return (flags.double() * worth[:, None]).sum(dim=1)


def normal_honours(state):
    """The same table, with the honours and bonus tiles in an order that doesn't depend on their names:
        winds     my own wind first, then the wind of the next, the opposite and the previous player
        dragons   the one I hold most of first. If I hold the same, the one that was thrown more often, and so on
        flowers   the one that belongs to my wind first, and so on. Of the two sets, the one I have more important flowers of first
        animals   it only matters how many a player has
    So the network always feels as if it was sitting East. Returns the new state, and [batch, 34] the real tile at every place."""
    batch, device = len(state), state.device
    mine = state[:, MY_WIND_LINE, 27:31].argmax(dim=1)
    winds = (mine[:, None] + torch.arange(4, device=device)) % 4                # [batch, 4]: whose wind is what
    dragons = _read_as_number(state[:, :41, 31:34]).argsort(dim=1, descending=True, stable=True)
    order = torch.cat([torch.arange(27, device=device).expand(batch, -1), 27 + winds, 31 + dragons], dim=1)
    new = state.clone()
    new[:, :TILE_LINES - 1] = state[:, :TILE_LINES - 1].gather(2, order[:, None].expand(-1, TILE_LINES - 1, -1))

    by_wind = winds[:, None].expand(-1, 4, -1)
    sets = [state[:, 44:48, first:first + 4].gather(2, by_wind) for first in (0, 4)]                     # [batch, 4 players, 4 flowers]
    numbers = _read_as_number(torch.stack([flowers.flatten(1) for flowers in sets], dim=2))              # [batch, 2 sets]
    second_first = (numbers[:, 1] > numbers[:, 0])[:, None, None]
    new[:, 44:48, 0:4] = torch.where(second_first, sets[1], sets[0])
    new[:, 44:48, 4:8] = torch.where(second_first, sets[0], sets[1])
    new[:, 44:48, 8:12] = state[:, 44:48, 8:12].sort(dim=2, descending=True).values
    new[:, 48, :4] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)          # East deals, and I'm always East now
    return new, order


def turn_around(maps):
    """The same thing, read from the other side: the two halves of the feature maps change places, and 1-9 becomes 9-1.
    maps: [batch, channels, rows, 9]. Works for the weights of a filter too: [filters, channels, 1, 3]."""
    first, second = maps.chunk(2, dim=1)
    return torch.cat([second, first], dim=1).flip(-1)


def about_table(maps):
    """A summary of the table that is the same in every view: [batch, channels, 4, 9] -> [batch, 1.5 * channels].
    The average over all suits and both directions, then the average over the honours."""
    first, second = maps[:, :, :3].mean(dim=(2, 3)).chunk(2, dim=1)
    return torch.cat([(first + second) / 2, maps[:, :, 3].mean(dim=2)], dim=1)


def both_ways(maps):
    """The feature maps of every tile, once for each direction: 2 x [batch, channels, 34]."""
    first, second = from_suit_grid(maps).chunk(2, dim=1)
    return torch.cat([first, second], dim=1), torch.cat([second, first], dim=1)


class BothWaysConv(nn.Module):
    """A 1x3 convolution that uses every filter twice: as it is, and turned around. So it has half as many weights as a
    normal one, and takes the same time. first_layer=True: its input is the grid itself, which has no two directions yet."""

    def __init__(self, channels_in, channels_out, first_layer=False):
        super().__init__()
        filters = nn.Conv2d(channels_in, channels_out // 2, (1, 3))          # only used for its starting weights
        self.weight, self.bias = filters.weight, filters.bias
        self.first_layer = first_layer

    def forward(self, maps):
        turned = self.weight.flip(-1) if self.first_layer else turn_around(self.weight)
        return F.conv2d(maps, torch.cat([self.weight, turned]), self.bias.repeat(2), padding=(0, 1))


class _EqualBlock(nn.Module):
    """Like _GridBlock: two convolutions, a summary of the table that turns feature maps up or down, and a skip connection.
    The three suits and both directions are always turned up or down together. The honours have their own numbers."""

    def __init__(self, channels, squeeze=4):
        super().__init__()
        self.conv1 = BothWaysConv(channels, channels)
        self.conv2 = BothWaysConv(channels, channels)
        self.fc1 = nn.Linear(channels // 2 + channels, channels // squeeze)
        self.fc2 = nn.Linear(channels // squeeze, channels // 2 + channels)

    def forward(self, maps):
        out = self.conv2(F.relu(self.conv1(maps)))
        scale = torch.sigmoid(self.fc2(F.relu(self.fc1(about_table(out)))))
        half = out.shape[1] // 2
        suits, honours = scale[:, :half].repeat(1, 2), scale[:, half:]       # both directions get the same numbers
        scale = torch.stack([suits, suits, suits, honours], dim=2)           # [batch, channels, 4 rows]
        return F.relu(out * scale[:, :, :, None] + maps)


class EqualViewsNet(nn.Module):
    """
    The suit-grid network, built so that all 48 equal views get the same answer ("equalviews").

    1. The first layer turns the lines about tiles into `channels` feature maps. The lines that aren't about tiles
       (bonus tiles, dealer) are added everywhere.
    2. `blocks` residual blocks refine them.
    3. The hand layer reads whole suits: every suit in both directions through the same weights, and the honours. Together
       they become 256 numbers about the hand.
    4. The score of a tile = what its own feature maps say + what the hand layer says about this number of this suit.

    The claim head and the chow head look at the same things as in "suitgrid", once for each direction, and take the average.

    same_honours=True: the network sees every table with the honours in their normal order (normal_honours). So it can't tell
    all 2,304 equal views apart, not only the 48 views of the suits. The weights are the same as without it, so a network
    can be switched over: teach_views.py --same-honours.
    """

    body_type = None                                                         # see SuitGridResNet

    def __init__(self, num_planes, channels=128, blocks=6, value_head=False, claim_head=False, chow_head=False, same_honours=False):
        super().__init__()
        self.same_honours = same_honours
        half, self.table_lines = channels // 2, num_planes - TILE_LINES
        self.stem = BothWaysConv(TILE_LINES, channels, first_layer=True)
        self.table_in = nn.Linear(self.table_lines * BONUS_COLUMNS, half)
        self.blocks = nn.Sequential(*[_EqualBlock(channels) for _ in range(blocks)])
        self.suit_tile = nn.Linear(half, 1)
        self.honour_tile = nn.Linear(channels, 1)
        self.suit_in = nn.Linear(channels * 9, 128)                          # one suit in one direction
        self.honour_in = nn.Linear(channels * 7, 128)
        self.hand = nn.Linear(128 + 128, 256)
        self.suit_again = nn.Linear(128 + 256, 128)                          # the suit once more, now knowing the whole hand
        self.suit_out = nn.Linear(128, 9)
        self.honour_out = nn.Linear(256, 7)
        about = half + channels + 256                                        # about_table + the hand layer
        self.value_head = _value_head(half + channels, 256, value_head) if value_head else None
        if chow_head and not claim_head:
            raise ValueError("a chow head needs a claim head next to it: it scores a chow against passing")
        self.claim_head = _claim_head(channels + about + 4) if claim_head else None
        self.chow_head = _chow_head(3 * channels + about) if chow_head else None
        self.danger_head, self.widths = None, (channels, half + channels)

    def add_danger_head(self):
        """Gives a critic a DangerHead that hasn't learned anything yet."""
        self.danger_head = DangerHead(*self.widths).to(self.hand.weight.device)
        return self

    def body(self, state):
        """What the network knows about the table: [batch, channels, 4, 9]. The heads get normal numbers again."""
        grid = to_suit_grid(state[:, :TILE_LINES])
        table = state[:, TILE_LINES:, :BONUS_COLUMNS].flatten(1)
        with torch.autocast(grid.device.type, self.body_type, enabled=self.body_type is not None):
            maps = self.stem(grid) + self.table_in(table).repeat(1, 2)[:, :, None, None]
            maps = self.blocks(F.relu(maps))
        return maps.float()

    def discard_scores(self, maps):
        """[batch, channels, 4, 9] -> the 34 discard scores, and the 256 numbers about the hand."""
        suits, honours = maps[:, :, :3], maps[:, :, 3, :7]
        # What every tile's own feature maps say
        first, second = suits.chunk(2, dim=1)
        suit_scores = self.suit_tile((first + second).movedim(1, -1)).squeeze(-1)                # [batch, 3, 9]
        honour_scores = self.honour_tile(honours.transpose(1, 2)).squeeze(-1)                    # [batch, 7]
        # What the hand layer says. 6 rows: the three suits from 1 to 9, then the three suits from 9 to 1
        rows = torch.cat([suits, turn_around(suits)], dim=2).transpose(1, 2).flatten(2)          # [batch, 6, channels * 9]
        rows = F.relu(self.suit_in(rows))
        hand = F.relu(self.hand(torch.cat([rows.mean(dim=1), F.relu(self.honour_in(honours.flatten(1)))], dim=1)))
        rows = F.relu(self.suit_again(torch.cat([rows, hand[:, None].expand(-1, 6, -1)], dim=2)))
        numbers = self.suit_out(rows)                                                            # [batch, 6, 9]
        suit_scores = suit_scores + numbers[:, :3] + numbers[:, 3:].flip(-1)
        return torch.cat([suit_scores.flatten(1), honour_scores + self.honour_out(hand)], dim=1), hand

    def forward(self, state, legal_mask):
        return self.forward_with_value(state, legal_mask, want_value=False)[0]

    def _look(self, state):
        """What the body knows about the table, and the place of every real tile in there (None = where it always is)."""
        if not self.same_honours:
            return self.body(state), None
        state, order = normal_honours(state)
        return self.body(state), order.argsort(dim=1)

    def tile_scores(self, state, maps, places):
        """The scores of the 34 real tiles, and the 256 numbers about the hand."""
        discards, hand = self.discard_scores(maps)
        return (discards if places is None else discards.gather(1, places)), hand

    def forward_with_value(self, state, legal_mask, want_value=True):
        maps, places = self._look(state)
        value = None
        if want_value:
            table = about_table(maps)
            value = _value(self.value_head, table)
            if self.danger_head is not None:
                self.danger_head(both_ways(maps), table, places)
        return self.tile_scores(state, maps, places)[0].masked_fill(~legal_mask, -1e9), value

    def cost_of_tiles(self, state):
        """Only with a DangerHead: what throwing every tile costs on average, because somebody might win on it: [batch, 34], in chips /
        VALUE_SCALE, below 0."""
        maps, places = self._look(state)
        chances = torch.softmax(self.danger_head(both_ways(maps), about_table(maps), places), dim=2)
        return chances @ torch.tensor(PRICES, device=chances.device)

    def all_scores(self, state, allowed, tile, giver):
        """Scores for the choices of ml/decisions.py, exactly as in SuitGridResNet.all_scores."""
        if self.claim_head is None:
            raise ValueError("this network has no claim head (build it with claim_head=True)")
        maps, places = self._look(state)
        discards, hand = self.tile_scores(state, maps, places)
        if places is not None:
            tile = places.gather(1, tile[:, None])[:, 0]
        table = about_table(maps)
        ways = both_ways(maps)
        who = F.one_hot(giver, 4).to(maps.dtype)
        claims = sum(self.claim_head(torch.cat([_about(way, tile), table, hand, who], dim=1)) for way in ways) / 2
        scores = [discards, claims]
        if allowed.shape[1] > NUM_TILE_TYPES + 3:                   # chows may be asked too
            if self.chow_head is None:
                raise ValueError("this network has no chow head (build it with chow_head=True)")
            for low in (tile, tile - 1, tile - 2):                  # the lowest tile of each run I could make
                run = [low, low + 1, low + 2]
                chow = sum(self.chow_head(torch.cat([*(_about(way, t) for t in order), table, hand], dim=1))
                           for way, order in zip(ways, (run, run[::-1]))) / 2
                scores.append(claims[:, :1] + chow)
        return torch.cat(scores, dim=1).masked_fill(~allowed, -1e9)


class CarefulNet(EqualViewsNet):
    """An "equalviews" network with a reader ("careful"). The reader is a second network that says how dangerous every tile is: how likely
    it is that somebody wins on it, and with how many tai. Like the player, it only sees what its seat can see. But it learns in another way:
    after a hand all tiles are turned over, and then it is known for every tile in the hand whether somebody would have won on it. The player
    alone only finds out about the one tile that it threw, and has to learn danger from the chips that it loses.

        score of a tile = the player's own score + care x (what throwing it costs on average, because somebody might win on it)

    care = how much that counts at this table. The player decides it anew every time: with a very good hand it can risk more.
    The reader doesn't learn from the lessons of the player. In the training it is the calm copy of the critic (--danger, ml/train_ppo.py)."""

    def __init__(self, num_planes, value_head=False, claim_head=False, chow_head=False, **size):
        super().__init__(num_planes, value_head=value_head, claim_head=claim_head, chow_head=chow_head, **size)
        self.reader = EqualViewsNet(num_planes, value_head="results", **size).add_danger_head()
        self.care = nn.Linear(self.widths[1], 1)
        nn.init.zeros_(self.care.weight)                       # at first it is the same at every table
        nn.init.zeros_(self.care.bias)

    def tile_scores(self, state, maps, places):
        scores, hand = super().tile_scores(state, maps, places)
        with torch.no_grad():
            costs = self.reader.cost_of_tiles(state)
        return scores + self.care(about_table(maps)).exp() * costs, hand


def parts(network):
    """The networks that this one is made of."""
    return [part for part in network.modules() if hasattr(part, "body_type")]


MODELS = {"mlp": DiscardNet, "resnet": DiscardResNet, "suitgrid": SuitGridResNet, "equalviews": EqualViewsNet, "careful": CarefulNet}


def build_model(model_type, num_planes, dropout=0.0, value_head=False, claim_head=False, chow_head=False, **size):
    """Make a network by name: "mlp" (DiscardNet), "resnet" (DiscardResNet),
    "suitgrid" (SuitGridResNet), "equalviews" (EqualViewsNet) or "careful" (CarefulNet). dropout and table_summary= only
    apply to "suitgrid", same_honours= to the last two, channels= and blocks= to the last three. value_head=True adds the critic,
    claim_head=True the pong/kong head and chow_head=True the chow head (only for the last three)."""
    if model_type == "suitgrid":
        return SuitGridResNet(num_planes, dropout=dropout, value_head=value_head, claim_head=claim_head,
                              chow_head=chow_head, **size)
    if model_type in ("equalviews", "careful"):
        return MODELS[model_type](num_planes, value_head=value_head, claim_head=claim_head, chow_head=chow_head, **size)
    if claim_head or chow_head:
        raise ValueError(f'only "suitgrid", "equalviews" and "careful" can have a claim head, not "{model_type}"')
    return MODELS[model_type](num_planes, value_head=value_head)


def load_model(path, device="cpu", value_head=None, claim_head=None, chow_head=None):
    """Load a checkpoint saved by ml/train_bc.py, ready to play (eval mode).
    Older checkpoints don't say which network they are; those are all the MLP.

    value_head: None = build it exactly as saved. True = make sure it has a
    critic: if the checkpoint has none (an older discard-only clone), a fresh,
    untrained value head is added and the rest is loaded as usual (for RL).
    False = leave the critic out. "results" = a fresh ResultsHead, whatever was saved ("suitgrid" and "equalviews" only).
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
        if not want or want == "results" != checkpoint.get(name):      # drop a saved head we were asked to leave out
            state = {k: v for k, v in state.items() if not k.startswith(name + ".")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"checkpoint has weights this network doesn't: {unexpected}"
    assert all(k.startswith(("value_head.", "claim_head.", "chow_head.")) for k in missing), \
        f"weights missing from checkpoint: {missing}"
    model.claim_rule = checkpoint.get("claim_rule", "greedy")
    model.chow_rule = checkpoint.get("chow_rule", "never")
    return model.to(device).eval()
