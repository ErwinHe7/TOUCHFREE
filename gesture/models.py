"""Small sequence models. Each maps (B, T, F) to per-frame features (B, T, H); a linear head follows."""
import torch
from torch import nn


class MLP(nn.Module):
    """Baseline: a plain network that sees the last `window` frames side by side, with no idea of order."""
    def __init__(self, f, h=128, window=32, drop=0.3):
        super().__init__()
        self.window = window
        self.net = nn.Sequential(nn.Linear(f * window, h), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop))

    def forward(self, x):
        first = x[:, :1].expand(-1, self.window - 1, -1)
        w = torch.cat([first, x], 1).unfold(1, self.window, 1)     # (B, T, F, window)
        return self.net(w.flatten(2))


class RNN(nn.Module):
    def __init__(self, f, kind, h=128, layers=2, drop=0.3, bidirectional=False):
        super().__init__()
        size = h // 2 if bidirectional else h
        self.rnn = getattr(nn, kind)(f, size, layers, batch_first=True, dropout=drop, bidirectional=bidirectional)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.rnn(x)[0])


class CausalBlock(nn.Module):
    def __init__(self, h, dilation, drop, k=3):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1, self.c2 = nn.Conv1d(h, h, k, dilation=dilation), nn.Conv1d(h, h, k, dilation=dilation)
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.drop = nn.Dropout(drop)

    def conv(self, c, x):
        return c(nn.functional.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)   # pad the past only

    def forward(self, x):
        y = self.drop(torch.relu(self.n1(self.conv(self.c1, x))))
        y = self.drop(torch.relu(self.n2(self.conv(self.c2, y))))
        return x + y


class TCN(nn.Module):
    """Dilated causal convolutions 1, 2, 4, 8: the output at frame t sees frames t-60 .. t."""
    def __init__(self, f, h=96, dilations=(1, 2, 4, 8), drop=0.2):
        super().__init__()
        self.inp = nn.Linear(f, h)
        self.blocks = nn.Sequential(*[CausalBlock(h, d, drop) for d in dilations])

    def forward(self, x):
        return self.blocks(self.inp(x))


class Transformer(nn.Module):
    """Transformer encoder with a mask: frame t may look at itself and the `context` frames before it."""
    def __init__(self, f, h=96, layers=2, heads=4, drop=0.2, context=60):
        super().__init__()
        self.inp, self.context = nn.Linear(f, h), context
        # position enters through a short causal convolution, so any sequence length works
        self.pos = nn.Conv1d(h, h, 9, groups=h)
        layer = nn.TransformerEncoderLayer(h, heads, 2 * h, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)

    def forward(self, x):
        x = self.inp(x)
        x = x + self.pos(nn.functional.pad(x.transpose(1, 2), (8, 0))).transpose(1, 2)
        i = torch.arange(x.shape[1], device=x.device)
        gap = i[:, None] - i[None, :]
        blocked = (gap < 0) | (gap > self.context)
        return self.norm(self.enc(x, mask=blocked, is_causal=False))


class GestureNet(nn.Module):
    """Normalise -> sequence model -> linear head. pool=True gives one answer per clip."""
    def __init__(self, name, n_feat, n_out, mean, std, pool=False):
        super().__init__()
        self.name, self.pool = name, pool
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.body = {"mlp": lambda: MLP(n_feat), "lstm": lambda: RNN(n_feat, "LSTM"),
                     "gru": lambda: RNN(n_feat, "GRU"),
                     "bigru": lambda: RNN(n_feat, "GRU", bidirectional=True),
                     "tcn": lambda: TCN(n_feat), "transformer": lambda: Transformer(n_feat)}[name]()
        self.head = nn.Linear(96 if name in ("tcn", "transformer") else 128, n_out)

    def forward(self, x):
        h = self.body((x - self.mean) / self.std)
        if self.pool:                                # the MLP already sees the whole clip at its last frame
            h = h[:, -1] if self.name == "mlp" else h.mean(1)
        return self.head(h)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
