"""Augmentation on feature batches (B, T, 66). Every feature is a 3D vector, so geometry is easy."""
import math

import torch

from .data import CLASSES, N_VEC

L, R = CLASSES.index("LEFT"), CLASSES.index("RIGHT")
NO_MIRROR = [CLASSES.index(c) for c in ("CIRCLE", "V", "CROSS")]   # a mirrored one is a different gesture


def rotate_scale(x, rng, max_yaw=25, max_tilt=12, max_scale=0.15):
    """Small random 3D rotation, and a random stretch of each axis."""
    b, t, _ = x.shape
    v = x.view(b, t, N_VEC, 3)
    lim = torch.tensor([max_tilt, max_yaw, max_tilt]) * math.pi / 180
    a = (torch.rand(b, 3, generator=rng) * 2 - 1) * lim
    c, s, o, i = torch.cos(a), torch.sin(a), torch.zeros(b), torch.ones(b)
    rx = torch.stack([i, o, o, o, c[:, 0], -s[:, 0], o, s[:, 0], c[:, 0]], 1).view(b, 3, 3)
    ry = torch.stack([c[:, 1], o, s[:, 1], o, i, o, -s[:, 1], o, c[:, 1]], 1).view(b, 3, 3)
    rz = torch.stack([c[:, 2], -s[:, 2], o, s[:, 2], c[:, 2], o, o, o, i], 1).view(b, 3, 3)
    m = rx @ ry @ rz
    v = torch.einsum("btnk,bjk->btnj", v, m)
    v = v * (1 + (torch.rand(b, 1, 1, 3, generator=rng) * 2 - 1) * max_scale)
    return v.reshape(b, t, -1)


def jitter(x, rng, sd=0.02):
    return x + torch.randn(x.shape, generator=rng) * sd


def time_warp(x, rng, y=None, max_rate=0.3):
    """Play the clip at a smoothly changing speed. Velocities are scaled by the same speed."""
    b, t, f = x.shape
    knots = 1 + (torch.rand(b, 1, 4, generator=rng) * 2 - 1) * max_rate
    rate = torch.nn.functional.interpolate(knots, size=t, mode="linear", align_corners=True)[:, 0]
    pos = torch.cumsum(rate, 1)
    pos = pos - pos[:, :1]
    rate = rate * (t - 1) / pos[:, -1:]
    pos = pos / pos[:, -1:] * (t - 1)
    lo = pos.floor().long().clamp(max=t - 1)
    hi = (lo + 1).clamp(max=t - 1)
    w = (pos - lo)[..., None]
    take = lambda k: torch.gather(x, 1, k[..., None].expand(-1, -1, f))
    out = take(lo) * (1 - w) + take(hi) * w
    out[..., -6:] = out[..., -6:] * rate[..., None]
    if y is None:
        return out
    return out, torch.gather(y, 1, pos.round().long().clamp(max=t - 1))


def drop_frames(x, rng, p=0.1):
    """A lost frame repeats the one before it, as a tracker does."""
    lost = torch.rand(x.shape[:2], generator=rng) < p
    lost[:, 0] = False
    idx = torch.arange(x.shape[1]).expand(x.shape[0], -1).clone()
    idx[lost] = 0
    idx = torch.cummax(idx, 1).values
    return torch.gather(x, 1, idx[..., None].expand_as(x))


def mirror_clips(x, y, rng, p=0.5):
    """Left-right flip for single clips: LEFT and RIGHT swap, one-way drawings are left alone."""
    flip = torch.rand(len(y), generator=rng) < p
    for c in NO_MIRROR:
        flip &= y != c
    x, y = x.clone(), y.clone()
    x[flip] = x[flip] * torch.tensor([-1.0, 1.0, 1.0]).repeat(N_VEC)
    was_l, was_r = flip & (y == L), flip & (y == R)
    y[was_l], y[was_r] = R, L
    return x, y
