import numpy as np
import pytest
import torch

from gesture import augment
from gesture.data import CLASSES, KEEP, LABEL_ID, N_FEAT, features, resample, split_train_val
from gesture.models import GestureNet


def fake_hand(t=40, seed=0):
    return np.arange(t) * 0.05, np.random.default_rng(seed).normal(size=(t, 21, 3)) * 0.05


def test_21_joints_and_66_features():
    t, j = fake_hand()
    assert len(KEEP) == 21 and features(t, j).shape == (40, N_FEAT)


def test_features_ignore_where_the_hand_is_and_how_big_it_is():
    t, j = fake_hand()
    a, b = features(t, j), features(t, j + np.array([0.3, -0.2, 0.5]))
    assert np.allclose(a, b, atol=1e-4)
    assert np.allclose(a[:, :60], features(t, j * 1.3)[:, :60], atol=1e-4)


def test_features_use_no_future_frame():
    t, j = fake_hand()
    changed = j.copy()
    changed[25:] += 1.0
    assert np.allclose(features(t, j)[:25], features(t, changed)[:25])


@pytest.mark.parametrize("name", ["mlp", "lstm", "gru", "tcn", "transformer"])
def test_online_models_use_no_future_frame(name):
    torch.manual_seed(0)
    m = GestureNet(name, N_FEAT, 17, np.zeros(N_FEAT), np.ones(N_FEAT)).eval()
    x = torch.randn(2, 80, N_FEAT)
    z = x.clone()
    z[:, 50:] = 0
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :50], m(z)[:, :50], atol=1e-5)
        assert not torch.allclose(m(x)[:, 50:], m(z)[:, 50:], atol=1e-3)


def test_split_keeps_recordings_apart():
    a, b = split_train_val(list(range(144)), 1031)
    assert len(a) == 115 and len(b) == 29 and not set(a) & set(b)


def test_mirror_swaps_left_and_right_and_skips_drawings():
    rng = torch.Generator().manual_seed(0)
    y = torch.tensor([CLASSES.index(c) for c in ("LEFT", "RIGHT", "CIRCLE", "OK")])
    x = torch.randn(4, 8, N_FEAT)
    mx, my = augment.mirror_clips(x, y, rng, p=1.0)
    assert [CLASSES[i] for i in my] == ["RIGHT", "LEFT", "CIRCLE", "OK"]
    assert torch.equal(mx[2], x[2]) and torch.equal(mx[0, :, 0], -x[0, :, 0]) and torch.equal(mx[0, :, 1], x[0, :, 1])


def test_warp_moves_labels_with_frames():
    rng = torch.Generator().manual_seed(1)
    y = torch.zeros(3, 100, dtype=torch.long)
    y[:, 40:60] = 5
    x = y[..., None].float().repeat(1, 1, N_FEAT)
    wx, wy = augment.time_warp(x, rng, y)
    assert set(wy.unique().tolist()) == {0, 5}
    assert ((wx[..., 0] > 2.5) == (wy == 5)).float().mean() > 0.98


def test_rotation_keeps_lengths():
    rng = torch.Generator().manual_seed(2)
    x = torch.randn(2, 5, N_FEAT)
    r = augment.rotate_scale(x, rng, max_scale=0)
    assert torch.allclose(x.view(2, 5, 22, 3).norm(dim=-1), r.view(2, 5, 22, 3).norm(dim=-1), atol=1e-4)


def test_resample_and_labels():
    x = np.linspace(0, 1, 11, dtype=np.float32)[:, None]
    assert np.allclose(resample(x, 5)[:, 0], [0, .25, .5, .75, 1]) and LABEL_ID["KNOB"] == 16


def test_exported_model_matches_live_use():
    """Feeding frames one by one through the last-window route gives the same answer as the whole recording."""
    app = pytest.importorskip("gesture.app")
    x = np.random.default_rng(3).normal(size=(200, N_FEAT)).astype(np.float32)
    whole, w = app.predict(x), app.EXPORT["window"]
    for t in (150, 180, 199):
        assert np.allclose(app.predict(x[t + 1 - w:t + 1])[-1], whole[t], atol=1e-3)
