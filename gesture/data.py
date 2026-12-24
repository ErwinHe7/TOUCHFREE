"""Load SHREC'22, turn joints into features, and build train / validation / test sets."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ["ONE", "TWO", "THREE", "FOUR", "OK", "MENU", "LEFT", "RIGHT", "CIRCLE", "V", "CROSS",
           "GRAB", "PINCH", "DENY", "WAVE", "KNOB"]
NONE = 0                                             # frame label 0 = no gesture, 1..16 = CLASSES
LABEL_ID = {name: i + 1 for i, name in enumerate(CLASSES)}

# HoloLens 2 gives 26 joints. We drop the palm centre and four finger metacarpals, which leaves
# exactly the 21 points (and the order) that MediaPipe Hands gives from a webcam.
KEEP = [0, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25]
N_VEC = 22                                           # 20 joints + wrist velocity + index-tip velocity
N_FEAT = N_VEC * 3


def read_annotations(path):
    """'1;CROSS;212;253;TWO;309;341' -> {1: [('CROSS', 212, 253), ('TWO', 309, 341)]}"""
    out = {}
    for line in Path(path).read_text().splitlines():
        f = [x for x in line.strip().split(";") if x]
        if f:
            out[int(f[0])] = [(f[i], int(f[i + 1]), int(f[i + 2])) for i in range(1, len(f), 3)]
    return out


def read_sequence(path):
    """Return times (T,) in seconds and joints (T, 21, 3) in metres."""
    rows = [line.strip().rstrip(";").split(";") for line in open(path) if line.strip()]
    x = np.array(rows, dtype=np.float64)
    return x[:, 1], x[:, 2:].reshape(len(x), 26, 3)[:, KEEP]


def features(t, joints):
    """Per-frame features (T, 66): 20 joints relative to the wrist and divided by hand size,
    then wrist velocity and index-tip velocity in m/s. Uses only the current and previous frame."""
    wrist = joints[:, :1]
    size = np.linalg.norm(joints[:, 9] - joints[:, 0], axis=1)[:, None, None] + 1e-6
    pose = (joints[:, 1:] - wrist) / size
    dt = np.maximum(np.diff(t, prepend=t[0] - 0.05), 1e-3)[:, None]
    vel = [np.diff(joints[:, j], axis=0, prepend=joints[:1, j]) / dt for j in (0, 8)]
    vel = np.clip(np.stack(vel, axis=1), -5, 5)
    return np.concatenate([pose, vel], axis=1).reshape(len(t), -1).astype(np.float32)


def load_split(split, data=DATA):
    """List of dicts with id, t, joints, x (features), y (frame labels), gestures."""
    data = Path(data)
    if not (data / "test_annotations_fixed.txt").exists():
        raise SystemExit("No data yet. Run: uv run python -m gesture.download")
    ann = {"train": data / "training_set" / "annotations.txt", "test": data / "test_annotations_fixed.txt"}[split]
    folder = data / {"train": "training_set", "test": "test_set"}[split]
    out = []
    for sid, gestures in sorted(read_annotations(ann).items()):
        t, joints = read_sequence(folder / f"{sid}.txt")
        y = np.zeros(len(t), dtype=np.int64)
        for name, a, b in gestures:                  # start and end frames are both included
            y[a:b + 1] = LABEL_ID[name]
        out.append(dict(id=sid, t=t, joints=joints, x=features(t, joints), y=y, gestures=gestures))
    return out


def split_train_val(seqs, seed, val_share=0.2):
    """Hold out whole recordings, never single gestures, so no recording is on both sides."""
    order = np.random.default_rng(seed).permutation(len(seqs))
    n_val = int(round(len(seqs) * val_share))
    val = set(order[:n_val].tolist())
    return [s for i, s in enumerate(seqs) if i not in val], [s for i, s in enumerate(seqs) if i in val]


def resample(x, length):
    """Linear interpolation of a (T, F) sequence to a fixed number of frames."""
    pos = np.linspace(0, len(x) - 1, length)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    return x[lo] * (1 - w) + x[hi] * w


def cut_segments(seqs, length=32):
    """Annotated gestures as fixed-length clips: X (N, length, F), y in 0..15."""
    X, y = [], []
    for s in seqs:
        for name, a, b in s["gestures"]:
            X.append(resample(s["x"][a:b + 1], length))
            y.append(CLASSES.index(name))
    return np.stack(X), np.array(y)


def mean_std(arrays):
    x = np.concatenate([a.reshape(-1, a.shape[-1]) for a in arrays])
    return x.mean(0), x.std(0) + 1e-4
