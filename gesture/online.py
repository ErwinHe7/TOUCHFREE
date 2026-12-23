"""Turn per-frame probabilities into gesture events, and score events the way SHREC'22 does."""
import numpy as np

from .data import CLASSES


def decode(prob, on=0.6, off=0.4, commit=8):
    """prob (T, 17), column 0 = no gesture. Works left to right, using only past frames.

    A gesture opens when P(any gesture) rises above `on` and closes when it falls below `off`.
    After `commit` frames the name is fixed: the class with the highest summed probability so far.
    Shorter bursts are thrown away. Returns (name, start, end, frame at which the name was fixed).
    """
    events, start, name, fixed = [], None, None, None
    active = 1 - prob[:, 0]
    for t in range(len(prob)):
        if start is None and active[t] >= on:
            start = t
        elif start is not None and active[t] < off:
            if name:
                events.append((name, start, t - 1, fixed))
            start = name = None
        if start is not None and name is None and t - start + 1 >= commit:
            name, fixed = CLASSES[int(prob[start:t + 1, 1:].sum(0).argmax())], t
    if name:
        events.append((name, start, len(prob) - 1, fixed))
    return events


def shrec_score(truth, found, classes=CLASSES):
    """Python version of the organisers' Matlab score. truth/found: {sequence id: events}.

    A detection is correct when the name matches, it covers at least half of the true gesture and is
    at most twice as long. Everything else is a false positive. Rates are averaged over classes.
    On the eight result files the organisers published, this gives Table 2 of their paper
    (see tests/test_online.py), so our numbers can be put next to theirs.
    """
    n = {c: dict(total=0, hit=0, fp=0, delay=0) for c in classes}
    for sid, gestures in truth.items():
        left = list(gestures)
        for g in gestures:
            n[g[0]]["total"] += 1
        for name, a, b, fixed in found.get(sid, []):
            hit = None
            for k, (true, s, e) in enumerate(left):
                overlap = (min(e, b) - max(s, a)) / max(e - s, 1)
                if hit is None and true == name and b - a <= 2 * (e - s) and overlap >= 0.5:
                    hit = k
            if hit is None:
                n[name]["fp"] += 1
            else:
                n[name]["hit"] += 1
                n[name]["delay"] += fixed - a        # last frame used minus detected start, as in their script
                left[hit] = ("-", 0, 0)
    per_class = {c: dict(dr=v["hit"] / v["total"], fp=v["fp"] / v["total"],
                         ji=v["hit"] / (v["total"] + v["fp"]),
                         delay=v["delay"] / v["hit"] if v["hit"] else None) for c, v in n.items()}
    mean = {k: float(np.mean([v[k] for v in per_class.values()])) for k in ("dr", "fp", "ji")}
    delays = [v["delay"] for v in per_class.values() if v["delay"] is not None]
    mean["delay"] = float(np.mean(delays)) if delays else None
    return mean, per_class


def trigger_score(truth, found, minutes, names, slack=10):
    """What a presenter feels: did the command fire during the gesture, give or take `slack` frames (0.5 s)?

    Each true gesture can be hit once. Every other firing, whatever the hand was doing, is a false trigger.
    """
    hit = total = false = 0
    for sid, gestures in truth.items():
        left = [g for g in gestures if g[0] in names]
        total += len(left)
        for name, _, _, fixed in found.get(sid, []):
            if name not in names:
                continue
            k = next((i for i, (true, s, e) in enumerate(left) if true == name and s - slack <= fixed <= e + slack), None)
            if k is None:
                false += 1
            else:
                hit += 1
                left.pop(k)
    precision = hit / (hit + false) if hit + false else 0.0
    recall = hit / total
    return dict(recall=recall, precision=precision, f1=2 * precision * recall / (precision + recall + 1e-9),
                false_per_min=float(false / minutes), hit=hit, false=false, total=total)


def read_result_file(path):
    """A participant's submission: 'id;NAME;start;end;last frame used;...'"""
    out = {}
    for line in open(path):
        f = [x for x in line.strip().split(";") if x]
        if f:
            ev = []
            for i in range(1, len(f) - 3, 4):
                ev.append((f[i], int(float(f[i + 1])), int(float(f[i + 2])), int(float(f[i + 3]))))
            out[int(f[0])] = ev
    return out
