"""The hand-tuned rules from my earlier presentation demo, rewritten in Python as the baseline to beat.

Source: app/static/present.html in github.com/ErwinHe7/Generative-AI (MIT), section "Hand tracking",
functions features(), trackSwipe(), fireSwipe() and processHands(). Three things had to change:
  * the demo measures a swipe as a share of the camera picture; SHREC'22 is in metres, so the threshold
    is `swipe_m` metres (the demo's default, 0.207 of the picture, is about 0.14 m for a 0.7 m wide view);
  * the hand never leaves the picture in SHREC'22, so the "hand flew out of the picture" rule is dropped;
  * the demo's fist state is matched to GRAB and its pinch state to PINCH, the closest classes.
"""
import itertools

import numpy as np

from .online import trigger_score

SHIPPED = dict(swipe_m=0.14, cooldown=0.6, pinch_on=0.25, fist_at=0.35)
GRID = dict(swipe_m=(0.10, 0.14, 0.18, 0.22, 0.26, 0.30), cooldown=(0.6, 1.0, 1.5),
            pinch_on=(0.15, 0.25, 0.35), fist_at=(0.20, 0.35, 0.50))


def smooth(a, b, x):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def hand_shape(j):
    """How open the hand is (0 fist .. 1 spread), pinch gap, how straight the index is, palm centre."""
    d = lambda a, b: np.linalg.norm(j[:, a] - j[:, b], axis=1)
    palm = d(0, 9) + 1e-6
    reach = np.stack([d(0, tip) / (d(0, root) + 1e-6) for tip, root in ((8, 5), (12, 9), (16, 13), (20, 17))])
    openness = 0.6 * smooth(1.05, 1.8, reach.mean(0)) + 0.4 * smooth(0.8, 1.75, d(8, 20) / palm)
    return openness, d(4, 8) / palm, smooth(0.95, 1.6, reach[0]), j[:, [0, 5, 9, 13, 17]].mean(1)


def detect(t, joints, swipe_m, cooldown, pinch_on, fist_at):
    """Returns events (name, start, end, trigger frame), all known at the trigger frame."""
    openness, pinch, index, centre = hand_shape(joints)
    events, trail = [], []
    pinching = fist = False
    o, last_swipe, last_dir = 0.5, -10.0, 0
    for i, now in enumerate(t):
        o = 0.5 * o + 0.5 * openness[i]
        if not pinching and pinch[i] < pinch_on and index[i] > 0.25:
            pinching = True
            events.append(("PINCH", i, i, i))
        elif pinching and (pinch[i] > pinch_on + 0.15 or index[i] < 0.15):
            pinching = False
        closed = 1 - smooth(fist_at * 0.5, fist_at, o) > 0.5 and not pinching
        if closed and not fist:
            events.append(("GRAB", i, i, i))
        fist = closed
        if pinching:
            trail = []
            continue
        x, y = centre[i, 0], centre[i, 1]
        trail = [p for p in trail if now - p[0] <= 0.4] + [(now, x, y, i)]
        lo, hi = min(trail, key=lambda p: p[1]), max(trail, key=lambda p: p[1])
        way = -1 if hi[1] - x > x - lo[1] else 1
        far, start = (hi[1] - x, hi) if way < 0 else (x - lo[1], lo)
        if far >= swipe_m and abs(y - start[2]) < far:
            since = now - last_swipe
            if since >= cooldown and not (way == -last_dir and since < cooldown + 0.4):
                events.append(("LEFT" if way < 0 else "RIGHT", start[3], i, i))
                last_swipe, last_dir, trail = now, way, []
    return events


def run_rules(seqs, setting):
    return {s["id"]: detect(s["t"], s["joints"], **setting) for s in seqs}


def tune(seqs, minutes):
    """Give the rules a fair chance: each rule gets its best trigger F1 on the training recordings."""
    truth, setting = {s["id"]: s["gestures"] for s in seqs}, dict(SHIPPED)
    for names, keys in ((("PINCH",), ("pinch_on",)), (("GRAB",), ("fist_at",)),
                        (("LEFT", "RIGHT"), ("swipe_m", "cooldown"))):
        best = -1
        for values in itertools.product(*[GRID[k] for k in keys]):
            trial = {**setting, **dict(zip(keys, values))}
            f1 = trigger_score(truth, run_rules(seqs, trial), minutes, names)["f1"]
            if f1 > best:
                best, chosen = f1, trial
        setting = chosen
    return setting
