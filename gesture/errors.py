"""Error analysis on the test set, over all models and seeds: what is each gesture called, and why RIGHT becomes LEFT."""
import json
from collections import Counter

import numpy as np

from .data import CLASSES, ROOT, load_split
from .rules import hand_shape

if __name__ == "__main__":
    runs = [json.loads(p.read_text())["events"] for p in sorted((ROOT / "results" / "online").glob("main_*.json"))]
    called = {c: Counter() for c in CLASSES}
    swipe = {"LEFT": [], "RIGHT": []}
    for s in load_split("test"):
        x = hand_shape(s["joints"])[3][:, 0] * 100                       # palm, sideways, in cm
        for true, a, b in s["gestures"]:
            for events in runs:
                near = [(min(b, e[2]) - max(a, e[1]), e) for e in events[str(s["id"])]]
                near = [n for n in near if n[0] > 0]
                name, start, _, fixed = max(near)[1] if near else ("nothing", 0, 0, 0)
                called[true][name] += 1
                if true == "RIGHT" and name in swipe:
                    swipe[name].append((start - a, x[fixed] - x[start]))
    out = dict(called={c: {k: round(v / (36 * len(runs)), 3) for k, v in n.most_common(4)} for c, n in called.items()},
               right_swipes={f"named {k}": dict(count=len(v), opened_frames_after_true_start=float(np.median([i[0] for i in v])),
                                                cm_moved_right_when_named=round(float(np.median([i[1] for i in v])), 1))
                             for k, v in swipe.items()})
    (ROOT / "results" / "errors.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
