"""Run the rule baseline, as shipped and re-tuned, on the official test set."""
import argparse
import json

import numpy as np

from .data import DATA, ROOT, load_split
from .online import trigger_score
from .rules import SHIPPED, hand_shape, run_rules, tune
from .train_online import CONTROL, minutes_of


def swipe_distance(seqs, name):
    """How far the palm moves sideways within 0.4 s (8 frames) during each LEFT or RIGHT, in cm: quartiles."""
    far = []
    for s in seqs:
        x = hand_shape(s["joints"])[3][:, 0]
        for g, a, b in s["gestures"]:
            if g == name:
                far.append(max(np.ptp(x[max(a, i - 8):i + 1]) for i in range(a, b + 1)) * 100)
    return [round(float(v), 1) for v in np.percentile(far, [25, 50, 75])]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA))
    a = p.parse_args()
    train, test = load_split("train", a.data), load_split("test", a.data)
    truth = {s["id"]: s["gestures"] for s in test}
    tuned = tune(train, minutes_of(train))
    cheat = tune(test, minutes_of(test))             # not a fair result: the ceiling for these rules
    out = {}
    for name, setting in (("as shipped", SHIPPED), ("tuned on train", tuned), ("best case, tuned on test", cheat)):
        found = run_rules(test, setting)
        out[name] = dict(setting=setting, test=trigger_score(truth, found, minutes_of(test), CONTROL),
                         per_class={c: trigger_score(truth, found, minutes_of(test), (c,)) for c in CONTROL})
        print(name, setting, {k: round(v, 3) for k, v in out[name]["test"].items()})
        for c in CONTROL:
            print("   ", c, {k: round(v, 3) for k, v in out[name]["per_class"][c].items()})
    far = {f"{c} {n}": swipe_distance(q, c) for c in ("LEFT", "RIGHT") for n, q in (("train", train), ("test", test))}
    print("sideways movement in 0.4 s, cm (25%, median, 75%):", far)
    (ROOT / "results" / "swipe_distance_cm.json").write_text(json.dumps(far, indent=1))
    (ROOT / "results" / "rules.json").write_text(json.dumps(out, indent=1))
