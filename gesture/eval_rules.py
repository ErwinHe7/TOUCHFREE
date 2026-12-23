"""Run the rule baseline, as shipped and re-tuned, on the official test set."""
import argparse
import json

from .data import DATA, ROOT, load_split
from .online import trigger_score
from .rules import SHIPPED, run_rules, tune
from .train_online import CONTROL, minutes_of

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
    (ROOT / "results" / "rules.json").write_text(json.dumps(out, indent=1))
