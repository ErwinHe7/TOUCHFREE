"""Experiment 2: a continuous recording. Find each gesture as it happens and name it."""
import argparse
import itertools
import json
import time

import numpy as np
import torch

from . import augment
from .data import DATA, N_FEAT, ROOT, load_split, mean_std, split_train_val
from .models import GestureNet, count_parameters
from .online import decode, shrec_score, trigger_score

CONTROL = ("LEFT", "RIGHT", "GRAB", "PINCH")        # next, back, gather, rotate: what the demo page uses
GRID = dict(on=(0.4, 0.5, 0.6, 0.7, 0.8), off=(0.2, 0.3, 0.4, 0.5), commit=(4, 6, 8, 10, 12))


def random_crops(seqs, n, length, rng):
    """n random windows; long recordings are drawn more often."""
    p = np.array([len(s["y"]) for s in seqs], dtype=float)
    X, y = [], []
    for i in rng.choice(len(seqs), n, p=p / p.sum()):
        a = rng.integers(0, len(seqs[i]["y"]) - length + 1)
        X.append(seqs[i]["x"][a:a + length])
        y.append(seqs[i]["y"][a:a + length])
    return torch.tensor(np.stack(X)), torch.tensor(np.stack(y))


def probabilities(model, seqs):
    """Per-frame class probabilities for whole recordings."""
    model.eval()
    with torch.no_grad():
        return {s["id"]: model(torch.tensor(s["x"])[None])[0].softmax(-1).numpy() for s in seqs}


def frame_loss(prob, seqs, warm=0):
    p = np.concatenate([prob[s["id"]][np.arange(len(s["y"])), s["y"]] for s in seqs])
    return float(-np.log(p + 1e-9).mean())


def tune_decoder(prob, seqs):
    """Pick on / off / commit on the validation recordings by Jaccard index; ties go to the faster one."""
    truth = {s["id"]: s["gestures"] for s in seqs}
    best = None
    for on, off, commit in itertools.product(*GRID.values()):
        if off >= on:
            continue
        found = {i: decode(p, on, off, commit) for i, p in prob.items()}
        key = (round(shrec_score(truth, found)[0]["ji"], 4), -commit)
        if best is None or key > best[0]:
            best = (key, dict(on=on, off=off, commit=commit))
    return best[1], best[0][0]


def minutes_of(seqs):
    return sum(s["t"][-1] - s["t"][0] for s in seqs) / 60


def run(name, seed, use=("rotate", "jitter", "warp", "drop"), data=DATA, steps=1200, batch=24, length=160,
        lr=2e-3, save=None):
    torch.manual_seed(seed)
    trng, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    train, val = split_train_val(load_split("train", data), seed)
    model = GestureNet(name, N_FEAT, 17, *mean_std([s["x"] for s in train]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, state, curve, losses, start = 1e9, None, [], [], time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y = random_crops(train, batch, length, rng)
        if "rotate" in use:
            x = augment.rotate_scale(x, trng)
        if "warp" in use:
            x, y = augment.time_warp(x, trng, y)
        if "drop" in use:
            x = augment.drop_frames(x, trng)
        if "jitter" in use:
            x = augment.jitter(x, trng)
        loss = torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % 100 == 0:                          # keep the best checkpoint on validation
            v = frame_loss(probabilities(model, val), val)
            curve.append([step, float(np.mean(losses[-100:])), v])
            if v < best:
                best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    decoder, val_ji = tune_decoder(probabilities(model, val), val)
    seconds = round(time.time() - start, 1)

    test = load_split("test", data)                  # the test set is read once, after every choice is made
    prob = probabilities(model, test)
    truth = {s["id"]: s["gestures"] for s in test}
    found = {i: decode(p, **decoder) for i, p in prob.items()}
    mean, per_class = shrec_score(truth, found)
    frame_acc = float(np.mean(np.concatenate([prob[s["id"]].argmax(1) == s["y"] for s in test])))
    # speed against accuracy: same model, name fixed after fewer or more frames
    tradeoff = []
    for commit in (2, 4, 6, 8, 10, 12, 15, 20):
        f = {i: decode(p, decoder["on"], decoder["off"], commit) for i, p in prob.items()}
        tradeoff.append(dict(commit=commit, **shrec_score(truth, f)[0]))
    if save:
        torch.save(dict(name=name, seed=seed, state=state, decoder=decoder), save)
    return dict(model=name, seed=seed, augment=sorted(use), params=count_parameters(model), seconds=seconds,
                val_loss=best, val_ji=val_ji, decoder=decoder, test=mean, per_class=per_class, frame_acc=frame_acc,
                control=trigger_score(truth, found, minutes_of(test), CONTROL), tradeoff=tradeoff, curve=curve,
                events={str(i): e for i, e in found.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mlp", "lstm", "gru", "tcn", "transformer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1031, 1032, 1033])
    p.add_argument("--augment", nargs="*", default=["rotate", "jitter", "warp", "drop"])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--tag", default="main")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = ROOT / "results" / "online"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        for seed in a.seeds:
            r = run(name, seed, a.augment, a.data, a.steps, save=out / f"{a.tag}_{name}_{seed}.pt")
            (out / f"{a.tag}_{name}_{seed}.json").write_text(json.dumps(r))
            t, c = r["test"], r["control"]
            print(f"{a.tag:8s} {name:12s} seed {seed}  val JI {r['val_ji']:.3f}  test DR {t['dr']:.3f} FP {t['fp']:.3f} "
                  f"JI {t['ji']:.3f} delay {t['delay']:.1f}  control F1 {c['f1']:.3f} false/min {c['false_per_min']:.2f}  "
                  f"{r['decoder']}  {r['seconds']} s", flush=True)
