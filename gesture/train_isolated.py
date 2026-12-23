"""Experiment 1: the start and end of each gesture are given. Which of the 16 gestures is it?"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from . import augment
from .data import DATA, N_FEAT, ROOT, cut_segments, load_split, mean_std, split_train_val
from .models import GestureNet, count_parameters

AUGMENTATIONS = ("rotate", "jitter", "warp", "drop", "mirror")


def apply_augmentation(x, y, rng, use):
    if "mirror" in use:
        x, y = augment.mirror_clips(x, y, rng)
    if "rotate" in use:
        x = augment.rotate_scale(x, rng)
    if "warp" in use:
        x = augment.time_warp(x, rng)
    if "drop" in use:
        x = augment.drop_frames(x, rng)
    if "jitter" in use:
        x = augment.jitter(x, rng)
    return x, y


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def loss_on(model, X, y):
    model.eval()
    with torch.no_grad():
        return torch.nn.functional.cross_entropy(model(X), torch.tensor(y)).item()


def run(name, seed, use, data=DATA, epochs=80, patience=15, batch=32, lr=1e-3, train_share=1.0, velocity=True, save=None):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    train, val = split_train_val(load_split("train", data), seed)
    if train_share < 1:
        train = train[:int(round(len(train) * train_share))]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = [cut_segments(s) for s in (train, val, load_split("test", data))]
    if not velocity:                                 # ablation: hand shape only, no wrist or fingertip movement
        for X in (Xtr, Xva, Xte):
            X[..., -6:] = 0
    model = GestureNet(name, N_FEAT, 16, *mean_std([Xtr]), pool=True)
    Xtr, ytr, Xva, Xte = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Xva), torch.tensor(Xte)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best, best_f1, best_state, wait, curve, start = 1e9, 0, None, 0, [], time.time()
    for epoch in range(epochs):
        model.train()
        losses = []
        for idx in torch.randperm(len(ytr), generator=rng).split(batch):
            xb, yb = apply_augmentation(Xtr[idx], ytr[idx], rng, use)
            loss = torch.nn.functional.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        val_f1 = f1_score(yva, predict(model, Xva), average="macro")
        val_loss = loss_on(model, Xva, yva)          # F1 reaches 1.0 early, so the loss decides when to stop
        curve.append([float(np.mean(losses)), val_loss, float(val_f1)])
        if val_loss < best:                          # early stopping looks at validation only
            best, best_f1, wait = val_loss, val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    pred = predict(model, Xte)                       # the test set is read once, after stopping
    if save:
        torch.save(best_state, save)
    return dict(model=name, seed=seed, augment=sorted(use), train_share=train_share, velocity=velocity, n_train=len(ytr),
                params=count_parameters(model), epochs=len(curve), seconds=round(time.time() - start, 1),
                val_f1=float(best_f1), test_acc=float(accuracy_score(yte, pred)),
                test_f1=float(f1_score(yte, pred, average="macro")), curve=curve, pred=pred.tolist(), true=yte.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mlp", "lstm", "gru", "tcn", "transformer"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1031, 1032, 1033, 1034, 1035])
    p.add_argument("--augment", nargs="*", default=["rotate", "jitter", "warp", "drop"], choices=AUGMENTATIONS)
    p.add_argument("--train-share", type=float, default=1.0)
    p.add_argument("--no-velocity", action="store_true")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--tag", default="main")
    a = p.parse_args()
    torch.set_num_threads(1)
    out = ROOT / "results" / "isolated"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.models:
        for seed in a.seeds:
            r = run(name, seed, a.augment, a.data, a.epochs, train_share=a.train_share, velocity=not a.no_velocity)
            (out / f"{a.tag}_{name}_{seed}.json").write_text(json.dumps(r))
            print(f"{a.tag:10s} {name:12s} seed {seed}  val F1 {r['val_f1']:.3f}  test acc {r['test_acc']:.3f}  "
                  f"test F1 {r['test_f1']:.3f}  {r['epochs']} epochs  {r['seconds']} s", flush=True)
