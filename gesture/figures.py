"""Read results/*.json, write results/summary.json, results/tables.md and figures/*.png."""
import json

import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix

from .data import CLASSES, ROOT, load_split
from .export import best_checkpoint
from .rules import run_rules

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "figures"
MODELS = ["mlp", "lstm", "gru", "tcn", "transformer"]
NAME = dict(mlp="MLP (baseline)", lstm="LSTM", gru="GRU", tcn="Causal TCN", transformer="Causal Transformer",
            bigru="Bi-GRU (sees the future)")
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
LINES = dict(mlp=GREY, lstm="#f2a600", gru=ORANGE, tcn=BLUE, transformer=AQUA)
# SHREC'22 results in the literature: detection rate, false positive score, Jaccard index, delay in frames
PAPERS = {"Stronger (2022)": (.72, .34, .59, 14.8), "2ST-GCN 5F (2022)": (.74, .23, .61, 13.3),
          "TN-FSM+JD (2022)": (.77, .23, .63, 10.0), "Causal TCN, contest (2022)": (.80, .29, .68, 19.0),
          "DDNet, in Cunico et al.": (.88, .16, .78, 8.0), "OO-dMVMT, Cunico et al.": (.92, .09, .85, 8.0)}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "xtick.color": "#666666", "ytick.color": "#191919", "text.color": "#191919",
                     "axes.labelcolor": "#666666", "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "axes.titlesize": 12, "figure.dpi": 160, "savefig.bbox": "tight", "grid.color": "#e7e7e7",
                     "axes.axisbelow": True, "legend.frameon": False})


def load(kind, tag, model):
    return [json.loads(p.read_text()) for p in sorted((RES / kind).glob(f"{tag}_{model}_[0-9]*.json"))]


def ms(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def summarise():
    s = dict(isolated={}, online={}, ablation={}, rules=json.loads((RES / "rules.json").read_text()))
    for m in MODELS:
        r = load("isolated", "main", m)
        s["isolated"][m] = dict(n=len(r), params=r[0]["params"], acc=ms([x["test_acc"] for x in r]),
                                f1=ms([x["test_f1"] for x in r]))
    for tag, m in [("main", m) for m in MODELS] + [("offline", "bigru"), ("noaug", "tcn")]:
        r = load("online", tag, m)
        if r:
            s["online"][m if tag != "noaug" else "tcn_noaug"] = dict(
                n=len(r), params=r[0]["params"], val_ji=ms([x["val_ji"] for x in r]),
                **{k: ms([x["test"][k] for x in r]) for k in ("dr", "fp", "ji", "delay")},
                frame_acc=ms([x["frame_acc"] for x in r]),
                **{"control_" + k: ms([x["control"][k] for x in r]) for k in ("recall", "precision", "f1", "false_per_min")})
    for tag, m in [("noaug", "tcn"), ("mirror", "tcn"), ("novel", "tcn"), ("share25", "tcn"), ("share25", "mlp"),
                   ("share10", "tcn"), ("share10", "mlp")]:
        r = load("isolated", tag, m)
        if r:
            s["ablation"][f"{tag}_{m}"] = dict(n=len(r), n_train=r[0]["n_train"], f1=ms([x["test_f1"] for x in r]))
    (RES / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def tables(s):
    f = lambda v, d=3: f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
    out = ["### Continuous recordings, official test set (16 gestures, mean ± sd over seeds)", "",
           "| Model | Parameters | Detection rate ↑ | False positives ↓ | Jaccard ↑ | Delay (frames) ↓ |", "|---|---|---|---|---|---|"]
    label = dict(NAME, tcn_noaug="Causal TCN, no augmentation")
    for m, v in s["online"].items():
        out.append(f"| {label[m]} | {v['params']:,} | {f(v['dr'])} | {f(v['fp'])} | {f(v['ji'])} | {f(v['delay'], 1)} |")
    for n, v in PAPERS.items():
        out.append(f"| *{n}* | | *{v[0]:.2f}* | *{v[1]:.2f}* | *{v[2]:.2f}* | *{v[3]:.1f}* |")
    out += ["", "### Four control commands (LEFT, RIGHT, GRAB, PINCH), same test set", "",
            "| Method | Recall ↑ | Precision ↑ | F1 ↑ | False triggers per minute ↓ |", "|---|---|---|---|---|"]
    for n, v in s["rules"].items():
        t = v["test"]
        out.append(f"| Hand-tuned rules, {n} | {t['recall']:.3f} | {t['precision']:.3f} | {t['f1']:.3f} | {t['false_per_min']:.2f} |")
    for m in MODELS:
        v = s["online"][m]
        out.append(f"| {NAME[m]} | {f(v['control_recall'])} | {f(v['control_precision'])} | {f(v['control_f1'])} | "
                   f"{f(v['control_false_per_min'], 2)} |")
    out += ["", "### Single clips, start and end given (16 gestures)", "", "| Model | Accuracy ↑ | Macro F1 ↑ |", "|---|---|---|"]
    out += [f"| {NAME[m]} | {f(v['acc'])} | {f(v['f1'])} |" for m, v in s["isolated"].items()]
    out += ["", "### Ablation, single clips", "", "| Change | Training clips | Macro F1 |", "|---|---|---|"]
    text = dict(noaug="no augmentation", mirror="plus left-right mirror", novel="no movement features",
                share25="25% of the training recordings", share10="10% of the training recordings")
    out += [f"| {NAME[k.split('_')[1]]}, {text[k.split('_')[0]]} | {v['n_train']} | {f(v['f1'])} |" for k, v in s["ablation"].items()]
    (RES / "tables.md").write_text("\n".join(out) + "\n")


def fig_online(s):
    rows = [(NAME[m], *s["online"][m]["ji"], True, m) for m in MODELS] + [(n, v[2], 0, False, n) for n, v in PAPERS.items()]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for i, (n, v, sd, ours, m) in enumerate(rows):
        c = BLUE if ours else GREY
        ax.plot([0.5, v], [i, i], color="#e7e7e7", lw=1.2, zorder=1)
        if ours:
            ax.plot([x["test"]["ji"] for x in load("online", "main", m)], [i] * s["online"][m]["n"], "o", ms=4, color=c, alpha=.35)
        ax.plot(v, i, "o", ms=9, color=c, mec="white", mew=1.5, zorder=3)
        right = max([v] + [x["test"]["ji"] for x in load("online", "main", m)]) if ours else v
        ax.text(right + .012, i, f"{v:.2f}", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(.5, .92)
    ax.set_xlabel("Jaccard index on the official test set (small dots: single seeds)")
    ax.set_title("Finding and naming 16 gestures in continuous recordings")
    ax.plot([], [], "o", color=BLUE, label="this project")
    ax.plot([], [], "o", color=GREY, label="published")
    ax.legend(loc="lower right")
    ax.tick_params(length=0)
    fig.savefig(FIG / "1_online_jaccard.png")
    plt.close(fig)


def fig_rules(s):
    r = s["rules"]
    rows = [("Rules, as shipped", r["as shipped"]["test"], 0), ("Rules, tuned on train", r["tuned on train"]["test"], 0)]
    rows += [(NAME[m], {k: s["online"][m]["control_" + k][0] for k in ("f1", "false_per_min")}, 1) for m in MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for ax, k, title, d in ((axes[0], "f1", "F1 score (higher is better)", 2),
                            (axes[1], "false_per_min", "False triggers per minute (lower is better)", 1)):
        v = [x[1][k] for x in rows]
        ax.barh(range(len(rows)), v, height=.62, color=[BLUE if x[2] else ORANGE for x in rows])
        for i, x in enumerate(v):
            ax.text(x + max(v) * .02, i, f"{x:.{d}f}", va="center")
        ax.set_xlim(0, max(v) * 1.15)
        ax.set_title(title, fontsize=10.5)
        ax.set_yticks(range(len(rows)), [x[0] for x in rows])
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(FIG / "2_rules_vs_learned.png")
    plt.close(fig)


def fig_delay(s):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for m in MODELS:
        r = load("online", "main", m)
        x = np.array([p["commit"] for p in r[0]["tradeoff"]]) * 50.7 / 1000        # 19.7 frames a second
        ax.plot(x, np.mean([[p["ji"] for p in q["tradeoff"]] for q in r], 0), "-o", ms=5, lw=2, color=LINES[m], label=NAME[m])
    ax.grid(axis="y")
    ax.set_xlabel("Seconds of the gesture seen before it is named")
    ax.set_ylabel("Jaccard index")
    ax.set_title("Waiting a little longer buys accuracy")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "3_delay_vs_accuracy.png")
    plt.close(fig)


def fig_classes(s):
    m = np.array([[np.mean([r["per_class"][c]["ji"] for r in load("online", "main", k)]) for c in CLASSES] for k in MODELS])
    order = np.argsort(-m.mean(0))
    fig, ax = plt.subplots(figsize=(9, 2.9))
    ax.imshow(m[:, order], cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#6aabf1", "#0e3d7e"]),
              vmin=.3, vmax=1, aspect="auto")
    for i in range(m.shape[0]):
        for j, k in enumerate(order):
            ax.text(j, i, f"{m[i, k]:.2f}"[1:] if m[i, k] < 1 else "1", ha="center", va="center", fontsize=8.5,
                    color="white" if m[i, k] > .68 else "#191919")
    ax.set_xticks(range(16), [CLASSES[k] for k in order], rotation=40, ha="right", color="#191919")
    ax.set_yticks(range(len(MODELS)), [NAME[k] for k in MODELS])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Jaccard index for each gesture")
    fig.savefig(FIG / "4_per_gesture.png")
    plt.close(fig)


def fig_timeline():
    ck = best_checkpoint(RES / "online").stem
    run = json.loads((RES / "online" / f"{ck}.json").read_text())
    setting = json.loads((RES / "rules.json").read_text())["tuned on train"]["setting"]
    # first test recording that has both swipes and a grab or pinch, so all four commands can show up
    seqs = load_split("test")
    s = next(q for q in seqs if {"LEFT", "RIGHT"} & {g[0] for g in q["gestures"]} and {"GRAB", "PINCH"} & {g[0] for g in q["gestures"]})
    rows = [("Truth", s["gestures"], AQUA), (NAME[run["model"]], run["events"][str(s["id"])], BLUE),
            ("Rules, tuned", run_rules([s], setting)[s["id"]], ORANGE)]
    fig, ax = plt.subplots(figsize=(9, 2.3))
    for i, (n, ev, c) in enumerate(rows):
        edge = -9
        for e in ev:
            a, b = s["t"][e[1]] - s["t"][0], s["t"][min(e[2] + 1, len(s["t"]) - 1)] - s["t"][0]
            ax.barh(i, max(b - a, .12), left=a, height=.34, color=c)
            if a > edge:
                ax.text(a, i + .36, e[0], fontsize=7.5, va="center")
                edge = a + .13 * len(e[0]) * (s["t"][-1] - s["t"][0]) / 22
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.set_ylim(2.65, -.4)
    ax.set_xlim(0, s["t"][-1] - s["t"][0])
    ax.set_xlabel("Seconds")
    ax.tick_params(length=0)
    ax.set_title(f"One test recording (number {s['id']})")
    fig.savefig(FIG / "5_example_recording.png")
    plt.close(fig)


def fig_confusion():
    r = load("isolated", "main", "tcn") + load("isolated", "main", "mlp")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, m in zip(axes, ("mlp", "tcn")):
        runs = [q for q in r if q["model"] == m]
        c = sum(confusion_matrix(q["true"], q["pred"], labels=range(16)) for q in runs) / (36 * len(runs)) * 100
        ax.imshow(c, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#6aabf1", "#0e3d7e"]), vmin=0, vmax=100)
        for i in range(16):
            for j in range(16):
                if c[i, j] >= .5:
                    ax.text(j, i, f"{c[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if c[i, j] > 45 else "#191919")
        ax.set_xticks(range(16), CLASSES, rotation=60, ha="right", fontsize=8, color="#191919")
        ax.set_yticks(range(16), CLASSES, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(NAME[m], fontsize=10.5)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    fig.savefig(FIG / "6_confusion_single_clips.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    s = summarise()
    tables(s)
    fig_online(s)
    fig_rules(s)
    fig_delay(s)
    fig_classes(s)
    fig_timeline()
    fig_confusion()
    print((RES / "tables.md").read_text())
