# Touch-free: learned hand gestures for presentation control

My earlier presentation demo recognises one hand with hand-tuned rules. This project replaces the rules with
sequence models trained in PyTorch and measures how much that helps, on continuous recordings where most of the
time no gesture is happening.

![Jaccard index on the test set](figures/1_online_jaccard.png)

## Run it

You need [uv](https://docs.astral.sh/uv/) and git.

```bash
uv run python -m gesture.app        # web demo at http://localhost:8000 (downloads the data the first time, about 60 MB)
```

Pick a test recording: the hand moves in 3D, and three rows show the truth, the model and the old rules.
LEFT and RIGHT turn the slides. **Use my webcam** runs the same model on your own hand; see "Limits".

Everything else:

```bash
uv run python -m gesture.download          # data from the organisers' repository into data/
uv run pytest                              # tests, including the check against the published result table
uv run python -m gesture.train_isolated    # experiment 1: single clips (5 models x 5 seeds)
uv run python -m gesture.train_online      # experiment 2: continuous recordings (5 models x 3 seeds)
uv run python -m gesture.eval_rules        # the rule baseline
uv run python -m gesture.export            # model with the best mean validation score -> ONNX, with speed test
uv run python -m gesture.figures           # tables and figures from results/
uv run python -m gesture.errors            # what gets confused with what, and why RIGHT is sometimes named LEFT
```

A quick check of the training code, once the data is there: `uv run python -m gesture.train_online --models tcn --seeds 1031 --steps 200 --tag quick`.
No GPU is needed. On one CPU core a full online run takes 2 to 5 minutes, depending on the model.

## What is where

| File | What it does |
|---|---|
| `gesture/data.py` | reads SHREC'22, keeps 21 of 26 joints, makes 66 features per frame, splits by recording |
| `gesture/augment.py` | rotation, stretch, speed change, lost frames, noise, mirror |
| `gesture/models.py` | MLP, LSTM, GRU, causal TCN, causal Transformer |
| `gesture/online.py` | probabilities to gestures, and the SHREC'22 score |
| `gesture/rules.py` | the old demo's rules in Python (baseline) |
| `gesture/app.py`, `web/` | the web demo |
| `results/` | every run as JSON, `tables.md`, the exported model |

## Data

SHREC 2022 track on online detection of heterogeneous gestures, University of Verona:
<https://univr-vips.github.io/Shrec22/>. 288 recordings from a HoloLens 2, 16 gestures, 144 recordings for training and
144 for testing. The page invites further research use and asks for a citation of Emporio et al., 2022. The data is not copied
into this repository.

## How results were made

- The official test set stays apart. 20% of the training recordings are held out for early stopping and for the
  three decoder settings. Seeds are 1031 to 1035, and each seed also draws a new validation split.
- Short trial runs during development also printed test scores. No model or training setting was changed because of them.
- The score in `gesture/online.py` gives Table 2 of the SHREC'22 paper when it is run on the result files the
  organisers published, so the numbers can be compared.

## Limits

- The webcam mode is experimental. The model was trained on HoloLens hands seen from behind; the page converts MediaPipe
  points to that view, but no accuracy was measured on webcam video.
- The dataset page and paper do not say how many people were recorded or whether anyone is in both halves.

## Where things came from

- The rules in `gesture/rules.py` are rewritten from `app/static/present.html` in my own repository
  [Generative-AI](https://github.com/ErwinHe7/Generative-AI) (MIT), made for another course. Nothing else is reused from it.
- The code was written with a coding agent (Claude Code). The commits say so.

## Results

All numbers are in [results/tables.md](results/tables.md). In short: on the four control commands the learned models reach F1 0.82 to 0.86, the re-tuned rules 0.22.
On all 16 gestures the TCN has the best Jaccard index on the test set (0.76). Validation put the Transformer first by a hair, so the demo ships that one (0.71).

| ![](figures/2_rules_vs_learned.png) | ![](figures/4_per_gesture.png) |
|---|---|
