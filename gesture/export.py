"""Export the chosen online model to ONNX, check it against PyTorch, and time one frame on one CPU core."""
import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch

from .data import DATA, N_FEAT, ROOT, load_split
from .models import GestureNet


def load_checkpoint(path):
    c = torch.load(path, weights_only=True)
    model = GestureNet(c["name"], N_FEAT, 17, np.zeros(N_FEAT), np.ones(N_FEAT))
    model.load_state_dict(c["state"])
    return model.eval(), c


def best_checkpoint(folder, tag="main"):
    """Best model by mean validation Jaccard over seeds, then its best seed on validation. No test numbers."""
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob(f"{tag}_*.json"))]
    mean = {m: np.mean([r["val_ji"] for r in runs if r["model"] == m]) for m in {r["model"] for r in runs}}
    name = max(mean, key=mean.get)
    seed = max((r for r in runs if r["model"] == name), key=lambda r: r["val_ji"])["seed"]
    return folder / f"{tag}_{name}_{seed}.pt"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--checkpoint")
    p.add_argument("--window", type=int, default=129,
                   help="frames given to the model for each new frame; 129 covers everything any model can look back on")
    a = p.parse_args()
    torch.set_num_threads(1)
    model, c = load_checkpoint(a.checkpoint or best_checkpoint(ROOT / "results" / "online"))
    torch.backends.mha.set_fastpath_enabled(False)   # the fused attention call has no ONNX version
    path = ROOT / "results" / "gesture.onnx"
    x = torch.tensor(load_split("test", a.data)[0]["x"])[None]
    with torch.no_grad():
        torch.onnx.export(model, (x[:, :a.window],), str(path), input_names=["features"], output_names=["logits"],
                          dynamic_shapes=({1: torch.export.Dim("frames", min=2, max=4096)},), dynamo=True, external_data=False)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    full = sess.run(None, {"features": x.numpy()})[0]
    with torch.no_grad():
        gap = float(np.abs(full - model(x).numpy()).max())
    times = []
    for t in range(a.window, x.shape[1]):            # live use: a new frame arrives, run the last window again
        w = x[:, t - a.window:t].numpy()
        s = time.perf_counter()
        sess.run(None, {"features": w})
        times.append((time.perf_counter() - s) * 1000)
    out = dict(model=c["name"], seed=c["seed"], decoder=c["decoder"], window=a.window, max_logit_gap=gap,
               ms_median=float(np.median(times)), ms_p95=float(np.percentile(times, 95)),
               size_kb=round(path.stat().st_size / 1024))
    (ROOT / "results" / "export.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
