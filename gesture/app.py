"""Local web demo: replay test recordings, or use a webcam. Run `uv run python -m gesture.app`."""
import argparse
import functools
import json
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import onnxruntime as ort

from .data import CLASSES, DATA, ROOT, features, load_split
from .online import Decoder, decode
from .rules import run_rules

WEB, RESULTS = ROOT / "web", ROOT / "results"
EXPORT = json.loads((RESULTS / "export.json").read_text())
SESSION = ort.InferenceSession(str(RESULTS / "gesture.onnx"), providers=["CPUExecutionProvider"])
RULES = json.loads((RESULTS / "rules.json").read_text())["tuned on train"]["setting"]
TYPES = {".html": "text/html; charset=utf-8", ".png": "image/png", ".json": "application/json"}


def predict(x):
    z = SESSION.run(None, {"features": x[None].astype(np.float32)})[0][0]
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@functools.lru_cache(maxsize=1)
def test_set():
    return {s["id"]: s for s in load_split("test")}


@functools.lru_cache(maxsize=32)
def replay(sid):
    """Everything the page needs for one test recording, computed now by the exported model."""
    s = test_set()[sid]
    prob = predict(s["x"])
    j = s["joints"] - np.median(s["joints"][:, 0], axis=0)
    return dict(id=sid, t=(s["t"] - s["t"][0]).round(3).tolist(), joints=j.round(4).reshape(len(j), -1).tolist(),
                truth=s["gestures"], model=decode(prob, **EXPORT["decoder"]), rules=run_rules([s], RULES)[sid],
                top=[[CLASSES[int(p[1:].argmax())], round(float(p[1:].max()), 3), round(float(1 - p[0]), 3)] for p in prob])


class Live:
    """One webcam session: keeps the last frames and the decoder state."""
    def __init__(self):
        self.t, self.joints, self.decoder = [], [], Decoder(**EXPORT["decoder"])

    def frame(self, t, joints):
        if self.t and t - self.t[-1] > 0.5:          # the hand was out of view: start again
            self.__init__()
        self.t = (self.t + [t])[-EXPORT["window"]:]
        self.joints = (self.joints + [joints])[-EXPORT["window"]:]
        x = features(np.array(self.t), np.array(self.joints).reshape(-1, 21, 3))
        p = predict(np.repeat(x, 2, 0) if len(x) == 1 else x)[-1]     # the exported model wants two frames or more
        fired, _ = self.decoder.step(p)
        return dict(fired=fired, open=round(float(1 - p[0]), 3), name=CLASSES[int(p[1:].argmax())],
                    p=round(float(p[1:].max()), 3))


LIVE = Live()


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/info":
            ids = [dict(id=i, names=[g[0] for g in s["gestures"]]) for i, s in test_set().items()]
            figures = sorted(p.name for p in (ROOT / "figures").glob("*.png"))
            return self.send(dict(model=EXPORT, recordings=ids, figures=figures))
        if path.startswith("/api/replay/"):
            sid = path.rsplit("/", 1)[1]
            if sid.isdigit() and int(sid) in test_set():
                return self.send(replay(int(sid)))
        for folder, prefix in ((ROOT / "figures", "/figures/"), (WEB, "/")):
            file = folder / (path[len(prefix):] or "index.html")
            if path.startswith(prefix) and file.is_file() and file.resolve().parent == folder.resolve():
                return self.send(file.read_bytes(), TYPES.get(file.suffix, "application/octet-stream"))
        self.send(dict(error="not found"), code=404)

    def do_POST(self):
        global LIVE
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        if self.path == "/api/reset":
            LIVE = Live()
            return self.send({})
        if self.path == "/api/frame" and len(body.get("joints", [])) == 63:
            return self.send(LIVE.frame(float(body["t"]), body["joints"]))
        self.send(dict(error="bad request"), code=400)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    if not (DATA / "test_annotations_fixed.txt").exists():
        subprocess.run([sys.executable, "-m", "gesture.download"], check=True)
    test_set()
    url = f"http://localhost:{a.port}"
    print(f"Touch-free demo at {url}  (Ctrl+C stops it)")
    if not a.no_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
