"""Get SHREC'22 from the organisers' own repository and unpack it into data/ (about 60 MB)."""
import argparse
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from .data import DATA

REPO = "https://github.com/univr-vips/Shrec22"
COMMIT = "026e178dca91bfb14f110253ceb10d19c679a306"   # the version used for the results in this repo

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DATA))
    data = Path(p.parse_args().data)
    data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "Shrec22"
        subprocess.run(["git", "clone", "--depth", "1", REPO, str(src)], check=True)
        got = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        if got.stdout.strip() != COMMIT:
            print("Note: the organisers have updated their files since these results were made.")
        for name in ("training_set.zip", "test_set.zip"):
            with zipfile.ZipFile(src / name) as z:
                z.extractall(data)
        shutil.copy(src / "test_annotations_fixed.txt", data)
        shutil.copytree(src / "participants_results", data / "participants_results", dirs_exist_ok=True)
    n = [len(list((data / d).glob("[0-9]*.txt"))) for d in ("training_set", "test_set")]
    print(f"Ready: {n[0]} training and {n[1]} test recordings in {data}")
