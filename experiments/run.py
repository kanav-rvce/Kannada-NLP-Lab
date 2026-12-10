
"""Train all Phase 2–5 models and produce the evaluation and inference outputs."""

import os
import subprocess
import sys

from .corpus import ROOT, SEED

PHASES = ("benchmarks", "embeddings", "ngrams", "neural", "ner", "classification", "demo")


if __name__ == "__main__":
    environment = dict(os.environ, PYTHONHASHSEED=str(SEED), PYTHONIOENCODING="utf-8")
    for module in PHASES:
        print(f"Running {module}", flush=True)
        args = ["examples"] if module == "demo" else []
        subprocess.run([sys.executable, "-m", f"experiments.{module}", *args],
                       check=True, cwd=ROOT, env=environment)
