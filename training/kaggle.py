"""Train one model on Kaggle's free T4 from the terminal.

  python training/kaggle.py data                     # create or update the private dataset with train/dev/prompt
  python training/kaggle.py push unsloth/Qwen3.5-0.8B
  python training/kaggle.py status unsloth/Qwen3.5-0.8B
  python training/kaggle.py fetch unsloth/Qwen3.5-0.8B   # GGUF files to .cache/models, logs to benchmarks/runs

Needs the Kaggle CLI signed in (~/.kaggle). The dataset and the notebooks are private.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".cache" / "kaggle"
DATASET = "zor-action-data"


def kaggle(*args):
    print("+ kaggle", " ".join(args), flush=True)
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout.strip() or r.stderr.strip())
    return r


def user():
    r = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True)
    return next(l.split(":", 1)[1].strip() for l in r.stdout.splitlines() if l.strip().startswith("- username"))


def slug(model):
    return "zor-action-" + model.split("/")[-1].lower().replace(".", "-")


def data():
    d = WORK / DATASET
    d.mkdir(parents=True, exist_ok=True)
    for src in ("datasets/train.jsonl", "datasets/dev.jsonl", "schemas/system-prompt.txt"):
        shutil.copy(ROOT / src, d)
    meta = {"title": "zor-action-data", "id": f"{user()}/{DATASET}", "licenses": [{"name": "CC0-1.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    exists = kaggle("datasets", "status", meta["id"]).returncode == 0
    r = kaggle("datasets", "version", "-p", str(d), "-m", "update") if exists else kaggle("datasets", "create", "-p", str(d))
    sys.exit(r.returncode)


def push(model):
    d = WORK / slug(model)
    d.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "training" / "make_notebook.py"), str(d / "train.ipynb"), model], check=True)
    meta = {"id": f"{user()}/{slug(model)}", "title": slug(model), "code_file": "train.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [f"{user()}/{DATASET}"], "competition_sources": [], "kernel_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    sys.exit(kaggle("kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4").returncode)


def fetch(model):
    s = slug(model)
    out = WORK / s / "output"
    if out.exists():
        shutil.rmtree(out)
    r = kaggle("kernels", "output", f"{user()}/{s}", "-p", str(out))
    runs = ROOT / "benchmarks" / "runs" / s
    runs.mkdir(parents=True, exist_ok=True)
    models = ROOT / ".cache" / "models"
    for f in out.rglob("*"):
        if f.suffix == ".gguf":
            shutil.copy(f, models / f"{s}-{f.name}")
            print("model:", models / f"{s}-{f.name}")
        elif f.name in ("train_log.json",) or f.suffix == ".log":
            shutil.copy(f, runs / f.name)
    sys.exit(r.returncode)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "data":
        data()
    elif cmd == "push" and len(sys.argv) == 3:
        push(sys.argv[2])
    elif cmd == "status" and len(sys.argv) == 3:
        sys.exit(kaggle("kernels", "status", f"{user()}/{slug(sys.argv[2])}").returncode)
    elif cmd == "fetch" and len(sys.argv) == 3:
        fetch(sys.argv[2])
    else:
        sys.exit(__doc__)
