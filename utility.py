"""Common model loading, storage and training instrumentation for one GPU."""
import hashlib
import json
import os
from pathlib import Path

CONFIG = json.loads(Path("training.json").read_text())
RUNS_DIR = Path(os.environ.get("RUNS_DIR", "runs"))


def config_hash():
    """SHA-256 of config files; detects drift between training and evaluation."""
    h = hashlib.sha256()
    for name in ("runtime.json", "training.json"):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, value, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for obj in value if lines else [value]:
            f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)
