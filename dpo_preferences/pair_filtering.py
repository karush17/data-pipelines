import json
import os
import math
import random
import logging
import argparse

from collections import defaultdict
from pathlib import Path
from utils import Config


def length(x):
    return len(x if isinstance(x, str) else json.dumps(x, ensure_ascii = False))

def filter_for_bias(cfg: Config, save_path: Path, manifest: Path) -> None:
    len_threshold = cfg.len_threshold
    rng = random.Random(cfg.seed)

    buckets = defaultdict(lambda: ([], []))
    with open(manifest) as f:
        for line in f:
            r = json.loads(line)
            gap = length(r["chosen"]) - length(r["rejected"])
            if gap == 0:
                buckets["equal"][0].append(r)
                continue
            buckets[int(math.log2(abs(gap)))][gap > 0].append(r)

    out = []
    for name, (shorter, longer) in buckets.items():
        if name == "equal":
            out += shorter
            continue
        k = min(len(shorter), len(longer))
        out += rng.sample(shorter, k) + rng.sample(longer, k)
    rng.shuffle(out)

    with save_path.open("a") as w:
        for line in out:
            w.write(json.dumps(line) + "\n")
            w.flush()
        w.flush()
        os.fsync(w.fileno())


def run_bias_control(cfg: Config, save_path: Path, manifest: Path) -> None:
    logging.info(f"1 shard to process.")
    filter_for_bias(cfg, save_path, manifest)
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True
    )   
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default = "config.yaml")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    manifest = Path(cfg.rate_dir).resolve() / "ratings.jsonl"
    directory = Path(cfg.filter_dir).resolve() / "fitlered.jsonl"
    run_bias_control(cfg, directory, manifest)

