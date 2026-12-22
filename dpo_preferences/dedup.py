import os
import logging
import argparse

import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from itertools import repeat
from concurrent.futures import ProcessPoolExecutor
from datasketch import LeanMinHash, MinHashLSH
from manifest import DedupManifest
from utils import MINHASH_SCHEME, MINHASH_SEED, Config, process_parquets, sha256_file
from typing import Iterable

BATCH = 2
LSH_PARAMS = (16, 8)

def sig_dir(cfg: Config) -> Path:
    return cfg.data / "dedup_sig" / f"k_s{MINHASH_SEED}"

def shard_signatures(path: Path, cfg: Config, text_key: str) -> Path:
    """Worker: compute one shard's signatures and cache them atomically. No shared state."""
    n = pq.ParquetFile(path).metadata.num_rows
    batches = range(0, n, BATCH)
    for st_idx in batches:
        out = sig_dir(cfg) / f"{path.stem}_{st_idx}.npz"
        if not out.exists():
            exact, hv, has = process_parquets(path, [text_key], text_key, st_idx, st_idx + BATCH, cfg.num_perm, cfg.n_gram)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.stem}_{st_idx}.tmp.npz")
            np.savez(tmp, exact=np.array(exact), hv=hv, has=has)
            os.replace(tmp, out)
        yield out

def dedup_parquets(
        path: Path | str,
        cfg: Config,
        text_key: str = "prompt",
) -> list[dict]:
    manifest = DedupManifest(cfg)

    # 1. per-shard signature paths loaded lazily from batches
    paths = [p for p in shard_signatures(path, cfg, text_key)]

    # 2. global pass over ALL shards, always (dedup is global), from the cache, in sorted order
    lsh = MinHashLSH(num_perm=cfg.num_perm, params=LSH_PARAMS)
    exact_seen: dict[str, int] = {}
    signatures: list[LeanMinHash | None] = []
    is_exact_dup: list[bool] = []
    row_ids: list[tuple[Path, int]] = []
    for path in paths:
        z = np.load(path)
        for row, (exact_hash, hv, has) in enumerate(zip(z["exact"], z["hv"], z["has"])):
            g = len(signatures)
            row_ids.append((path, row))
            dup = str(exact_hash) in exact_seen
            is_exact_dup.append(dup)
            if dup or not has:
                signatures.append(None)
                if not dup:
                    exact_seen[str(exact_hash)] = g
                continue
            exact_seen[str(exact_hash)] = g
            m = LeanMinHash(seed=MINHASH_SEED, hashvalues=hv, scheme=MINHASH_SCHEME)
            signatures.append(m)
            lsh.insert(str(g), m)
    manifest.log(f"indexed {len(signatures)} prompts.")

    parent = list(range(len(signatures)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # 3. filter candidates from ALL bands via query(); each pair checked once (b > a)
    for a, sig in enumerate(signatures):
        if sig is None:
            continue
        for b in sorted(int(k) for k in lsh.query(sig) if int(k) > a):
            if sig.jaccard(signatures[b]) >= cfg.threshold:
                union(a, b)

    # 4. update manifest, log and cleanup
    keep = [{"file": row_ids[g][0].name, "row": row_ids[g][1], "global_idx": g,
             "key": f"{row_ids[g][0].stem}_{row_ids[g][1]}"}
            for g in range(len(signatures)) if not is_exact_dup[g] and find(g) == g]
    manifest.write_keep(keep)
    manifest.log(f"kept {len(keep)} / {len(signatures)} prompts -> {manifest.keep_path}")
    manifest.dump_log()
    return keep


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    directory = Path(cfg.data).resolve() / "hh_dataset.parquet"
    keep = dedup_parquets(directory, cfg)
    print(f"kept {len(keep)} docs")

