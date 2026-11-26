
import os
import logging
import argparse

import numpy as np
from pathlib import Path
from itertools import repeat
from concurrent.futures import ProcessPoolExecutor
from datasketch import LeanMinHash, MinHashLSH
from manifest import DedupManifest
from utils import MINHASH_SCHEME, MINHASH_SEED, Config, process_parquets, sha256_file
from typing import Iterable

LSH_PARAMS = (16, 8)

def sig_dir(cfg: Config) -> Path:
    return cfg.data / "dedup_sig" / cfg.crawl_id / f"k{cfg.n_gram}_p{cfg.num_perm}_s{MINHASH_SEED}"

def shard_signatures(path: Path, cfg: Config, text_key: str) -> Path:
    """Worker: compute one shard's signatures and cache them atomically. No shared state."""
    out = sig_dir(cfg) / f"{path.stem}.npz"
    if not out.exists():
        exact, hv, has = process_parquets(path, [text_key], text_key, cfg.num_perm, cfg.n_gram)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.stem}.tmp.npz")
        np.savez(tmp, exact=np.array(exact), hv=hv, has=has)
        os.replace(tmp, out)
    return out

def dedup_parquets(
        paths: Iterable[str | Path],
        cfg: Config,
        text_key: str = "text",
) -> list[dict]:
    paths = sorted(Path(p) for p in paths if Path(p).suffix == ".parquet")
    manifest = DedupManifest(cfg)

    # 1. per-shard signatures, in parallel; skip shards already cached
    todo = [p for p in paths if not manifest.is_done(p.stem)]
    manifest.log(f"{len(paths)} shards, {len(paths) - len(todo)} cached, {len(todo)} to hash.")
    with ProcessPoolExecutor(max_workers=cfg.parse_workers) as executor:
        for path, out in zip(todo, executor.map(shard_signatures, todo, repeat(cfg), repeat(text_key))):
            manifest.commit(path.stem, {"sig_path": str(out), "sha256": sha256_file(out)})
            manifest.update_manifest()
            manifest.log(f"signatures cached {path.name}.")

    # 2. global pass over ALL shards, always (dedup is global), from the cache, in sorted order
    lsh = MinHashLSH(num_perm=cfg.num_perm, params=LSH_PARAMS)
    exact_seen: dict[str, int] = {}
    signatures: list[LeanMinHash | None] = []
    is_exact_dup: list[bool] = []
    row_ids: list[tuple[Path, int]] = []
    for path in paths:
        z = np.load(manifest.manifest[path.stem]["sig_path"])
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
    manifest.log(f"indexed {len(signatures)} docs.")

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
    keep = [{"file": row_ids[g][0].name, "row": row_ids[g][1], "global_idx": g}
            for g in range(len(signatures)) if not is_exact_dup[g] and find(g) == g]
    manifest.write_keep(keep)
    manifest.log(f"kept {len(keep)} / {len(signatures)} docs -> {manifest.keep_path}")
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
    directory = Path(cfg.data) / cfg.ingest_dir / cfg.crawl_id
    keep = dedup_parquets(directory.iterdir(), cfg)
    print(f"kept {len(keep)} docs")

