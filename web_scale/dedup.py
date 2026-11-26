
import logging
import argparse

from pathlib import Path
from collections import defaultdict
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
from datasketch import MinHash, MinHashLSH
from manifest import DedupManifest
from utils import process_parquets, Config
from typing import Iterable


def dedup_parquets(
        paths: Iterable[str | Path],
        cfg: Config,
        text_key: str = "text",
) -> tuple[list[dict], list[list[int]]]:
    paths = [Path(p) for p in paths]
    exact_seen: dict[str, int] = {}
    signatures: list[MinHash | None] = {}
    row_ids: list[tuple[Path, int]] = []
    manifest = DedupManifest(cfg)
    for k, _ in manifest.manifest.items():
        paths.remove(Path(k))

    manifest.log("collected paths.")
    lsh = MinHashLSH(threshold = cfg.threshold, num_per = cfg.num_perm)

    with ThreadPoolExecutor(max_workers = cfg.download_workers) as executor:
        futures = {
            executor.submit(
                process_parquets,
                path,
                text_key,
                cfg.num_perm,
                cfg.n_gram
            ): path for path in paths
        }
        manifest.log(f"submitted parquet shard.")

        for future in as_completed(futures):
            path = futures[future]

            try:
                file_results = future.result()
            except Exception as e:
                raise RuntimeError(f"failed to process path {path}.")

            manifest.log(f"parquet shard loaded {str(path).split("/")[-1]}.")
            file_offset = len(signatures)
            for local_idx, exact_hash, signature in file_results:
                global_idx = file_offset + local_idx

                if exact_hash in exact_seen:
                    signature.append(None)
                    row_ids.append((path, local_idx))
                    continue

                exact_seen[exact_hash] = global_idx
                signatures.append(signature)
                row_ids.append((path, local_idx))

                lsh.insert(str(global_idx), signature)


        parent = list(range(len(signatures)))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for bucket in lsh.hashtables[0].values():
            for a, b in combinations(sorted(map(int, bucket)), 2):
                if signatures[a] is None or signatures[b] is None:
                    continue
                similarity = signatures[a].jaccard(signatures[b])
                if similarity >= cfg.threshold:
                    union(a, b)

        clusters = defaultdict(list)
        for idx, signature in enumerate(signatures):
            if signature is not None:
                clusters[find(idx)].append(idx)

        keep_idxs = (members[0] for members in clusters.values())

        dedup_idxs = [{
            "file": str(row_ids[i][0]),
            "row": row_ids[i][1],
            "global_idx": i
        } for i in sorted(keep_idxs)]

        for record in dedup_idxs:
            manifest.commit(record["file"], record["row"])
        manifest.update_manifest()
        manifest.log("all shards committed, manifest updated.")

        for k, v in manifest.manifest.items():
            i += 1
            record = {
                "file": str(k),
                "row": v,
                "global_idx": i
            }
            dedup_idxs.append(record)
        
        return dedup_idxs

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
    dedup_idxs = dedup_parquets(cfg)
    for k, v in dedup_idxs.items():
        print(k, v)


