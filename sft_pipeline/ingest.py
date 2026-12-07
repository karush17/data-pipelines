import datetime
import logging
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from typing import List, Dict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from utils import Conversation, Config, save_json, load_json


COLUMNS = ["model", "language", "redacted", "conversation"]

def normalize_shard(ingest_dir: Path, manifest_dir: Path, src: Path, shard_id: str) -> List[Dict]:
    pf = pq.ParquetFile(src)
    shard_data = []
    manifest = {"stage": "ingestion", "last_idx": 0}
    manifest_dir = manifest_dir / f"{shard_id}_manifest.json"
    last_idx = 0
    if manifest_dir.is_file():
        manifest = load_json(manifest_dir)
        if manifest["stage"] != "ingestion":
            raise RuntimeError(f"incorrect stage {manifest["stage"]} in manifest.")
        last_idx = manifest["last_idx"]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ingest_dir / f"{shard_id}_{timestamp}.json"
    current_start = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        rg_end = current_start + rg_rows

        if rg_end <= last_idx:
            current_start = rg_end
            continue

        table = pf.read_row_group(rg, columns = COLUMNS)
        if current_start < last_idx:
            table = table.slice(offset = last_idx - current_start)

        for _, sample in enumerate(table.to_pylist()):
            conversation = Conversation(**sample)
            conversation.compute_turns()
            shard_data.append(conversation.get_dict())

        current_start = rg_end
        manifest["last_idx"] = current_start
        save_json(manifest_dir, manifest)
        save_json(out_dir, shard_data)

    return {
        "sid": shard_id,
        "processed": current_start - last_idx,
        "cached": last_idx
    }


def run_ingest(cfg: Config) -> None:
    src_dir = cfg.data_dir.resolve()
    files = [p for p in src_dir.iterdir() if p.is_file()]
    shards = [p.name for p in files]

    logging.info(f"{len(shards)} shards to be done")
    with ProcessPoolExecutor(cfg.parse_workers) as ex:
        for sid, res in zip(shards, ex.map(normalize_shard,
                                                        [cfg.ingest_dir] * len(shards),
                                                        [cfg.manifest_dir] * len(shards),
                                                        files,
                                                        [s for s in shards])):
            logging.info(f"sid: {sid}, processed rows: {res["processed"]}, cached: {res["cached"]}")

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
    run_ingest(cfg)

