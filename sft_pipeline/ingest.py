import json
import logging
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from typing import List, Dict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from utils import Conversation, Config, save_json, load_json, mkdir


def normalize_shard(cfg: Config, shard_id: str, last_idx: int, src: Path) -> List[Dict]:
    pf = pq.ParquetFile(src)
    shard_data = []
    manifest = {}
    manifest_dir = cfg.manifest_dir.resolve() / f"{shard_id}_manifest.json"
    out_dir = cfg.ingest_dir.resolve() / f"{shard_id}.json"
    current_start = 0
    for rg in range(pf.num_row_groups):
        rg_rows = pf.metadata.row_group(rg).num_rows
        rg_end = current_start + rg_rows

        if rg_end <= last_idx:
            current_start = rg_end
            continue

        table = pf.read_row_group(rg)
        if current_start < last_idx:
            table = table.slice(offset = last_idx - current_start).to_pylist()

        for _, sample in enumerate(table):
            conversation = Conversation(**sample)
            conversation.comput_turns()
            shard_data.append(conversation.get_dict())

        current_start = rg_end
        manifest["last_idx"] = current_start
        save_json(manifest, manifest_dir)
        save_json(shard_data, out_dir)

    return {
        "sid": shard_id,
        "processed": current_start - last_idx,
        "cached": last_idx
    }


def run_ingest(cfg: Config) -> None:
    mkdir(cfg.ingest_dir)
    mkdir(cfg.manifest_dir)
    src_dir = cfg.data_dir.resolve() / "data"
    files = [p for p in src_dir.iter_dir() if p.is_file()]
    shards = [p.name for p in files]
    last_idxs = [load_json(cfg.manifest_dir.resolve() / f"{sid}_manifest.json")["last_idx"] for sid in shards]

    logging.info(f"{len(shards)} shards to be done")
    with ProcessPoolExecutor(cfg.parse_workers) as ex:
        for sid, last_idx, res in zip(shards, last_idxs, ex.map(normalize_shard, cfg,
                                                                [s for s in shards],
                                                                [idx for idx in last_idxs],
                                                                [src_dir / f for f in files])):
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

