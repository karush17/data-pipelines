
import logging
import argparse

from pathlib import Path
from utils import Config
from ingest import run_ingest
from dedup import dedup_parquets
from scrub import run_scrub
from tokenize_pack import run_pack


# ingest -> dedup -> scrub -> tokenize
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
    run_ingest(cfg)
    logging.info("completed ingestion.")
    keep = dedup_parquets(directory.iterdir(), cfg)
    logging.info("completed deduplication.")
    print(f"kept {len(keep)} docs")
    run_scrub(cfg)
    logging.info("completed scrubbing.")
    packs = run_pack(cfg)
    logging.info("completed tokenization.")
    for k, v in packs.items():
        print(k, v)

