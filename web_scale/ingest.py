
import time
import argparse
import logging

from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait

from manifest import Manifest
from download import download_file
from parse import parse_shard, cleanup
from shards import select_shards, shard_id_from_path
from utils import Config, mkdir

def run_ingest(cfg: Config) -> int:
    manifest = Manifest(cfg)
    paths = select_shards(cfg)
    ids = {shard_id_from_path(p): p for p in paths}
    manifest.log("collected ids")

    to_downs = [sid for sid in sorted(ids)]
    to_parse = [sid for sid in sorted(ids)]
    if manifest.is_manifest():
        raw, ingest = manifest.get_manifest()
        for sid in list(raw.keys()):
            to_downs.remove(sid)
        for sid in list(ingest.keys()):
            to_parse.remove(sid)

    raw_dir = cfg.data / "raw" / cfg.crawl_id
    ingest_dir = cfg.data / "ingest" / cfg.crawl_id
    mkdir(raw_dir)
    mkdir(ingest_dir)
    pending = {}
    n_downloaded, n_parsed, n_failed = 0, 0, 0
    to = time.time()

    with ThreadPoolExecutor(cfg.download_workers) as dl, ProcessPoolExecutor(cfg.parse_workers) as cpu:
        for sid in to_downs:
            fut = dl.submit(download_file, cfg.base_url + ids[sid], raw_dir / f"{sid}.warc.wet.gz", cfg)
            manifest.log(f"submitted for download: {sid}")
            pending[fut] = ("download", sid, {"t": time.time()})

        while pending:
            done, _ = wait(pending, return_when = FIRST_COMPLETED)
            for fut in done:
                kind, sid, ctx = pending.pop(fut)
                try:
                    res = fut.result()
                except Exception as e:
                    manifest.log(f"shard failed: {sid}, {type(e).__name__}: {e}")
                    n_failed += 1
                    continue

                if kind == "download":
                    manifest.log(f"downloaded shard: {sid}")
                    raw = raw_dir / f"{sid}.warc.wet.gz"
                    manifest.commit_raw(raw, sid)
                    manifest.log(f"committed downloaded shard: {sid}")
                    pfut = cpu.submit(parse_shard, str(raw), str(ingest_dir / f"{sid}.parquet"))
                    manifest.log(f"submitted for parsing: {sid}")
                    pending[pfut] = ("parse", sid, {"t": time.time(), "dl": res})
                    n_downloaded += 1
                    manifest.update_manifest()
                else:
                    dl_res = ctx["dl"]
                    manifest.log(f"parsed shard: {sid}")
                    manifest.commit_ingest(str(ingest_dir / f"{sid}.parquet"), sid)
                    manifest.log(f"committed parsed shard: {sid}")
                    n_parsed += 1
                    manifest.update_manifest()

        manifest.log(f"end, n_downloaded: {n_downloaded}, n_parsed: {n_parsed}, n_failed: {n_failed}")
        manifest.dump_log()
        # cleanup(raw_dir)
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
    run_ingest(cfg)



