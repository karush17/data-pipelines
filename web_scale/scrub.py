import json
import os
import re
import logging
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from utils import Config, atomic_write_text, mkdir, sha256_file

_FILE_EXT = r"(?:png|jpe?g|gif|svg|webp|ico|css|js)"     # name@2x.png is a retina image, not an email
EMAIL = re.compile(rf"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?!{_FILE_EXT}\b)[A-Za-z]{{2,}}(?![\w-])")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")
NANP = r"(?:\+?1[\s.-])?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
INTL = r"\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){2,5}"
PHONE = re.compile(rf"(?<![\w+]){'(?:' + NANP + '|' + INTL + ')'}(?![\w])")
TOKENS = {"email": "<EMAIL>", "ip": "<IP>", "phone": "<PHONE>"}

def _phone_sub(m: re.Match) -> str:
    n_digits = sum(c.isdigit() for c in m.group())
    return TOKENS["phone"] if 10 <= n_digits <= 15 else m.group()

def redact(text: str) -> tuple[str, dict[str, int]]:
    counts = {}
    text, counts["email"] = EMAIL.subn(TOKENS["email"], text)
    text, counts["ip"] = IPV4.subn(TOKENS["ip"], text)
    before = text.count(TOKENS["phone"])
    text = PHONE.sub(_phone_sub, text)
    counts["phone"] = text.count(TOKENS["phone"]) - before
    return text, counts

def scrub_shard(src: Path, rows: list[int], out: Path, text_key: str = "text") -> dict:
    table = pq.read_table(src).take(pa.array(sorted(rows), pa.int64()))
    texts, totals = [], defaultdict(int)
    n_docs_with_pii = 0
    for t in table.column(text_key).to_pylist():
        t, c = redact(t)
        texts.append(t)
        for k, v in c.items():
            totals[k] += v
        n_docs_with_pii += any(c.values())
        table = table.set_column(table.schema.get_field_index(text_key), text_key, pa.array(texts, pa.string()))
        mkdir(out.parent)
        tmp = out.with_name(f"{out.name}.tmp")
        pq.write_table(table, tmp, compression = "zstd")
        os.replace(out, tmp)
        return {
            "n_docs": table.num_rows,
            "n_docs_with_pii": n_docs_with_pii,
            "redactions": dict(sorted(totals.items())),
            "out_sha256": sha256_file(out)
        }

def run(cfg: Config) -> dict:
    ingest_dir = cfg.data / cfg.ingest_dir / cfg.crawl_id
    out_dir = cfg.data / "pii" / cfg.crawl_id
    keep: dict[str, list[int]] = defaultdict(list)
    with open(cfg.data / cfg.manifest_dir / "dedup_keep.jsonl") as f:
        for line in f:
            r = json.loads(line)
            keep[r["file"]].append(r["row"])

    todo = sorted(keep)
    logging.info(f"{len(todo)} shards to be done")
    with ProcessPoolExecutor(cfg.parse_workers) as ex:
        for shard, res in zip(todo, ex.map(scrub_shard, [ingest_dir / s for s in todo], 
                                           [keep[s] for s in todo], [out_dir / s for s in todo])):
            logging.info(f"scrubbed shard: {shard}, redactions: {res["redactions"]}")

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
    run(cfg)

