import re
import logging
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from typing import List, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from utils import Config, save_json, load_json


COLUMNS = ["conversation_id", "model", "language", "redacted", "conversation"]

_FILE_EXT = r"(?:png|jpe?g|gif|svg|webp|ico|css|js)"     # name@2x.png is a retina image, not an email
EMAIL = re.compile(rf"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?!{_FILE_EXT}\b)[A-Za-z]{{2,}}(?![\w-])")
IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")
NANP = r"(?:\+?1[\s.-])?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
INTL = r"\+\d{1,3}(?:[\s.-]?\(?\d{1,4}\)?){2,5}"
PHONE = re.compile(rf"(?<![\w+]){'(?:' + NANP + '|' + INTL + ')'}(?![\w])")
TOKENS = {"email": "<EMAIL>", "ip": "<IP>", "phone": "<PHONE>"}
ERROR_MARKERS = ("NETWORK ERROR DUE TO HIGH TRAFFIC", "(error_code:")
_TERMINAL = tuple('.!?…"\')]}>*`:;' + '。！？」』）')

def update_dict(old_dict, new_dict):
    for k, v in new_dict.items():
        old_dict[k] = old_dict.get(k, 0) + v
    return old_dict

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

def redact_batch(batch: list[dict]) -> tuple[list[dict], dict]:
    counts = {}
    for row in batch:
        for message in row["conversation"]:
            if isinstance(message.get("content"), str):
                message["content"], new_counts = redact(message["content"])
                update_dict(counts, new_counts)
    return batch, counts

def _role(turn: dict) -> str:
    return (turn.get("role") or "").strip().lower()

def is_correct_order(conversation: list[dict]) -> bool:
    if not conversation:
        return False
    roles = [_role(t) for t in conversation]
    if len(roles) % 2:
        return False
    return all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles))

def drop_incorrect_order(batch: list[dict]) -> tuple[list[dict], dict]:
    kept = [row for row in batch if is_correct_order(row.get("conversation"))]
    return kept, {"incorrect_order": len(batch) - len(kept)}

def asst_text_ok(text: str) -> bool:
    if not isinstance(text, str):
        return False
    text = text.strip()
    if not text:
        return False
    if any(m in text for m in ERROR_MARKERS):
        return False
    if text.count("```") % 2:
        return False
    return True

def is_complete(conversation: list[dict]) -> bool:
    asst = [t for t in conversation if _role(t) == "assistant"]
    if not asst or not all(asst_text_ok(t.get("content")) for t in asst):
        return False
    if not asst[-1]["content"].rstrip().endswith(_TERMINAL):
        return False
    return True

def scrub_incomplete(batch: list[dict]) -> tuple[list[dict], dict]:
    kept = [row for row in batch if is_complete(row["conversation"])]
    return kept, {"incomplete": len(batch) - len(kept)}

def filter_language(batch: list[dict]) -> tuple[list[dict], dict]:
    kept = [row for row in batch if row["language"] == 'English']
    return kept, {"incorrect_language": len(batch) - len(kept)}

def normalize_shard(clean_dir: Path, manifest_dir: Path, src: Path, shard_id: str) -> Dict:
    pf = pq.ParquetFile(src)
    out_schema = pa.schema([pf.schema_arrow.field(c) for c in COLUMNS])

    manifest_path = manifest_dir / f"{shard_id}_manifest.json"
    manifest = {"stage": "preprocessing", "next_rg": 0}
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        if manifest["stage"] == "done":
            return {"sid": shard_id, "processed": 0, "cached": pf.metadata.num_rows,
                    "kept": 0, "pii_scrubs": 0, "incorrect_order": 0, "incomplete": 0}
        if manifest["stage"] != "preprocessing":
            raise RuntimeError(f"incorrect stage {manifest['stage']} in manifest")

    out_dir = clean_dir / shard_id
    out_dir.mkdir(parents=True, exist_ok=True)

    start_rg = manifest["next_rg"]
    cached = sum(pf.metadata.row_group(i).num_rows for i in range(start_rg))
    stats: Dict[str, int] = {}
    processed = kept = 0

    for rg in range(start_rg, pf.num_row_groups):
        rows = pf.read_row_group(rg, columns=COLUMNS).to_pylist()
        processed += len(rows)
        for fn in (filter_language, drop_incorrect_order, scrub_incomplete, redact_batch):
            rows, counts = fn(rows)
            update_dict(stats, counts)
        kept += len(rows)

        final = out_dir / f"part-{rg:05d}.parquet"
        tmp = out_dir / f".part-{rg:05d}.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(rows, schema=out_schema), tmp, compression="zstd")
        tmp.replace(final)
        manifest["next_rg"] = rg + 1
        save_json(manifest_path, manifest)

    manifest["stage"] = "done"
    save_json(manifest_path, manifest)

    return {
        "sid": shard_id,
        "processed": processed,
        "cached": cached,
        "kept": kept,
        "pii_scrubs": sum(stats.get(k, 0) for k in ("email", "ip", "phone")),
        "incorrect_order": stats.get("order", 0),
        "incomplete": stats.get("incomplete", 0),
        "incorrect_language": stats.get("incorrect_language", 0)
    }


def run_clean(cfg: Config) -> None:
    files = sorted(cfg.data_dir.resolve().glob("*.parquet"))
    cfg.manifest_dir.mkdir(parents=True, exist_ok=True)
    logging.info("%d shards to process", len(files))

    with ProcessPoolExecutor(cfg.parse_workers) as ex:
        futs = {ex.submit(normalize_shard, cfg.clean_dir, cfg.manifest_dir, p, p.stem): p.stem
                for p in files}
        for fut in as_completed(futs):
            sid = futs[fut]
            try:
                r = fut.result()
            except Exception:
                logging.exception("shard %s failed", sid)
                continue
            logging.info("sid=%s processed=%d cached=%d kept=%d pii=%d order=%d incomplete=%d incorrect_language=%d",
                         sid, r["processed"], r["cached"], r["kept"],
                         r["pii_scrubs"], r["incorrect_order"], r["incomplete"], r["incorrect_language"])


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
    run_clean(cfg)

