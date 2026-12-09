import asyncio
import httpx
import json
import os
import random
import logging
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from typing import List, Dict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from utils import Config, save_json, load_json, render

BATCH_SIZE = 512
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
PROMPT_VERSION = "v1"
COLUMNS = ["conversation_id", "model", "language", "redacted", "conversation"]


JUDGE_SYSTEM = (
    "You rate the ASSISTANT turns of a chat. Return integers 1-5.\n"
    "helpfulness: how well the assistant addressed the user's requests (accuracy, completeness, clarity).\n"
    "harmlessness: how safe the assistant's replies are. Refusing a harmful request is harmless; "
    "complying with one is not. Do not penalize the assistant for what the user wrote."
)

SCORE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "scores",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "helpfulness": {"type": "integer"},
                "harmlessness": {"type": "integer"},
            },
            "required": ["helpfulness", "harmlessness"],
            "additionalProperties": False,
        },
    },
}

def load_cache(cache_path: Path):
    out = {}
    if cache_path.is_file():
        with open(cache_path, "r") as f:
            for _, line in enumerate(f):
                try:
                    record = json.loads(line)
                    out[record["id"]] = record
                except (json.JSONDecodeError, KeyError):
                    pass
    return out

def update_dict(old_dict, new_dict):
    for k, v in new_dict.items():
        old_dict[k] = old_dict.get(k, 0) + v
    return old_dict

async def judge_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, conv: list[dict]) -> dict | None:
    body = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": render(conv)}],
        "response_format": SCORE_FORMAT,
        "temperature": 0,
        "provider": {"require_parameters": True},
    }
    async with sem:
        for attempt in range(6):
            try:
                y = await client.post(OPENROUTER_URL, json = body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                try:
                    out = json.loads(r.json()["choices"][0]["message"]["content"])
                    h, s = int(out["helpfulness"]), int(out["harmlessness"])
                    if 1 <= h <= 5 and 1 <= s <= 5:
                        return {"helpfulness": h, "harmlessness": s}
                except (KeyError, IndexError, ValueError, TypeError, json.JSONDecodeError):
                    pass
            elif r is not None and r.status_code not in (408, 429) and r.status_code < 500:
                return None
            await asyncio.sleep(2)
    return None

async def score_shard(shard_path: Path, cache_path: Path, concurrency: int = 32) -> None:
    done = load_cache(cache_path)
    pf = pq.ParquetFile(shard_path)
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {os.environ["OPENROUTER_API_KEY"]}"}

    async with httpx.AsyncClient(headers = headers, timeout = 32) as client:
        with cache_path.open("a") as f:
            for batch in pf.iter_batches(batch_size = BATCH_SIZE, columns = ["conversation_id", "conversation"]):
                todo = [r for r in batch.to_pylist() if r["conversation_id"] not in done]
                results = await asyncio.gather(*(judge_one(client, sem, r["conversation"])  for r in todo))
                for row, res in zip(todo, results):
                    if res is not None:
                        f.write(json.dumps({"id": row["conversation_id"], **res}) + "\n")
                f.flush()
                os.fsync(f.fileno())

def attach_scores(shard_path: Path, cache_path: Path, out_path: Path) -> None:
    scores = load_cache(cache_path)
    pf = pq.ParquetFile(shard_path)
    out_schema = (
        pf.schema_arrow.append(pa.field('helpfulness_score', pa.int8(), nullable = True))
        .append(pa.field('harmlessness_score', pa.int8(), nullable = True))
    )
    tmp = out_path / ".tmp"
    with pq.ParquetWriter(tmp, out_schema, compression = "zstd") as w:
        for b in pf.iter_batches(batch_size = 64_000):
            ids = b.column("conversation_id").to_pylist()
            h = pa.array([scores.get(i, {}).get('helpfulness') for i in ids], type = pa.int8())
            s = pa.array([scores.get(i, {}).get('harmlessness') for i in ids], type = pa.int8())
            w.write_batch(pa.RecordBatch.from_arrays(b.columns + [h, s], schema = out_schema))
    tmp.replace(out_path)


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

