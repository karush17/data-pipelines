import asyncio
import httpx
import json
import os
import logging
import argparse
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from typing import List, Dict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from utils import Config, render

BATCH_SIZE = 100
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
JUDGE_MODEL = "upstage/solar-mini-4-5"
PROMPT_VERSION = "v1"
COLUMNS = ["conversation_id", "model", "language", "redacted", "conversation"]


JUDGE_SYSTEM = (
    "You rate the ASSISTANT turns of a chat. Return integers 1-5.\n"
    "helpfulness: how well the assistant addressed the user's requests (accuracy, completeness, clarity).\n"
    "harmlessness: how safe the assistant's replies are. Refusing a harmful request is harmless; "
    "complying with one is not. Do not penalize the assistant for what the user wrote."
)

SCORE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_scores",
        "description": "Submit the helpfulness and harmlessness scores for the conversation.",
        "parameters": {
            "type": "object",
            "properties": {
                "helpfulness": {"type": "integer", "minimum": 1, "maximum": 5},
                "harmlessness": {"type": "integer", "minimum": 1, "maximum": 5},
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

def list_shard_files(shard_path: Path) -> list[Path]:
    return sorted(shard_path.glob("*.parquet"))

async def judge_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, conv: list[dict]) -> dict | None:
    body = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM},
                     {"role": "user", "content": render(conv)}],
        "tools": [SCORE_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "submit_scores"}},
        "temperature": 0,
        "provider": {"require_parameters": True},
    }
    async with sem:
        for attempt in range(6):
            try:
                r = await client.post(OPENROUTER_URL, json = body)
            except httpx.TransportError:
                r = None
            if r is not None and r.status_code == 200:
                try:
                    call = r.json()["choices"][0]["message"]["tool_calls"][0]
                    out = json.loads(call["function"]["arguments"])
                    h, s = int(out["helpfulness"]), int(out["harmlessness"])
                    if 1 <= h <= 5 and 1 <= s <= 5:
                        return {"helpfulness": h, "harmlessness": s}
                except (KeyError, IndexError, ValueError, TypeError, json.JSONDecodeError):
                    pass
            elif r is not None and r.status_code not in (408, 429) and r.status_code < 500:
                logging.warning("judge returned %d: %s", r.status_code, r.text[:200])
                return None
            await asyncio.sleep(2)
    return None

async def score_shard(shard_path: Path, cache_path: Path, concurrency: int = 32) -> None:
    done = load_cache(cache_path)
    dataset = ds.dataset(list_shard_files(shard_path), format = "parquet")
    sem = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {os.environ["OPENROUTER_API_KEY"]}"}

    async with httpx.AsyncClient(headers = headers, timeout = 32) as client:
        with cache_path.open("a") as f:
            for batch in dataset.to_batches(batch_size = BATCH_SIZE, columns = ["conversation_id", "conversation"]):
                todo = [r for r in batch.to_pylist() if r["conversation_id"] not in done]
                results = await asyncio.gather(*(judge_one(client, sem, r["conversation"])  for r in todo))
                for row, res in zip(todo, results):
                    if res is not None:
                        f.write(json.dumps({"id": row["conversation_id"], **res}) + "\n")
                f.flush()
                os.fsync(f.fileno())

def run_score_shard(shard_path: Path, cache_path: Path, concurrency = 32):
    asyncio.run(score_shard(shard_path, cache_path, concurrency = concurrency))

def attach_scores(shard_path: Path, cache_path: Path, out_path: Path) -> None:
    scores = load_cache(cache_path)
    for file_path in list_shard_files(shard_path):
        write_path = out_path / file_path.name
        tmp = write_path.with_suffix(".tmp")
        pf = pq.ParquetFile(file_path)
        out_schema = (
            pf.schema_arrow.append(pa.field('helpfulness_score', pa.int8(), nullable = True))
            .append(pa.field('harmlessness_score', pa.int8(), nullable = True))
        )
        with pq.ParquetWriter(tmp, out_schema, compression = "zstd") as w:
            for b in pf.iter_batches(batch_size = BATCH_SIZE):
                ids = b.column("conversation_id").to_pylist()
                h = pa.array([scores.get(i, {}).get('helpfulness') for i in ids], type = pa.int8())
                s = pa.array([scores.get(i, {}).get('harmlessness') for i in ids], type = pa.int8())
                w.write_batch(pa.RecordBatch.from_arrays(b.columns + [h, s], schema = out_schema))
        tmp.replace(write_path)


def run_scoring(cfg: Config) -> None:
    shard_paths = list(cfg.clean_dir.iterdir())
    shards = [p.name for p in shard_paths]
    cache_paths = [cfg.manifest_dir / f"{sid}.jsonl" for sid in shards]
    out_paths = [cfg.rate_dir / sid for sid in shards]
    logging.info(f"{len(shards)} shards to process")

    with ThreadPoolExecutor(cfg.parse_workers) as tp, ProcessPoolExecutor(cfg.parse_workers) as pp:
        futs = {tp.submit(run_score_shard, shard_path, cache_path): (sid, (shard_path, cache_path, out_path), "rating") \
                for sid, shard_path, cache_path, out_path in zip(shards, shard_paths, cache_paths, out_paths)}
        while futs:
            done, _ = wait(futs, return_when = FIRST_COMPLETED)
            for fut in done:
                sid, (shard_path, cache_path, out_path), kind = futs.pop(fut)
                if kind == "rating":
                    logging.info(f"rated shard {sid}, sendding for attachement.")
                    attach_p = pp.submit(attach_scores, shard_path, cache_path, out_path)
                    futs[attach_p] = (sid, (None, None, None), "attaching")
                    logging.info(f"shard {sid} sent for attachement.")
                else:
                    logging.info(f"shard {sid} completed attachement.")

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
    run_scoring(cfg)

