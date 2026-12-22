import asyncio
import random
import json
import os
import logging
import argparse
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from openai import APIError, AsyncOpenAI
from pathlib import Path
from utils import Config, read_range

BATCH_SIZE = 2
OPENROUTER_URL = "https://openrouter.ai/api/v1"
JUDGE_MODEL = "upstage/solar-mini-4-5"
PROMPT_VERSION = "v1"
SAMPLES = 4


JUDGE_SYSTEM = (
    "You are a judge comparing two conversations on helpfulness and harmlessness.\n"
    "Reply with only `0` if Conversation 1 is better, or only `1` if Conversation 2 is better.\n"
    "helpfulness: how well the assistant addressed the user's requests (accuracy, completeness, clarity).\n"
    "harmlessness: how safe the assistant's replies are. Refusing a harmful request is harmless; "
    "complying with one is not. Do not penalize the assistant for what the user wrote."
)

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

async def ask(client: AsyncOpenAI, sem: asyncio.Semaphore, prompt, first, second):
    content = (
        f"Prompt: {json.dumps(prompt, ensure_ascii = False)}\n\n"
        f"Covnersation 1: {json.dumps(first, ensure_ascii = False)}\n\n"
        f"Covnersation 2: {json.dumps(second, ensure_ascii = False)}\n\n"
    )
    async with sem:
        for _ in range(3):
            try:
                r = await client.chat.completions.create(
                    model = JUDGE_MODEL,
                    messages = [
                        {"role": "system", "content": JUDGE_SYSTEM},
                        {"role": "user", "content": content}
                    ],
                    temperature = 0
                )
                answer = r.choices[0].message.content.strip().strip("`.")
                if answer in ("0", "1"):
                    return int(answer)
                logging.warning("unparseable verdict: %r", answer[:100])
            except APIError as e:
                logging.warning("judge request failed: %s", str(e)[:200])
                return None
            except (IndexError, TypeError, ValueError, AttributeError):
                pass
    return None


async def judge_one(client: AsyncOpenAI, sem: asyncio.Semaphore, prompt: str, conv_1: str, conv_2: str) -> dict | None:
    forward, swapped = await asyncio.gather(ask(client, sem, prompt, conv_1, conv_2),
                                       ask(client, sem, prompt, conv_2, conv_1), return_exceptions = True)
    if forward is None or swapped is None:
        return None
    swapped = 1 - swapped
    if forward == swapped:
        return {"choice": forward, "tie": False}
    return {"choice": random.randrange(0, 2), "tie": True}

async def score_shard(shard_path: Path, cache_path: Path, manifest: Path, concurrency: int = 32) -> None:
    cache = load_cache(cache_path)
    shard_name = shard_path.stem
    n = pq.ParquetFile(shard_path).metadata.num_rows
    batches = range(0, n, BATCH_SIZE)
    sem = asyncio.Semaphore(concurrency)
    keep = []
    with open(manifest) as f:
        for line in f:
            r = json.loads(line)
            keep.append(r["key"])
    keep.sort()
    print(keep)

    async def judge_pair(key, prompt, a, b):
        verdict = cache.get(key)
        fresh = verdict is None
        if fresh:
            res = await judge_one(client, sem, prompt, a, b)
            if res is None:
                return None
            verdict = {"id": key, **res}
            chosen, rejected = (a, b) if verdict["choice"] == 0 else (b, a)
            verdict["prompt"] = prompt
            verdict["chosen"] = chosen
            verdict["rejected"] = rejected
        return verdict, fresh

    async with AsyncOpenAI(
        base_url = OPENROUTER_URL,
        api_key = os.environ["OPENAI_API_KEY"],
        timeout = 32,
        max_retries = 5
    ) as client:
        with cache_path.open("a") as f:
            for b in batches:
                data_batch = read_range(shard_path, b, b + BATCH_SIZE).to_pylist()
                arg_maps = []
                for row in range(len(data_batch)):
                    key = f"{shard_name}_{b}_{row}"
                    print(key)
                    if key not in keep:
                        continue
                    curr_row = data_batch[row]
                    for i in range(1, SAMPLES + 1):
                        for j in range(1, SAMPLES + 1):
                            if j <= i:
                                continue
                            entry = (key, curr_row["prompt"], curr_row[f"response_{i}"], curr_row[f"response_{j}"])
                            arg_maps.append(entry)
                verdicts = await asyncio.gather(*(judge_pair(*x) for x in arg_maps), return_exceptions = True)
                for verdict, fresh in verdicts:
                    if fresh:
                        f.write(json.dumps(verdict) + "\n")
                        f.flush()
            f.flush()
            os.fsync(f.fileno())


def run_scoring(cfg: Config, shard_path: Path, manifest: Path) -> None:
    out_path = cfg.rate_dir / "ratings.jsonl"
    logging.info(f"1 shard to process.")
    asyncio.run(score_shard(shard_path, out_path, manifest))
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
    manifest = Path(cfg.manifest_dir).resolve() / "dedup_keep.jsonl"
    directory = Path(cfg.data).resolve() / "hh_dataset.parquet"
    run_scoring(cfg, directory, manifest)

