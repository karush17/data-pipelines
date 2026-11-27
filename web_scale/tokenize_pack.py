import os
import json
import logging
import argparse
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from utils import Config, atomic_write_text, mkdir, sha256_file

BATCH = 1000
_tok = None


def _init_worker(tokenizer_name: str) -> None:
    os.environ["TOKENIZER_PARALLELISM"]= "false"
    from transformers import AutoTokenizer
    global _tok
    _tok = AutoTokenizer.from_pretrained(tokenizer_name)
    _tok.model_max_length = int(1e12)
    if _tok.eos_token_id is None:
        raise ValueError(f"{tokenizer_name} has no EOS token.")

def pack_shard(src: Path, out: Path, seq_len: int) -> dict:
    eos = _tok.eos_token_id
    dtype = np.uint16 if len(_tok) <= 65536 else np.uint32
    parts, n_docs = [], 0
    for batch in pq.ParquetFile(src).iter_batches(columns = ["text"], batch_size = BATCH):
        ids = _tok(batch.column("text").to_pylist(), add_special_tokens = False)["input_ids"]
        parts.append(np.fromiter((t for doc in ids for t in (*doc, eos)), dtype = dtype))
        n_docs += len(ids)
    stream = np.concatenate(parts) if parts else np.empty(0, dtype)

    n_seq = len(stream) // seq_len
    seqs = stream[: n_seq * seq_len].reshape(n_seq, seq_len)

    mkdir(out.parent)
    np.save(seqs, out)
    return {
        "n_docs": n_docs,
        "n_tokens": int(len(stream)),
        "n_seqs": int(n_seq),
        "n_tokens_dropped": int(len(stream) - n_seq * seq_len),
        "dtype": np.dtype(dtype).name,
        "out_sha256": sha256_file(out)
    }

def run_pack(cfg: Config) -> dict:
    src_dir = cfg.data / "pii" / cfg.crawl_id
    out_dir = cfg.data / "tokens" / cfg.crawl_id
    todo = sorted(p.name for p in src_dir.glob("*.parquet"))
    logging.info(f"{len(todo)} shards to be tokenized.")
    macro_stats = defaultdict(int)

    with ProcessPoolExecutor(cfg.parse_workers, mp_context = mp.get_context("spawn"),
                             initializer = _init_worker, initargs = (cfg.tokenizer,)) as ex:
        outs = [out_dir / s.replace(".parquet", ".npy") for s in todo]
        for shard, res in zip(todo, ex.map(pack_shard, [src_dir / s for s in todo], outs, repeat(cfg.seq_len))):
            logging.info(f"packed shard {shard}: {res["n_seqs"]} seqs, {res["n_tokens"]} tokens.")

        return {
            "tokenizer": cfg.tokenizer,
            "seq_len": cfg.seq_len,
            "out_dir": str(out_dir)
        }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s", force=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    run_pack(Config.load(a.config))

