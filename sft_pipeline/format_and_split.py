
import logging
import argparse
import torch
import torch.nn.functional as F
import pyarrow as pa
import pyarrow.parquet as pq

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from utils import Config, list_shard_files
from transformers import AutoTokenizer


BATCH_SIZE = 100

def pad_and_truncate(input: torch.Tensor, pad_token: int, max_len: int):
    _, s = input.shape
    if s < max_len:
        return F.pad(input, (0, max_len - s), mode = "constant", value = pad_token)
    return input[:, :max_len]

def get_loss_mask(input: torch.Tensor, user_token: int, asst_token: int):
    pass

def tokenize_shard(shard_path: Path, out_path: Path, sid: str, max_len: int, model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    for file_path in list_shard_files(shard_path):
        write_path = out_path / f"{sid}_{file_path.stem}.pt"
        tmp = write_path.with_suffix(".tmp")
        pf = pq.ParquetFile(file_path)
        for b in pf.iter_batches(batch_size = BATCH_SIZE):
            messages = b.column("conversation").to_pylist()
            tokenized_chat = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                # return_assistant_tokens_mask=True,
                return_dict = True,
                padding = True,
                return_tensors="pt",
            )
            tokenized_chat["input_ids"] = pad_and_truncate(tokenized_chat["input_ids"], 
                                                           tokenizer.pad_token_id, max_len)
            print(tokenized_chat["input_ids"].shape)
            # tokenized_chat = get_loss_mask(tokenized_chat, user_token, asst_token)
            torch.save(tokenized_chat, tmp)
            tmp.replace(write_path)


def run_postprocess(cfg: Config):
    shard_dirs = list(cfg.rate_dir.iterdir())
    out_train_dir = cfg.split_dir / "train"
    out_test_dir = cfg.split_dir / "test"
    out_train_dir.resolve().mkdir(parents = True, exist_ok = True)
    out_test_dir.resolve().mkdir(parents = True, exist_ok = True)
    logging.info(f"{len(shard_dirs)} to complete.")

    with ProcessPoolExecutor(cfg.parse_workers) as pp:
        out_dirs = [out_train_dir] * (cfg.shards - 1) + [out_test_dir]
        res = {pp.submit(tokenize_shard, shard_dir, out_dir, shard_dir.stem, cfg.seq_len, cfg.model): shard_dir.stem \
               for shard_dir, out_dir in zip(shard_dirs, out_dirs)}
        while res:
            done, _ = wait(res, return_when = FIRST_COMPLETED)
            for fut in done:
                sid = res.pop(fut)
                logging.info(f"completed shard {sid}")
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
    run_postprocess(cfg)



