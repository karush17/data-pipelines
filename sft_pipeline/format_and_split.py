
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
    padding = torch.ones((max_len,))
    if s < max_len:
        padding[s:] = 0
        return F.pad(input, (0, max_len - s), mode = "constant", value = pad_token), padding
    return input[:, :max_len], padding.to(torch.bool)

def assistant_loss_mask(input_ids, im_start_id, im_end_id, assistant_id):
    B, S = input_ids.shape
    mask = torch.zeros_like(input_ids, dtype=torch.bool)

    for b in range(B):
        inside_assistant = False

        for i in range(S):
            token = input_ids[b, i].item()

            if token == im_start_id:
                inside_assistant = False

                if i + 1 < S and input_ids[b, i + 1].item() == assistant_id:
                    inside_assistant = True
                continue

            if token == im_end_id:
                inside_assistant = False
                continue

            if inside_assistant:
                mask[b, i] = True

    return mask.to(torch.bool)

def tokenize_shard(shard_path: Path, out_path: Path, sid: str, max_len: int, model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    im_start_token = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_token = tokenizer.convert_tokens_to_ids("assistant")
    for file_path in list_shard_files(shard_path):
        write_path = out_path / f"{sid}_{file_path.stem}.pt"
        tmp = write_path.with_suffix(".tmp")
        pf = pq.ParquetFile(file_path)
        for b in pf.iter_batches(batch_size = BATCH_SIZE):
            messages = b.column("conversation").to_pylist()
            input_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                padding = True,
                return_tensors="pt",
            )
            input_ids, padding = pad_and_truncate(input_ids, tokenizer.pad_token_id, max_len)
            loss_mask = assistant_loss_mask(input_ids, im_start_token, im_end_token, asst_token)
            torch.save({"input_labels": input_ids, "mask": padding and loss_mask}, tmp)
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



