import json
import logging
import argparse
import torch
import torch.nn.functional as F

from transformers import AutoTokenizer
from collections import defaultdict
from pathlib import Path
from utils import Config


@torch.no_grad()
def get_response_logps(tokenizer, prompt: str, response: str, key: str, label: str) -> dict:
    msgs = [{"role": "user", "content": prompt}]
    prompt_ids = tokenizer.apply_chat_template(msgs, add_generation_prompt = True, return_dict = True)["input_ids"]
    full_ids = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": response}],
                                             return_dict = True)["input_ids"]
    assert full_ids[:len(prompt_ids)] == prompt_ids, "template prefix mismatch."

    ids = torch.tensor([full_ids])
    logits = torch.rand(1, len(full_ids), len(tokenizer))[:, :-1].float()
    logp = F.log_softmax(logits, dim = -1)
    token_logp = torch.take_along_dim(logp, ids[:, 1:, None], dim = -1).squeeze(-1)[0]

    resp = token_logp[len(prompt_ids) - 1:]
    logging.info(f"[{key}]: logged ref probabilities.")
    return {
        "key": key,
        "ids": ids[len(prompt_ids) - 1:],
        "ref_logps": resp,
        "ref_len": len(resp),
        "label": label
    }


def write_shard(buffer: dict, path: Path) -> None:
    torch.save(buffer.copy(), path)
    logging.info(f"written batch to {path}.")
 
def get_ref_logps(cfg, load_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    buffer = defaultdict(list)
    counter = 0
    with open(load_dir, "r") as f:
        for line in f:

            r = json.loads(line)
            chosen_data = get_response_logps(tokenizer, r["prompt"], r["chosen"], r["id"], label = "chosen")
            rejected_data = get_response_logps(tokenizer, r["prompt"], r["rejected"], r["id"], label = "rejected")

            for k, v in chosen_data.items(): buffer[k].append(v)
            for k, v in rejected_data.items(): buffer[k].append(v)
            counter += 1

            if counter % cfg.shard_size == 0:
                write_shard(buffer, cfg.prob_dir / f"shard_{counter // cfg.shard_size}.pt")
                buffer.clear()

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
    get_ref_logps(cfg, cfg.rate_dir / "ratings.jsonl")

