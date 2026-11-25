import gzip
import random
from pathlib import Path

from download import download_file
from utils import Config, atomic_write_text, mkdir

SUFFIX = ".warc.wet.gz"

def shard_id_from_path(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    assert name.endswith(SUFFIX), name
    return name[: -len(SUFFIX)]

def selected_path(cfg: Config) -> Path:
    return cfg.data / "meta" / cfg.crawl_id / f"selected_n{cfg.num_shards}_s{cfg.seed}.txt"


def select_shards(cfg: Config) -> list[str]:
    out = selected_path(cfg)
    if out.exists():
        return out.read_text().split()

    paths_gz = cfg.data / "meta" / cfg.crawl_id / "wet.paths.gz"
    mkdir(cfg.data / "meta" / cfg.crawl_id)
    download_file(f"{cfg.base_url}crawl-data/{cfg.crawl_id}/wet.paths.gz", paths_gz, cfg)
    with gzip.open(paths_gz, "rt") as f:
        all_paths = sorted(line.strip() for line in f if line.strip())

    if cfg.num_shards > len(all_paths):
        raise ValueError(f"asked for {cfg.num_shards}, crawl has {len(all_paths)}.")

    chosen = sorted(random.Random(cfg.seed).sample(all_paths, cfg.num_shards))
    atomic_write_text(out, "\n".join(chosen) + "\n")
    return chosen


