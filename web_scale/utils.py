import hashlib
import json
import os
import yaml

from dataclasses import asdict, dataclass, fields
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent

CONTENT_KEYS = ("crawl_id", "base_url", "num_shards", "seed")

@dataclass(frozen=True)
class Config:
    crawl_id: str
    base_url: str
    num_shards: int
    seed: int
    data_dir: str
    manifest_dir: str
    raw_dir: str
    ingest_dir: str
    download_workers: int
    parse_workers: int
    max_retries: int
    backoff_base_s: float
    backoff_max_s: float
    timeout_s: float

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def content_hash(self) -> str:
        d = asdict(self)
        return sha256_bytes(canonical_json({k: d[k] for k in CONTENT_KEYS}).encode())[:16]

    @property
    def data(self) -> Path:
        return Path(self.data_dir).resolve()

def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()

def atomic_write_text(final: Path, text: str) -> None:
    final.write_text(text)

def mkdir(path: Path | str):
    path = Path(path)
    path.mkdir(parents = True, exist_ok = True)
