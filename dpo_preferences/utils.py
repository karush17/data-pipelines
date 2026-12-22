import hashlib
import json
import yaml
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from datasketch import MinHash, MinHashLSH
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
BATCH = 2
MINHASH_SEED = 1          # fixed: every worker must use the same permutations
MINHASH_SCHEME = "affine32"

@dataclass(frozen=True)
class Config:
    seed: int
    data_dir: Path
    manifest_dir: Path
    rate_dir: Path
    filter_dir: Path
    prob_dir: Path
    tokenizer: str
    len_threshold: int
    shard_size: int
    n_gram: int
    num_perm: int
    threshold: float


    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")

        for f in fields(cls):
            if f.type is Path and f.name in raw:
                p = Path(raw[f.name])
                p.mkdir(parents=True, exist_ok=True)
                raw[f.name] = p

        return cls(**raw)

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


def normalize(text: str) -> str:
    return " ".join(text.lower().split())

def shingles(text: str, k: int = 3) -> set[str]:
    words = normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}

def read_range(path, st_idx, end_idx, columns=None):
    pf = pq.ParquetFile(path)
    md = pf.metadata
    groups, offset, first_start = [], 0, None
    for i in range(md.num_row_groups):
        n = md.row_group(i).num_rows
        if offset + n > st_idx and offset < end_idx:
            if first_start is None:
                first_start = offset
            groups.append(i)
        offset += n
        if offset >= end_idx:
            break
    if not groups:
        return pf.schema_arrow.empty_table()
    t = pf.read_row_groups(groups, columns=columns)
    return t.slice(st_idx - first_start, end_idx - st_idx)


def process_parquets(
        path: str | Path,
        columns: list[str],
        text_key: str = "prompt",
        st_idx: int = 0,
        end_idx: int = 2,
        num_perm: int = 128,
        k: int = 3,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Returns (exact_hashes, hashvalues[n, num_perm], has_signature[n]) in file row order."""
    if not columns:
        raise ValueError("input cols not provided.")
    if text_key not in columns:
        raise ValueError("text not in cols.")

    exact_hashes: list[str] = []
    hashvalues = np.zeros((BATCH, num_perm), dtype=np.uint64)
    has_sig = np.zeros(BATCH, dtype=bool)
    m = MinHash(num_perm=num_perm, seed=MINHASH_SEED, scheme=MINHASH_SCHEME)
    row = 0
    batch = read_range(path, st_idx, end_idx)

    for text in batch.column(text_key).to_pylist():
        normalized = normalize(text)
        exact_hashes.append(sha256_bytes(normalized.encode("utf-8")))
        sh = shingles(normalized, k=k)
        if sh:
            m.clear()
            m.update_batch([s.encode("utf-8") for s in sh])
            hashvalues[row] = m.hashvalues
            has_sig[row] = True
        row += 1
    return exact_hashes, hashvalues, has_sig