import hashlib
import json
import yaml
import pyarrow as pa
import pyarrow.parquet as pq

from datasketch import MinHash, MinHashLSH
from dataclasses import asdict, dataclass, fields
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
BATCH = 2000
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


def normalize(text: str) -> str:
    return " ".join(text.lower().split())

def shingles(text: str, k: int = 3) -> set[str]:
    words = normalize(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}

def minhash_signature(text: str, num_perm: int = 128, k: int = 3) -> MinHash:
    m = MinHash(num_perm = num_perm)
    for shingle in shingles(text, k = k):
        m.update(shingle.encode("utf-8"))
    return m


def process_parquets(
        path: str | Path,
        columns: list[str],
        text_key: str = "text",
        num_perm: int = 128,
        k: int = 3
) -> list[tuple[int, str, MinHash]]:
    if columns == None:
        raise ValueError("input cols not provided.")

    if text_key not in columns:
        raise ValueError("text not in cols.")

    pf = pq.ParquetFile(path)
    results = []
    for batch in pf.iter_batches(
        batch_size = BATCH,
        columns = columns,
        use_threads = True
    ):
        texts = batch.column(text_key).to_pylist()
        for local_idx, text in enumerate(texts):
            normalized = normalize(text)
            exact_hash = sha256_bytes(normalized.encode("utf-8"))
            signature = minhash_signature(normalized, num_perm = num_perm, k = k)
            results.append((local_idx, exact_hash, signature))

    return results

