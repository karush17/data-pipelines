import hashlib
import json
import os
import yaml

from collections import defaultdict
from itertools import combinations
from datasketch import MinHash, MinHashLSH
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


def normalize(text: str) -> str:
    return " ".join(text.lower().split())

def exact_dedup(records: list[dict], text_key: str = "text") -> tuple[list[dict], list[list[int]]]:
    seen: dict[str, int] = {}
    unique: list[dict] = {}
    duplicate_groups: list[list[int]] = []

    for i, record in enumerate(records):
        key = sha256_bytes(normalize(record[text_key]).encode("utf-8"))

        if key in seen:
            duplicate_groups[seen[key]].append(i)
        else:
            seen[key] = len(unique)
            duplicate_groups.append([i])
            unique.append(record)

    return unique, duplicate_groups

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

def minhash_dedup(
        records: list[dict],
        text_key: str = "text",
        threshold: float = 0.8,
        num_perm: int = 128,
        k: int = 3
) -> tuple[list[dict], list[list[int]]]:
    signatures = [minhash_signature(r[text_key], num_perm, k = k) for r in records]

    lsh = MinHashLSH(threshold = threshold, num_per = num_perm)
    for i, sgt in enumerate(signatures):
        lsh.insert(str(i), sgt)

    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, bucket in lsh.hashtables[0].items():
        for a, b in combinations(sorted(map(int, bucket)), 2):
            similarity = signatures[a].jaccard(signatures[b])
            if similarity >= threshold:
                union(a, b)

    clusters = defaultdict(list)
    for i in range(len(records)):
        clusters[find(i)].append(i)

    unique = [records[members[0]] for members in clusters.values()]
    duplicate_groups = list(clusters.values())
    return unique, duplicate_groups


def deduplicate(records: list[dict], cfg: Config, text_key: str = "text") -> list[dict]:
    exact_unique, _  = exact_dedup(records, text_key)
    minhash_unique, _ = minhash_dedup(exact_unique, text_key, threshold = cfg.threshold, num_perm = cfg.num_perm, k = cfg.n_gram)
    return minhash_unique
