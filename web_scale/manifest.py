
import json
import time
import logging

from collections import defaultdict
from pathlib import Path
from utils import Config, mkdir, atomic_write_text


class Base:
    def __init__(self, cfg: Config) -> None:
        ...

    def update_manifest(self) -> None:
        ...

    def is_manifest(self) -> bool:
        ...

    def log(self, msg: str) -> None:
        ...

    def dump_log(self) -> None:
        ...

    def get_manifest(self) -> tuple[dict, dict]:
        ...

class Manifest(Base):
    def __init__(self, cfg: Config) -> None:
        mkdir(cfg.data / cfg.manifest_dir)
        self.manifest_path = cfg.data / cfg.manifest_dir / "ingest.json"
        self.log_path = cfg.data / cfg.manifest_dir / "ingest_log.json"
        self.raw_manifest = defaultdict(str)
        self.ingest_manifest = defaultdict(str)
        if self.is_manifest():
            self.raw_manifest, self.ingest_manifest = self.get_manifest()
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = True
        self.running_log = defaultdict(list)

    def commit_raw(self, path: str, sid: str):
        self.raw_manifest[sid] = str(path)

    def commit_ingest(self, path: str, sid: str):
        self.ingest_manifest[sid] = str(path)

    def update_manifest(self):
        with open(str(self.manifest_path), "w") as f:
            json.dump({"raw": self.raw_manifest, "ingest": self.ingest_manifest}, f)

    def is_manifest(self):
        return self.manifest_path.exists()

    def log(self, msg: str):
        self.running_log[time.time()] = msg
        self.logger.info(msg)

    def dump_log(self):
        with open(self.log_path, "w") as f:
            json.dump(self.running_log, f)


    def get_manifest(self):
        with open(str(self.manifest_path), "r") as f:
            try:
                manifest = json.load(f)
            except Exception as e:
                return None
        self.raw_manifest, self.ingest_manifest = manifest["raw"], manifest["ingest"]
        return self.raw_manifest, self.ingest_manifest


class DedupManifest(Base):

    def __init__(self, cfg: Config) -> None:
        mkdir(cfg.data / cfg.manifest_dir)
        self.manifest_path = cfg.data / cfg.manifest_dir / "dedup.json"
        self.log_path = cfg.data / cfg.manifest_dir / "dedup_log.json"
        self.keep_path = cfg.data / cfg.manifest_dir / "dedup_keep.jsonl"
        self.manifest: dict[str, dict] = self.get_manifest() if self.is_manifest() else {}
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = True
        self.running_log: list[tuple[float, str]] = []

    def is_done(self, shard: str) -> bool:
        e = self.manifest.get(shard)
        return e is not None and Path(e["sig_path"]).exists()

    def commit(self, shard: str, entry: dict) -> None:
        self.manifest[shard] = entry

    def update_manifest(self) -> None:
        atomic_write_text(self.manifest_path, json.dumps(self.manifest, sort_keys=True, indent=1))

    def write_keep(self, records: list[dict]) -> None:
        atomic_write_text(self.keep_path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))

    def is_manifest(self) -> bool:
        return self.manifest_path.exists()

    def log(self, msg: str) -> None:
        self.running_log.append((time.time(), msg))
        self.logger.info(msg)

    def dump_log(self) -> None:
        with open(self.log_path, "a") as f:
            for ts, msg in self.running_log:
                f.write(json.dumps({"ts": ts, "msg": msg}) + "\n")
        self.running_log.clear()

    def get_manifest(self) -> dict:
        with open(self.manifest_path) as f:
            return json.load(f)

