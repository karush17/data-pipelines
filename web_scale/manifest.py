
import json

from collections import defaultdict
from pathlib import Path
from .utils import Config


class Manifest:
    def __init__(self, save_path: str, cfg: Config) -> None:
        self.manifest_path = Path(cfg.data_dir) / save_path / "manifest.json"
        self.raw_manifest = defaultdict(list)
        self.ingest_manifest = defaultdict(list)

    def commit_raw(self, path: str, sid: str):
        self.raw_manifest[path].append(sid)

    def commit_ingest(self, path: str, sid: str):
        self.ingest_manifest[path].append(sid)

    def update_manifest(self):
        with open(self.manifest_path, "w") as f:
            json.dump({"raw": self.raw_manifest, "ingest": self.ingest_manifest}, f)

    def get_manifest(self):
        with open(self.manifest_path, "r") as f:
            manifest = json.load(f)
        self.raw_manifest, self.ingest_manifest = manifest["raw"], manifest["ingest"]
        return self.raw_manifest, self.ingest_manifest


