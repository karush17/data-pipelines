
import json
import time
import logging

from collections import defaultdict
from pathlib import Path
from utils import Config, mkdir


class Manifest:
    def __init__(self, cfg: Config) -> None:
        mkdir(cfg.data / cfg.manifest_dir)
        self.manifest_path = cfg.data / cfg.manifest_dir / "manifest.json"
        self.log_path = cfg.data / cfg.manifest_dir / "log.json"
        self.raw_manifest = defaultdict(str)
        self.ingest_manifest = defaultdict(str)
        if self.is_manifest():
            self.raw_manifest = defaultdict(str)
            self.ingest_manifest = defaultdict(str)
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = True
        self.running_log = defaultdict(list)

    def commit_raw(self, path: str, sid: str):
        self.raw_manifest[sid] = path

    def commit_ingest(self, path: str, sid: str):
        self.ingest_manifest[sid] = path

    def update_manifest(self):
        with open(self.manifest_path, "w") as f:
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
        with open(self.manifest_path, "r") as f:
            try:
                manifest = json.load(f)
            except Exception as e:
                return None
        self.raw_manifest, self.ingest_manifest = manifest["raw"], manifest["ingest"]
        return self.raw_manifest, self.ingest_manifest


