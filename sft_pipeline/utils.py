
import json
import yaml

from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, asdict, fields

@dataclass
class Conversation:
    model: str
    language: str
    redacted: bool
    conversation: List[Dict[str]]

    @property
    def turns(self):
        return len(self.conversation) // 2

    def compute_turns(self):
        self.user_turns = 0
        self.assistant_turns = 0
        for i, part in enumerate(self.conversation):
            if part["role"] == "user":
                self.user_turns += 1
            elif part["role"] == "assistant":
                self.assistant_turns += 1

    def get_dict(self):
        return asdict(self)


@dataclass
class Config:
    shards: int
    seed: int
    data_dir: str
    ingest_dir: str
    clean_dir: str
    split_dir: str
    manifest_dir: str
    seq_len: int
    download_workers: int
    parse_workers: int


    @classmethod
    def load(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)


def save_json(path: Path, data: dict):
    with open(path, "w") as f:
        json.dump(f, data)

def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(path)

def mkdir(path: Path | str):
    path = Path(path)
    path.mkdir(parents = True, exist_ok = True)
