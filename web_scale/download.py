
import gzip
import hashlib
import requests
import threading
import time
import random

from pathlib import Path
from utils import Config, mkdir

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

class RetryableError(Exception):
    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after

class PermanentError(Exception):
    """Errors such as 403/404."""

def backoff(cfg: Config, attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(retry_after, cfg.backoff_max_s)
    cap = min(cfg.backoff_max_s, cfg.backoff_max_s * 2 ** (attempt - 1))
    return random.uniform(0, cap)

def attempt(url: str, temp: Path, cfg: Config) -> tuple[str, int]:
    session = requests.Session()
    try:
        with session.get(url, stream = True, timeout = cfg.timeout_s) as r:
            if r.status_code in RETRYABLE_STATUS:
                ra = r.headers.get("Retry-After")
                raise RetryableError(f"HTTP {r.status_code}", float(ra) if ra and ra.isdigit() else None)
            if r.status_code > 400:
                raise PermanentError(f"HTTP {r.status_code} for {url}")
            expected = r.headers.get("Content-Length")
            h, n = hashlib.sha256(), 0
            with open(temp, "wb") as f:
                for chunk in r.iter_content(chunk_size = 1024 * 1024):
                    f.write(chunk)
                    h.update(chunk)
                    n += len(chunk)
    except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as e:
        raise RetryableError(f"{type(e).__name__}: {e}") from e
    if expected is not None and int(expected) != n:
        raise RetryableError(f"short read {n}/{expected}")
    return h.hexdigest(), n            

def download_file(load_path: str, save_path: Path, cfg: Config) -> bool:
    if save_path.exists():
        return True

    last: Exception | None = None
    for count in range(1, cfg.max_retries + 1):
        try:
            digest, n = attempt(load_path, save_path, cfg)
            return digest, n
        except RetryableError as e:
            last = e
            if count < cfg.max_retries:
                time.sleep(backoff(cfg, count, 1.0))
    raise RuntimeError(f"gave up on {load_path} after {cfg.max_retries}.")
