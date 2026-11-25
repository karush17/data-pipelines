import pyarrow as pa
import pyarrow.parquet as pq

from warcio.archiveiterator import ArchiveIterator
from pathlib import Path
from utils import sha256_file, mkdir

SCHEMA = pa.schema([
    ("doc_id", pa.string()),
    ("url", pa.string()),
    ("warc_data", pa.string()),
    ("cc_lang", pa.string()),
    ("text", pa.string())
])
BATCH_ROWS = 2000

def parse_shard(raw_path: str, out_path: str) -> dict:
    raw, out = list(map(Path, [raw_path, out_path]))
    map(mkdir, (raw, out))
    stats = {"n_records": 0, "n_docs": 0, "n_empty": 0, "n_decode_errors": 0, "n_chars": 0}
    cols = dict[str, list] = {f.name: [] for f in SCHEMA}

    writer = pq.ParquetWriter(out, SCHEMA, compression = "zstd")

    def flush():
        if cols["doc_id"]:
            writer.write_table(pa.table(cols, schema = SCHEMA))
            for v in cols.values():
                v.clear()

    with open(raw, "rb") as f:
        for rec in ArchiveIterator(f):
            stats["n_records"] += 1
            if rec.rec_type != "conversion":
                continue
            body = rec.content_stream().read()
            try:
                text = body.decode("utf-8")
            except UnicodeDecodeError:
                stats["n_decode_errors"] += 1
                text = body.decode("utf-8", errors = "replace")
            if not text.strip():
                stats["n_empty"] += 1
                continue
            h = rec.rec_headers
            cols["doc_id"].append(h.get_header("WARC-Target-ID"))
            cols["url"].append(h.get_header("WARC-Target-URI"))
            cols["warc_date"].append(h.get_header("WARC-Target-Date"))
            cols["cc_lang"].append(h.get_header("WARC-Target-Identified-Content-Language"))
            cols["text"].append(text)
            stats["n_docs"] += 1
            stats["n_chars"] += len(text)
            if len(cols["doc_id"]) > BATCH_ROWS:
                flush()

    flush()
    writer.close()
    stats["out_sha256"] = sha256_file(out)
    stats["out_bytes"] = out.stat().st_size
    return stats

def cleanup(raw_path: str | Path) -> None:
    raw_path = Path(raw_path)
    if raw_path.exists():
        raw_path.rmdir()





