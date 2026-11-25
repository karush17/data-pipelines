import gzip
import requests
from warcio.archiveiterator import ArchiveIterator

with gzip.open("./data/wet.paths.gz", "rt") as f:
    wet_paths = [line.strip() for line in f if line.strip()]

base = "https://data.commoncrawl.org/"
wet_url = base + wet_paths[0]

local_file = "./data/sample.warc.wet.gz"
with requests.get(wet_url, stream = True, timeout = 60) as r:
    r.raise_for_status()
    with open(local_file, "wb") as out:
        for chunk in r.iter_content(chunk_size = 1024 * 1024):
            out.write(chunk)

documents = []
with open(local_file, "rb") as f:
    for record in ArchiveIterator(f):
        if record.rec_type == "conversion":
            url = record.rec_headers.get_header("WARC-Target-URI")
            id =  record.rec_headers.get_header("WARC-Target-ID")
            date =  record.rec_headers.get_header("WARC-Target-Date")
            lang =  record.rec_headers.get_header("WARC-Target-Identified-Content-Language")
            text = record.content_stream().read().decode("utf-8", errors = "replace")
            documents.append({"url": url, "id": id, "date": date, "language": lang, "text": text})

print(len(documents))
for k, v in documents[0].items():
    print(k, v)
