## 1. Web-scale pretraining corpus pipeline

Scenario. Your team is pretraining a small language model and needs a clean, deduplicated, versioned corpus. Build the corpus pipeline and prove it works.

Data. 10–20 GB of Common Crawl WET files.

## Pipeline stages

Ingest. Download and parse WET shards in parallel with retries, recording each shard's checksum in a manifest.
Deduplication. Run exact dedup on normalized hashes, then near-dup with MinHash LSH (5-gram shingles, 128 permutations, Jaccard threshold 0.8). Keep one doc per cluster.
PII scrubbing. Redact emails, phones and IPs, and count redactions per type.
Tokenize and pack. Train or load a BPE tokenizer, append EOS, pack into 1,024-token sequences, and write sharded .npy files plus a manifest.

## Requirements

Every stage is idempotent and partitioned by shard; rerunning skips completed shards.
Dataset snapshots are content-addressed, with lineage (parent snapshot, transform code hash).
A stats report gives tokens per stage, drop-reason breakdown, and top duplicate clusters.

## Week plan

Day 1: Ingestion, manifest, parallel shard processor with retries.
Day 2: Exact and MinHash dedup.
Day 3: PII scrubbinb and redaction.
Day 4: Tokenization, packing, versioned manifests.
Day 5: Writeup.

## Acceptance criteria

Killing the pipeline mid-dedup and restarting produces a byte-identical output manifest.


## Usage

1. Ingest common crawl WET records as shards.

```
python ingest.py --config=config.yaml
```

2. Deduplicate data using exact and MinHash deduplication.

```
python dedup.py --config=config.yaml
```

3. Scrub and redact.

```
python scrub.py --config=config.yaml
```

3. Tokenize and pack sequences.

```
python tokenize_pack.py --config=config.yaml
```


Run the combined pipeline.

```
python runner.py --config=config.yaml
```

