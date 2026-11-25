## 1. Web-scale pretraining corpus pipeline

Scenario. Your team is pretraining a small language model and needs a clean, deduplicated, versioned corpus. Build the corpus pipeline and prove it works.

Data. 10–20 GB of Common Crawl WET files, or a FineWeb sample, plus a Wikipedia dump as a high-quality reference source.

## Pipeline stages

Ingest. Download and parse WET shards in parallel with retries, recording each shard's checksum in a manifest.
Deduplication. Run exact dedup on normalized hashes, then near-dup with MinHash LSH (5-gram shingles, 128 permutations, Jaccard threshold 0.8). Keep one doc per cluster.
PII scrubbing. Redact emails, phones and IPs, and count redactions per type.
Tokenize and pack. Train or load a BPE tokenizer, append EOS, pack into 1,024-token sequences, and write sharded .npy files plus a manifest.
Mixture. Combine web and Wikipedia with configurable weights (for example 85/15), with resumable sampler state.

## Requirements

Every stage is idempotent and partitioned by shard; rerunning skips completed shards.
Dataset snapshots are content-addressed, with lineage (parent snapshot, transform code hash).
A stats report gives tokens per stage, drop-reason breakdown, and top duplicate clusters.

## Week plan

Day 1: Ingestion, manifest, parallel shard processor with retries.
Day 2: Exact and MinHash dedup.
Day 3: PII scrubbinb and redaction.
Day 4: Tokenization, packing, versioned manifests.
Day 5: Mixture sampler, resumable loader.

## Acceptance criteria

Killing the pipeline mid-dedup and restarting produces a byte-identical output manifest.
The dedup ablation shows a measurable validation-loss or perplexity difference on held-out Wikipedia.

