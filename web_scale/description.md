## 1. Web-scale pretraining corpus pipeline

Scenario. Your team is pretraining a small language model and needs a clean, deduplicated, versioned corpus. Build the corpus pipeline and prove it works by training a tiny GPT on its output.

Data. 20–50 GB of Common Crawl WET files, or a FineWeb sample, plus a Wikipedia dump as a high-quality reference source.

## Pipeline stages

Ingest. Download and parse WET shards in parallel with retries, recording each shard's checksum in a manifest.
Normalize. Apply Unicode normalization, strip boilerplate, and detect language (fastText LID or similar), keeping English with confidence above 0.65.
Heuristic quality filters. Apply Gopher/C4-style rules: word count, mean word length, symbol-to-word ratio, fraction of lines ending in punctuation, repeated n-grams. Log a drop reason for every filtered doc.
Deduplication. Run exact dedup on normalized hashes, then near-dup with MinHash LSH (5-gram shingles, 128 permutations, Jaccard threshold 0.8). Keep one doc per cluster.
PII scrubbing. Redact emails, phones and IPs, and count redactions per type.
Tokenize and pack. Train or load a BPE tokenizer, append EOS, pack into 1,024-token sequences, and write sharded .npy files plus a manifest.
Mixture. Combine web and Wikipedia with configurable weights (for example 85/15), with resumable sampler state.
Sanity train. Train a ~10M-parameter GPT for one hour on the packed data, using a resumable data loader.

## Requirements

Every stage is idempotent and partitioned by shard; rerunning skips completed shards.
Dataset snapshots are content-addressed, with lineage (parent snapshot, transform code hash).
A stats report gives tokens per stage, drop-reason breakdown, and top duplicate clusters.

## Week plan

Day 1: Ingestion, manifest, parallel shard processor with retries.
Day 2: Normalization, language ID, quality filters with drop-reason logging.
Day 3: Exact and MinHash dedup; inspect clusters by hand.
Day 4: PII scrubbing, tokenization, packing, versioned manifests.
Day 5: Mixture sampler, resumable loader, tiny GPT training run; ablate dedup on vs off on validation loss.

## Acceptance criteria

Killing the pipeline mid-dedup and restarting produces a byte-identical output manifest.
The dedup ablation shows a measurable validation-loss or perplexity difference on held-out Wikipedia.
Resuming training mid-epoch neither repeats nor skips samples (test this).