# 2. SFT dataset from product logs and LoRA fine-tuning

## Scenario

Your company's assistant has six months of chat logs. Build the pipeline that turns raw logs into a supervised fine-tuning dataset.

## Data

OpenAssistant (oasst1) or LMSYS-Chat-1M as stand-in "logs". Inject synthetic noise yourself: duplicate conversations, PII, truncated turns, non-English chats.

## Pipeline stages

1. Ingest logs. Read JSONL logs into a normalized conversation schema with versioned schema validation.
2. Clean. Drop broken conversations (empty or truncated assistant turns, wrong role order) and scrub PII.
3. Quality scoring. Have an LLM judge score responses 1–5 for helpfulness and correctness. Keep only responses scoring 4 or above.
4. Format. Apply the model's chat template and build loss masks so only assistant tokens contribute to the loss.
5. Split. Use a deterministic, user-grouped train/val/test split.

## Requirements

1. A per-stage report gives counts, drop reasons, and judge-score distribution.
2. Judge calls are resumable and never repeated for the same input.

## Week plan

Day 1: Log schema, ingestion.
Day 2: Cleaning rules, PII scrubbing.
Day 3: LLM-judge scoring with filtering.
Day 4: Chat templating, loss masks, dataset split and versioning.
Day 5: Writeup.

## Usage

Normalized schema is present in `utils.py` and can be validated via `ingest.py`.

1. Clean data and preprocess data.

```
python preprocess.py --config=config.yaml
```

2. Rate conversations with LLM as a judge.

```
python rate_conversations.py --config=config.yaml
```

3. Format, create masks and split.

```
python format_and_split.py
```

4. Run the combined pipeline.

```
python runner.py --config=config.yaml
```
