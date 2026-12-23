## Data Pipelines

This repositroy is a collection of data pipelines implemented from scratch. Pipelines include a mix of design decisions and patterns. Implementations are kept faithful to production-level aspects. Each pipeline is accompanied by a writeup.

Note - AI Assistance was used for projects.

## Usage

Each directory consists of a data pipeline. Pipeline description is included in `README.md`. Datasets are downloaded and processed in the `data` directory. `writeup.md` includes system design, documentation and explanation of choices.

Run the pipeline on fixed data. Each pipeline has several isolated stages, main entry point is `runner.py`. Refer to each pipeline's `README.md` for instructions.

```
python runner.py
```

Throughput profiling is carried out using `py-spy`. Each component may be profiled separately.

```
sudo py-spy record -o record_runner.svg -- python runner.py
```


## Pipelines

Below is the complete list of pipelines implemented.

|S. No.|Pipeline|Description|Writeup|
|:----:|:------:|:---------:|:-----:|
|1.|Web-Scale Pretraining|Extract and preprocess of web-scale pretraining data from common crawl.|[(link)](web_scale/writeup.md)|
|2.|LMSYS SFT Chat Pipeline|SFT chat completions with judge ratings and loss masks.|[(link)](sft_pipeline/writeup.md)|
|3.|DPO Preference Data Pipeline|DPO accept-reject pairs with cached log-probs.|[(link)](dpo_preferences/writeup.md)|




