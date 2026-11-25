## Data Pipelines

This repositroy is a collection of data pipelines implemented from scratch. Pipelines include a mix of design decisions and patterns. Implementations are kept faithful to production-level aspects. Each pipeline is accompanied by a writeup.

## Usage

Each directory consists of a data pipeline. Pipeline description is included in `description.md`. Datasets are included in the `data` directory. Test cases are included in the `test.py` file. `writeup.md` includes system design, documentation and explanaiton of choices.

Run the pipeline on fixed data.

```
python main.py
```

Run tests for each component.

```
python -m pytest test.py
```

## Pipelines

Below is the complete list of pipelines implemented.

|S. No.|Pipeline|Description|Writeup|
|:----:|:------:|:---------:|:-----:|
|1.|Web-Scale Pretraining|Extract and preprocess of web-scale pretraining data from common crawl.|[(link)]('./web_scale/writeup.md')|




