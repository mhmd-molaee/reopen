# Bug Reopen Risk Prediction

Predicting, at the moment a bug fix is accepted, whether the bug will be reopened, and explaining why.

This repository contains the code and results for a zero-shot, retrieval-augmented LLM approach, and for the baselines it is compared with, on five open-source projects: Spark, HBase, Hadoop, Cassandra and VS Code.

## Overview

The prediction point, **t\***, is the moment the fix lands: the merge of the pull request, or the commit time for a fix pushed without one. Only information available at t\* is used as input:

- the bug report and its metadata;
- the patch, with its title and description;
- the issue comments and the review discussion;
- code retrieved from the rest of the repository, such as callers of the changed functions.

The model checks whether the patch covers everything the report describes, and whether it breaks code it did not modify. The output is a label (*reopen* / *no reopen*), an explanation that cites the evidence, and a recommended fix.

The approach is compared with five baselines:

| Name | Description |
|---|---|
| B1 | Metadata classifier, re-implemented from Tagra et al. (EMSE 2022) |
| B2 | Text and metadata classifier, in the style of Xia et al. |
| B3 | Just-in-time defect prediction, after Kamei et al. (TSE 2013) |
| B4 | The same LLM, given only the bug report and the patch |
| B5 | The same LLM, given everything except the retrieved code |

## Repository structure

```
reopen_data/          data collection, labelling, and reconstruction of inputs as of t*
baselines/            features and models of B1
baseline_comparison/  B1, B2 and B3 on a shared split, with their predictions and metrics
context/              patch parsing, code retrieval, and construction of the LLM input
src/predictor/        prompts, LLM client, runner, and answer validation
src/evaluation/       metrics and comparison tables
rq2/                  manual evaluation of the explanations: protocol, sampling, agreement
results/              model outputs, metrics, error analysis, and explanation ratings
examples/             example predictor input
tests/                unit tests
```

## Installation

Python 3.11 is required.

```bash
pip install -r requirements.txt
cp reopen_data/local_settings.example.py reopen_data/local_settings.py
```

Add a GitHub token to `reopen_data/local_settings.py`, or set `GITHUB_TOKEN`. The token needs no scopes. A Jira token is optional. The LLM client reads its key from `OPENAI_API_KEY` by default.

## Data

**Availability.** The dataset is available on [Google Drive](https://drive.google.com/drive/folders/1MwEq3WWIwwFMX40Iu3xArOv1_gHIztW-?usp=sharing). Download the `data` folder and place it in the repository root. The main contents are:

| Folder | Contents |
|---|---|
| `data/processed/` | Final dataset: labels and inputs as of t\* |
| `data/features/` | Features of B1 |
| `data/context/predictor/` | LLM inputs |
| `data/context/index/` | Code retrieval index |
| `data/raw*/` | Responses collected from Jira and GitHub |

With this data, steps 1 and 3 under [Usage](#usage) can be skipped, along with the two feature commands in step 2 (the B3 features are in `baseline_comparison/output/features/`). Recomputing the B3 features also needs the repository clones from step 1.

**Source.** The list of issues comes from [GitBugs](https://arxiv.org/abs/2504.09651) (Patil et al.). Place its CSV files under `gitbugs/`, following the paths in `reopen_data/config.py`. Issue histories, pull requests and patches are then collected from Apache Jira and GitHub.

| Project | Instances | Reopened |
|---|---|---|
| Spark | 3,049 | 129 (4.2%) |
| HBase | 2,978 | 201 (6.7%) |
| Hadoop | 1,193 | 105 (8.8%) |
| Cassandra | 1,363 | 83 (6.1%) |
| VS Code | 18,595 | 1,173 (6.3%) |

Spark's non-reopened issues are capped at a random sample of 3,000, so its rate is higher than the natural one. The metrics correct for this.

**Labels.** An instance is positive if the bug was reopened after its fix landed and there is evidence that the fix fell short, or if Jira links the fix as the cause of a later bug. Administrative reopens, such as backports, do not count. Issues are excluded when they have no patch, when nothing confirms the reopen, or when the failure lies outside the patch under study, such as on another branch. For the Jira projects, fixes pushed without a pull request are also excluded. The full rules are documented in `reopen_data/build.py`.

**Splits.** Each project is split by t\* into 60% training, 20% validation and 20% test. Some exclusions are applied after the split. The split files are in `baseline_comparison/output/splits/`.

## Usage

Run all commands from the repository root.

### 1. Collect the data

```bash
python -m reopen_data pipeline      # clone repositories, fetch issues and pull requests, build
python -m reopen_data roster all    # reporter, assignee and dates of every Jira issue
python -m reopen_data review all    # review discussion of the fix pull requests
python -m reopen_data build all     # labels and inputs -> data/processed/
```

Collection is limited by the GitHub API quota. Responses are cached, so an interrupted command can be run again and will continue where it stopped.

### 2. Run the baselines

```bash
DATASETS="spark hbase hadoop cassandra vscode-pr vscode-push"
python -m baselines.tagra_features all
python -m baseline_comparison.b3_features all
python -m baseline_comparison.b1 $DATASETS --with-text --name b1
python -m baseline_comparison.b2 $DATASETS
python -m baseline_comparison.b3 $DATASETS
```

See [baseline_comparison/README.md](baseline_comparison/README.md) for details.

### 3. Build the LLM inputs

```bash
SAMPLE=baseline_comparison/output/llm_sample
python -m context.embed hbase       # dense index (GPU recommended)
python -m context.lexical hbase     # BM25 index
python -m context.build hbase --split test --keys $SAMPLE/hbase_keys.txt --out hbase_test.jsonl
python -m context.export hbase --contexts data/context/hbase_test.jsonl \
    --sample $SAMPLE/llm_test_sample.csv --out hbase_test.jsonl
```

### 4. Run the LLM systems

```bash
export PYTHONPATH=src
INPUT=data/context/predictor/hbase_test.jsonl
python -m predictor estimate $INPUT --model <model>     # token and cost estimate, no API calls
python -m predictor run $INPUT --model <model> --force-mode rag --out results/predictor/hbase_rag.jsonl
python -m predictor run $INPUT --model <model> --force-mode b4 --out results/predictor/hbase_b4.jsonl
python -m predictor run $INPUT --model <model> --force-mode diff_only --out results/predictor/hbase_b5.jsonl
```

### 5. Evaluate

```bash
python -m evaluation report --baselines baseline_comparison/output --out results/report \
    --rag results/predictor/hbase_rag.jsonl \
    --b4 results/predictor/hbase_b4.jsonl \
    --b5 results/predictor/hbase_b5.jsonl
```

The manual evaluation of the explanations is described in [rq2/PROTOCOL.md](rq2/PROTOCOL.md).

## Results

All systems are scored on the same 1,805 test instances, 353 of them reopened. The values are means over six groups: the four Jira projects, VS Code pull requests, and VS Code direct pushes. They are weighted to estimate the full test split.

| System | Precision | Recall | F1 | MCC | False-alarm rate | AUC-ROC |
|---|---|---|---|---|---|---|
| Ours | 0.066 | 0.447 | 0.113 | 0.043 | 0.368 | – |
| B1 | 0.074 | 0.303 | 0.087 | 0.035 | 0.246 | 0.606 |
| B2 | 0.088 | 0.236 | 0.069 | 0.017 | 0.245 | 0.549 |
| B3 | 0.070 | 0.597 | 0.124 | 0.069 | 0.456 | 0.620 |
| B4 | 0.067 | 0.409 | 0.112 | 0.041 | 0.329 | – |
| B5 | 0.066 | 0.377 | 0.109 | 0.039 | 0.304 | – |

All systems perform close to chance, and no difference in mean MCC between our approach and a baseline is statistically significant (paired bootstrap). The exclusion of Spark reverts with causes outside the patch and of Jira fixes without a pull request was decided after the first test run.

Per-group results are in `results/predictor/test/metrics_test_groups.csv`.

## Tests

```bash
python -m pytest
```

The tests need no data, tokens, GPU or network access.
