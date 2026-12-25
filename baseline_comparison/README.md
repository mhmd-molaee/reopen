# baseline_comparison

Baselines B1, B2 and B3 of Methodology 4.6, run on the split shared with the LLM side, and the
metrics used to compare all systems. Nothing in `baselines/` (Mohammad's code) is changed:
B1 imports the classifiers, SMOTE, tuning and threshold choice from `baselines/tagra.py`, and
B2 and the B3 variant reuse parts of it.

| File | What |
|---|---|
| `common.py` | instance set (VS Code mislinked filter, as in `context/build.py`), 60/20/20 split by t\* sorted as in `context/build.py` (t\* string, no UTC conversion), output files |
| `b1.py` | B1: Tagra-style classifier with the two Naive Bayes text probabilities (`--with-text`); without them, the ablation "B1 without text" |
| `b2.py` | B2: ReopenPredictor-style variant (Xia et al.): B1's metadata + TF-IDF over title + description and over comments, one logistic regression |
| `b3_features.py` | B3 features: Kamei et al.'s 14 change metrics as of t\*, from local git clones |
| `b3.py` | B3: just-in-time defect prediction of Kamei et al. (TSE 2013): Kamei's preprocessing, undersampling, stepwise logistic regression, threshold 0.5 |
| `b3_classifier.py` | variant of B3: the same features and preprocessing, B1's seven classifiers (default hyper-parameters) instead of the logistic regression, no stepwise selection |
| `llm_sample.py` | instances for the LLM systems (ours, B4, B5), from the test or the validation split: all positives plus negatives sampled 1:4 per project (seed 0), with the weights of Methodology 4.7 |
| `metrics.py` | precision, recall, F1, MCC, false-alarm rate, AUC-ROC, PR-AUC from prediction files; Spark reweighting (4.553) |

## Data needed

Under `data/` (not in git, from the team Drive):
- `data/features/tagra_<project>.pkl` (5 files)
- `data/processed/<project>.jsonl` (5 files: mislinked filter, B2's title, B3's patches)

For B3 only, bare clones of the five repositories with the heads of all pull requests
(not in git; default location `repos/`, change with `--repos` or `REOPEN_REPOS_DIR`):

```
git clone --bare https://github.com/apache/spark.git      spark.git
git clone --bare https://github.com/apache/hbase.git      hbase.git
git clone --bare https://github.com/apache/hadoop.git     hadoop.git
git clone --bare https://github.com/apache/cassandra.git  cassandra.git
git clone --bare https://github.com/microsoft/vscode.git  vscode.git
# in each clone:
git fetch origin "+refs/pull/*/head:refs/pull/*/head"
```

## Run

```
python -m baseline_comparison.b1 hadoop --keep-mislinked --with-text --no-importance   # check: = Nov 23 run (781/261/261, 31/10/9 positives)
python -m baseline_comparison.b1 all --with-text --name b1         # B1
python -m baseline_comparison.b1 all --name b1_no_text             # ablation "B1 without text"
python -m baseline_comparison.b2 all                               # B2
python -m baseline_comparison.b3_features all                      # B3 features (~4 min)
python -m baseline_comparison.b3 all                               # B3
python -m baseline_comparison.b3_classifier all                    # B3 variant
python -m baseline_comparison.llm_sample                           # LLM test list and weights
python -m baseline_comparison.llm_sample --split val               # the same for validation (prompt development)
python -m baseline_comparison.metrics --split test --out baseline_comparison/output/metrics_test.csv
python -m baseline_comparison.metrics --split val --out baseline_comparison/output/metrics_val.csv
python -m baseline_comparison.metrics --by fix_kind
python -m baseline_comparison.metrics --sample baseline_comparison/output/llm_sample/llm_test_sample.csv --out baseline_comparison/output/metrics_test_llm_sample.csv   # the test set shared with the LLM systems
```

`b3_features.py` uses the `git` on the PATH; give another with `--git`.

## Outputs (`baseline_comparison/output/`)

- `splits/<project>_split.csv`: the official split (key, issue_id, project, fix_kind, t_star_utc, label, split). The LLM side should use the val/test keys from here. B3 and its variant check that their split is identical to this one.
- `predictions/<baseline>_<project>_<model>.csv`: one row per val and test instance (key, issue_id, project, split, fix_kind, y_true, score, threshold, y_pred).
- `summaries/<baseline>_<project>.json`: split sizes, unweighted metrics, chosen hyper-parameters or selected variables, settings, run times.
- `coefficients/<baseline>_<project>.csv`: B2's non-zero logistic-regression coefficients per word (field, word, coef).
- `llm_sample/<project>_keys.txt`: the LLM test instances per project (for `context.build --keys`); `llm_sample/llm_test_sample.csv`: the same with `sampling_weight` (inverse sampling rate of the negatives), `spark_weight` (4.553 for Spark negatives) and their product `sample_weight`. 1,835 instances, 367 of them reopened. `<project>_val_keys.txt` and `llm_val_sample.csv` are the same for validation: 2,000 instances, 400 of them reopened.
- `metrics_test.csv`, `metrics_val.csv`: metrics of every baseline, project and model on the full test and validation splits.
- `metrics_test_llm_sample.csv`, `metrics_val_llm_sample.csv`: the same on the LLM test and validation samples, weighted by `sample_weight`: the test set shared with ours, B4 and B5.
- `features/b3_<project>.csv`: B3's raw features per instance, with `size_source` (git / jsonl / none) and whether the base and head commits were found.

Output files are named after `--name`. B1: `--with-text --name b1`; ablation "B1 without text": `--name b1_no_text`. Without `--name`, B1 runs with non-default options (`--with-text`, `--keep-mislinked`) are saved as `b1_variant_*`. Runs with `--keep-mislinked` do not write the split files. B2, B3 and the B3 variant are saved as `b2`, `b3` and `b3_classifier` by default.

## Results on the LLM test sample (Dec 19, labels with caused-later bugs)

**Labels changed on Dec 19 (team decision).** A Jira fix that Jira links as breaking (Regression) or causing (Problem/Incident) a Bug filed after t\* now counts as reopened (see the main README). Usable positives: HBase 135 to 209, Hadoop 41 to 109, Cassandra 43 to 124, Spark 158 to 170; VS Code is unchanged. All baselines, both LLM samples and all metrics were run again. Reopened test instances in the full split: Spark 42 (before: 40), HBase 39 (22), Hadoop 21 (7), Cassandra 8 (2), VS Code 257 (257).

**Every system is scored on the same test set:** the LLM test sample (`llm_sample/llm_test_sample.csv`, 1,835 instances, 367 of them reopened). It holds every reopened test instance and four sampled negatives per reopen, per project (seed 0). Metrics are weighted by its `sample_weight` (negative sampling times Spark's 4.553), so precision, F1, MCC and the false-alarm rate estimate the full test split: `python -m baseline_comparison.metrics --sample output/llm_sample/llm_test_sample.csv` (output `metrics_test_llm_sample.csv`). The scores on the full test split are still in `metrics_test.csv`. The validation sample has 2,000 instances, 400 of them reopened (`metrics_val_llm_sample.csv`).

P = precision, R = recall, FAR = false-alarm rate, AUC = AUC-ROC; all weighted. "Flag-all F1" is the F1 of predicting "reopen" for every instance. For B1, B1 without text and the B3 variant, the left columns show the model with the highest validation F1 (our main metric) and the right columns the one with the highest validation AUC (Tagra et al.'s choice), both chosen on the full validation split. No model is chosen by its test score.

**Spark** (42 reopened of 210; 1.5% after weighting; flag-all F1 0.030)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | knn | 0.007 | 0.095 | 0.013 | -0.036 | 0.214 | 0.392 | dt | 0.019 | 0.500 | 0.037 | 0.027 | 0.393 | 0.556 |
| B1 without text | knn | 0.007 | 0.095 | 0.014 | -0.031 | 0.196 | 0.393 | gb | 0.028 | 0.143 | 0.046 | 0.030 | 0.077 | 0.546 |
| B2 | lr | 0.014 | 0.857 | 0.027 | -0.038 | 0.935 | 0.480 | lr | 0.014 | 0.857 | 0.027 | -0.038 | 0.935 | 0.480 |
| B3 | lr | 0.021 | 0.429 | 0.040 | 0.031 | 0.310 | 0.544 | lr | 0.021 | 0.429 | 0.040 | 0.031 | 0.310 | 0.544 |
| B3 variant | nb | 0.018 | 0.357 | 0.035 | 0.016 | 0.298 | 0.552 | rf | 0.018 | 0.500 | 0.035 | 0.021 | 0.417 | 0.553 |

**HBase** (39 of 195; 6.2%; flag-all F1 0.117)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | ada | 0.119 | 0.615 | 0.200 | 0.163 | 0.301 | 0.651 | ada | 0.119 | 0.615 | 0.200 | 0.163 | 0.301 | 0.651 |
| B1 without text | gb | 0.081 | 0.077 | 0.079 | 0.020 | 0.058 | 0.619 | gb | 0.081 | 0.077 | 0.079 | 0.020 | 0.058 | 0.619 |
| B2 | lr | 0.050 | 0.077 | 0.061 | -0.016 | 0.096 | 0.549 | lr | 0.050 | 0.077 | 0.061 | -0.016 | 0.096 | 0.549 |
| B3 | lr | 0.088 | 0.692 | 0.157 | 0.105 | 0.474 | 0.631 | lr | 0.088 | 0.692 | 0.157 | 0.105 | 0.474 | 0.631 |
| B3 variant | nb | 0.083 | 0.538 | 0.143 | 0.069 | 0.397 | 0.635 | nb | 0.083 | 0.538 | 0.143 | 0.069 | 0.397 | 0.635 |

**Hadoop** (21 of 105; 8.1%; flag-all F1 0.149)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | rf | 0.123 | 0.095 | 0.107 | 0.040 | 0.060 | 0.691 | gb | 0.319 | 0.190 | 0.239 | 0.197 | 0.036 | 0.736 |
| B1 without text | rf | 0.105 | 0.048 | 0.065 | 0.017 | 0.036 | 0.685 | rf | 0.105 | 0.048 | 0.065 | 0.017 | 0.036 | 0.685 |
| B2 | lr | 0.190 | 0.190 | 0.190 | 0.119 | 0.071 | 0.556 | lr | 0.190 | 0.190 | 0.190 | 0.119 | 0.071 | 0.556 |
| B3 | lr | 0.112 | 0.714 | 0.193 | 0.117 | 0.500 | 0.683 | lr | 0.112 | 0.714 | 0.193 | 0.117 | 0.500 | 0.683 |
| B3 variant | rf | 0.110 | 0.667 | 0.188 | 0.104 | 0.476 | 0.676 | rf | 0.110 | 0.667 | 0.188 | 0.104 | 0.476 | 0.676 |

**Cassandra** (8 of 40; 1.9%; flag-all F1 0.037)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | ada | 0.037 | 0.125 | 0.058 | 0.035 | 0.062 | 0.516 | ada | 0.037 | 0.125 | 0.058 | 0.035 | 0.062 | 0.516 |
| B1 without text | ada | 0.000 | 0.000 | 0.000 | -0.036 | 0.062 | 0.617 | rf | 0.015 | 0.250 | 0.029 | -0.018 | 0.312 | 0.555 |
| B2 | lr | 0.000 | 0.000 | 0.000 | -0.044 | 0.094 | 0.395 | lr | 0.000 | 0.000 | 0.000 | -0.044 | 0.094 | 0.395 |
| B3 | lr | 0.017 | 0.500 | 0.033 | -0.017 | 0.562 | 0.441 | lr | 0.017 | 0.500 | 0.033 | -0.017 | 0.562 | 0.441 |
| B3 variant | rf | 0.018 | 0.500 | 0.035 | -0.009 | 0.531 | 0.523 | rf | 0.018 | 0.500 | 0.035 | -0.009 | 0.531 | 0.523 |

**VS Code** (257 of 1,285; 6.9%; flag-all F1 0.129)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | dt | 0.106 | 0.280 | 0.153 | 0.068 | 0.176 | 0.550 | dt | 0.106 | 0.280 | 0.153 | 0.068 | 0.176 | 0.550 |
| B1 without text | dt | 0.106 | 0.280 | 0.153 | 0.068 | 0.176 | 0.550 | dt | 0.106 | 0.280 | 0.153 | 0.068 | 0.176 | 0.550 |
| B2 | lr | 0.078 | 0.323 | 0.125 | 0.021 | 0.285 | 0.536 | lr | 0.078 | 0.323 | 0.125 | 0.021 | 0.285 | 0.536 |
| B3 | lr | 0.068 | 0.545 | 0.121 | -0.005 | 0.554 | 0.500 | lr | 0.068 | 0.545 | 0.121 | -0.005 | 0.554 | 0.500 |
| B3 variant | gb | 0.079 | 0.533 | 0.137 | 0.035 | 0.464 | 0.537 | nb | 0.073 | 0.444 | 0.125 | 0.012 | 0.419 | 0.523 |

**Mean over the five projects** (left: models chosen by validation F1; right: by validation AUC)

| System | P | R | F1 | MCC | FAR | AUC | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 0.078 | 0.242 | 0.106 | 0.054 | 0.163 | 0.560 | 0.120 | 0.342 | 0.137 | 0.098 | 0.194 | 0.602 |
| B1 without text | 0.060 | 0.100 | 0.062 | 0.008 | 0.106 | 0.573 | 0.067 | 0.160 | 0.074 | 0.023 | 0.132 | 0.591 |
| B2 | 0.066 | 0.289 | 0.081 | 0.008 | 0.296 | 0.503 | 0.066 | 0.289 | 0.081 | 0.008 | 0.296 | 0.503 |
| B3 | 0.061 | 0.576 | 0.109 | 0.046 | 0.480 | 0.560 | 0.061 | 0.576 | 0.109 | 0.046 | 0.480 | 0.560 |
| B3 variant | 0.062 | 0.519 | 0.108 | 0.043 | 0.433 | 0.585 | 0.060 | 0.530 | 0.105 | 0.039 | 0.448 | 0.582 |

What the numbers say:
- The new labels give the baselines more signal on HBase and Hadoop, which gained the most positives. B1 on HBase reaches MCC 0.163 and F1 0.200 against a flag-all F1 of 0.117. On Hadoop, B2, B3 and the B3 variant reach MCC 0.10 to 0.12, and B1's model with the best validation AUC (gb) reaches 0.197.
- Spark, Cassandra and VS Code stay near random: every MCC on them is between -0.15 and 0.08.
- Mean MCC over the five projects: B1 0.054 (0.098 with the validation-AUC model), B3 0.046, the B3 variant 0.043, B1 without text and B2 0.008. The text features matter for B1 on HBase (MCC 0.163 with them, 0.020 without), but not elsewhere.
- B3 and its variant flag about half of all instances (threshold 0.5), so their recall is high and so are their false alarms (FAR 0.43 to 0.48).

Caveats: Cassandra has 8 reopened test instances and Hadoop 21, so one instance moves their metrics a lot. Single results are unstable: a small label change can switch the chosen model. The means are computed from the printed per-project metrics (three decimals). Bootstrap confidence intervals and McNemar's test are not computed yet. Ours, B4 and B5 on this sample: `results/predictor/README.md` (Dec 20).

### With the Spark revert rule (Dec 20)

34 reverted Spark fixes whose revert reason was a failure outside the patch, or whose revert was itself reverted, are excluded after the split (`reopen_environment`, `reopen_revert_undone`; main README). The Spark baselines were retrained; the other projects are unchanged. The LLM samples were not redrawn: the excluded keys were dropped (test 1,835 to 1,826, Spark 42 to 33 reopened; validation 2,000 to 1,994), and `llm_sample.py` reproduces exactly that. This rule was decided after the test results were seen.

**Spark** (33 reopened of 201)

| System | Model (val F1) | P | R | F1 | MCC | FAR | AUC | Model (val AUC) | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | nb | 0.006 | 0.091 | 0.011 | -0.029 | 0.196 | 0.525 | ada | 0.017 | 0.545 | 0.033 | 0.035 | 0.387 | 0.646 |
| B1 without text | gb | 0.020 | 0.091 | 0.033 | 0.018 | 0.054 | 0.629 | ada | 0.017 | 0.242 | 0.031 | 0.020 | 0.173 | 0.645 |
| B2 | lr | 0.021 | 0.242 | 0.039 | 0.033 | 0.137 | 0.562 | lr | 0.021 | 0.242 | 0.039 | 0.033 | 0.137 | 0.562 |
| B3 | lr | 0.011 | 0.364 | 0.021 | -0.009 | 0.405 | 0.496 | lr | 0.011 | 0.364 | 0.021 | -0.009 | 0.405 | 0.496 |
| B3 variant | rf | 0.013 | 0.333 | 0.025 | 0.007 | 0.304 | 0.571 | rf | 0.013 | 0.333 | 0.025 | 0.007 | 0.304 | 0.571 |

**Mean over the five projects** (left: models chosen by validation F1; right: by validation AUC)

| System | P | R | F1 | MCC | FAR | AUC | P | R | F1 | MCC | FAR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 0.078 | 0.241 | 0.106 | 0.055 | 0.159 | 0.587 | 0.120 | 0.351 | 0.137 | 0.100 | 0.192 | 0.620 |
| B1 without text | 0.062 | 0.099 | 0.066 | 0.017 | 0.077 | 0.620 | 0.065 | 0.179 | 0.071 | 0.021 | 0.151 | 0.611 |
| B2 | 0.068 | 0.166 | 0.083 | 0.023 | 0.137 | 0.520 | 0.068 | 0.166 | 0.083 | 0.023 | 0.137 | 0.520 |
| B3 | 0.059 | 0.563 | 0.105 | 0.038 | 0.499 | 0.550 | 0.059 | 0.563 | 0.105 | 0.038 | 0.499 | 0.550 |
| B3 variant | 0.061 | 0.514 | 0.106 | 0.041 | 0.434 | 0.588 | 0.059 | 0.496 | 0.103 | 0.037 | 0.425 | 0.586 |

The retrained Spark B1 picks a different model by validation F1 (nb instead of knn). The means barely move: B1 0.055 (0.100 with the validation-AUC model), B3 0.038, the B3 variant 0.041, B2 0.023, B1 without text 0.017.

### Jira direct pushes excluded, VS Code in two groups (Dec 20, current)

- **Exclusion.** Spark, HBase, Hadoop and Cassandra fixes pushed without a PR are excluded after the split (`direct_push`, main README; 117, 152, 105 and 736 instances).
- **Groups.** VS Code is trained as two groups with separate models: `vscode-pr` and `vscode-push` (`common.GROUPS`).
  - Every baseline command accepts them, e.g. `python -m baseline_comparison.b1 vscode-pr vscode-push --with-text --name b1`.
  - A group's split is VS Code's split restricted to the group, so its files (`splits/vscode-pr_split.csv`, `predictions/b1_vscode-push_rf.csv`, ...) cover exactly VS Code's held-out instances of that kind.
  - The single-model `vscode` files are kept for comparison.
- **Samples.** The LLM samples were not redrawn: test 1,826 to 1,805 instances (353 reopened), validation 1,994 to 1,939. `llm_sample.py` draws the negatives as if the excluded instances were still there, then drops them, so it reproduces that.
- **Rerun.** All Jira baselines and both groups were retrained (`data/context/resume/rerun_direct_push.sh`).

**Mean MCC over the six groups** (Spark, HBase, Hadoop, Cassandra, VS Code PR, VS Code direct push; models by validation F1):

| System | Mean MCC |
|---|---|
| B3 | 0.069 |
| B1 | 0.035 |
| B3 variant | 0.027 |
| B1 without text | 0.025 |
| B2 | 0.017 |

On the same scale, ours scores 0.043, B4 0.041 and B5 0.039. Per group, with every metric and the bootstrap: `reports/dataset_changes_and_results_2026-12-20.md`, Part 4.

## B3 in short

- Features (Kamei et al.): ns, nd, nf, entropy, la, ld, lt, fix, ndev, age, nuc, exp, rexp, sexp. History and experience count the non-merge commits of the default branch with a committer date before t\*; the developer is the git author of the submitted head, with `.mailmap` applied. la, ld and entropy come from `git diff --numstat base..head` (the stored diff is used only when a commit is missing from the clone).
- Model: train-median filling, la and ld divided by lt and lt and nuc by nf (denominators at least 1), nd and rexp removed, log(x + 1) except fix, random undersampling of the train negatives (seed 0), stepwise selection on AIC (Kamei et al. use Mallows' Cp), unpenalised logistic regression, threshold 0.5 (Kamei et al.; not tuned on validation).
- Differences from Kamei et al. and from Methodology 4.7 to report: fixed threshold 0.5 instead of a threshold chosen on validation; AIC instead of Mallows' Cp; the variant differs from B3 both in the classifier and in the variable selection.
