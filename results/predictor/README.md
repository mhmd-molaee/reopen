# Predictor runs

## HBase validation pilot (Dec 2026)

155 HBase bugs from the **validation** split (`hbase_val_pilot_sample.csv`): the 31 that were labelled reopened when the sample was drawn, and 124 of the 603 others (weight 603/124). Four of the 31 were relabelled on Dec 18 as backports, which leaves 27 reopened bugs. These numbers are for developing the prompt and are not results for the paper.

| Files | Prompt and rule | Contexts |
|---|---|---|
| `hbase_val_{b4,b5,rag}_luna.jsonl` | v1: a reopen needs an unhandled condition (gap) or broken unmodified code (break) | v1 |
| `hbase_val_{b4,b5,rag}_luna_v2.jsonl` | v2: a cited mistake in the patch's own lines (defect) also counts | v2: short build and configuration files are kept first |

Scored on the corrected labels (`ground_truth` in the v1 files still holds the old ones). Precision, MCC and the false-alarm rate are weighted to the full split.

| System (GPT-6 Luna unless named) | Version | Reopened bugs caught | False alarms | Precision | MCC | False-alarm rate |
|---|---|---|---|---|---|---|
| B4 | v1 | 3 / 27 | 12 / 128 | 0.049 | 0.010 | 0.096 |
| B4 | v2 | 4 / 27 | 21 / 128 | 0.038 | -0.011 | 0.168 |
| B5 | v1 | 4 / 27 | 12 / 128 | 0.064 | 0.035 | 0.096 |
| B5 | v2 | 3 / 27 | 23 / 128 | 0.027 | -0.035 | 0.178 |
| Ours (rag) | v1 | 5 / 27 | 20 / 128 | 0.049 | 0.014 | 0.160 |
| Ours (rag) | v2 | 4 / 27 | 27 / 128 | 0.030 | -0.031 | 0.210 |
| Ours (rag), GPT-6.2 Sol | v2 | 10 / 27 | 53 / 128 | 0.038 | -0.020 | 0.418 |
| Ours (rag), GPT-6.2 Sol | v2 answers, v1 rule (defects do not count) | 9 / 27 | 31 / 128 | 0.058 | 0.043 | 0.242 |

No system is better than chance in either version. Answers that rest on a defect alone were right for 4 bugs and wrong for 27, summed over the three systems. Of the 18 bugs that `rag` v2 flags with a defect and that were not reopened, the cited lines changed before the merge in 9, were merged unchanged in 8, and could not be compared in 1.

GPT-6.2 Sol (`hbase_val_rag_sol_v2.jsonl`, about $7 for the 155 bugs) flags more bugs, but no more selectively than Luna: its MCC is still about 0. It reports insufficient evidence for 87 of the 155 bugs. Its explanations are more specific. For HBASE-26833, 27066 and 27152 it names the problem that caused the reopen, which Luna does not.

## VS Code validation pilot, GPT-6 Luna (Dec 2026)

155 VS Code bugs from the validation split (`vscode_val_pilot_sample.csv`): 31 of the 404 reopened bugs and 124 of the 3,414 others, drawn at random (seed 0) from `llm_val_sample.csv`. Reopened bugs weigh 404/31, the others 3,414/124. Only our system was run (`vscode_val_rag_luna_v2.jsonl`), because the credit ran out.

| Rule | Reopened bugs caught | False alarms | Precision | MCC | False-alarm rate |
|---|---|---|---|---|---|
| v2 (defects count) | 7 / 31 | 27 / 124 | 0.109 | 0.006 | 0.218 |
| v1 on the same answers (defects do not count) | 5 / 31 | 20 / 124 | 0.106 | 0.000 | 0.161 |

The precision equals the share of reopened bugs in the split (10.6%), so the labels are again at chance. Most VS Code reopens are genuine ("still seeing this"), unlike the HBase backports, so the result is not caused by HBase alone.

## Both pilots again, GPT-6 Luna through the OpenAI API (Dec 18)

Rerun after the labels changed: reopens that nothing confirms (no new code, no revert, no follow-up issue) are now excluded (`reopen_unconfirmed`). This removed 4 VS Code pilot bugs and no HBase ones; both pilots now hold 27 reopened bugs. Inputs: `data/context/predictor/<project>_val_pilot3.jsonl`, the v2 prompt and contexts. Weights are recomputed from the new validation split (`<project>_val_pilot3_sample.csv`). Files: `<project>_val_{b4,b5,rag}_luna_openai.jsonl`, about $1.50 for all six runs. GPT-6 Luna rejects temperature 0 on the OpenAI API, so these runs use its default temperature and are not exactly repeatable.

"p" is a one-sided Fisher test of whether reopened bugs are flagged more often than the others.

| Project | System | Reopened bugs caught | False alarms | Precision | MCC | p |
|---|---|---|---|---|---|---|
| HBase | B4 | 6 / 27 | 24 / 128 | 0.050 | 0.018 | 0.43 |
| HBase | B5 | 7 / 27 | 19 / 128 | 0.072 | 0.062 | 0.13 |
| HBase | Ours (rag) | 5 / 27 | 24 / 128 | 0.042 | -0.001 | 0.60 |
| VS Code | B4 | 8 / 27 | 16 / 124 | 0.165 | 0.129 | 0.04 |
| VS Code | B5 | 5 / 27 | 24 / 124 | 0.076 | -0.006 | 0.63 |
| VS Code | Ours (rag) | 8 / 27 | 24 / 124 | 0.116 | 0.069 | 0.18 |

The share of reopened bugs is 4.3% in the HBase validation split and 7.9% in VS Code's. Without the patch-defect finding (the v1 rule applied to the same answers), every system has fewer false alarms, and MCC stays between 0.01 and 0.07. Only one of the twelve comparisons reaches p < 0.05, about what chance gives.

## t\* at the merge, review comments, and the "unclear" rule (Dec 19)

Inputs rebuilt with t\* at the PR's merge (team decision, Dec 18): the patch as merged, and the PR's review discussion before the merge (`inputs.review`, with one line per CI report). Patches inflated by upstream merges into the PR branch were corrected first. HBase's 8 pilot reopens that failed only on another branch are excluded (`reopen_other_branch`), which leaves 19 reopened HBase bugs of 147 and 27 of 150 for VS Code. GPT-6 Luna through the OpenAI API. Files: `<project>_val_<system>_luna_<tag>.jsonl`.

Runs:
- `merge`: first run at the merge.
- `merge2`, `merge2b`, `merge2c`: three runs of a stricter prompt (a defect must surface in normal use; wording, logging and process requests are not gaps; CI results are taken into account), to measure run-to-run noise.
- `merge3`: a second retrieval pass (`context/followup.py`) for the bugs the `merge2` run could not decide. It added the code the model said was missing (named symbols, the changed functions in full, a search with the request as query, diffs omitted for space). It flagged none of the 12 reopened bugs it looked at again, added 8 false alarms, and left most bugs unclear; not used further.
- `merge4`: `merge2` plus one rule: approvals, "LGTM", "tested it" and a passing CI do not show that a fix is complete.

Reading the misses showed that most reopened bugs the model missed were ones it had marked "unclear" (it could not verify a condition from the material), which the decision rule counted as not reopened. The reported label is now `InstanceResult.decision`: reopen when the final label is reopen or any condition is unclear. With that rule (caught / reopened, false alarms / not reopened):

| System | HBase caught | HBase false alarms | HBase MCC | VS Code caught | VS Code false alarms | VS Code MCC |
|---|---|---|---|---|---|---|
| Ours, `merge2` / `2b` / `2c` | 8, 9, 7 / 19 | 40, 41, 43 / 128 | 0.040, 0.056, 0.012 | 15, 15, 18 / 27 | 52, 50, 59 / 123 | 0.073, 0.082, 0.101 |
| Ours, `merge4` | 11 / 19 | 38 / 128 | 0.105 (p 0.02) | 18 / 27 | 58 / 123 | 0.106 (p 0.05) |
| B5, `merge2` | 9 / 19 | 35 / 128 | 0.077 | 17 / 27 | 51 / 123 | 0.118 |
| B4, `merge2` / `2b` | 12, 11 / 19 | 32, 37 / 128 | 0.149, 0.109 | 18, 15 / 27 | 47, 59 / 123 | 0.157, 0.041 |

With the final label alone, every system caught 1 to 3 of the 19 HBase reopens and 1 to 8 of the 27 VS Code ones, with MCC between -0.05 and 0.10.

What the runs show:
- The "unclear" rule roughly triples recall for every system (to 37-67%), at a false-alarm rate of 25-48%.
- Runs of the same system differ by up to 0.12 MCC (B4 on VS Code: 0.157 and 0.041), so single runs cannot rank systems that are this close.
- Telling the model that approvals are not evidence lifted ours to the top of its range on both projects (`merge4`). Ours is now level with B4 and B5, not better.
- "Unclear" mostly means the model says material is missing (90% of cases). It correlates with patch size: on VS Code, flagging the largest patches catches as many reopens. Giving it the code it asked for (`merge3`) did not resolve it.
- Of the 19 HBase misses, about 5 are reopens no patch can predict (no reason given, CI machine setup, failures tracked in other issues) and 4 are breakages of build or CI tooling; 3 were retrieval misses (a remaining `System.currentTimeMillis()` the patch should have replaced, a test method that broke, a minified CSS diff hidden as vendored).

Cost: about $0.45 per system and project; all Dec 19 runs together about $4.

### Later Dec 19 runs: cutting false alarms

Further changes, all on ours (rag, GPT-6 Luna); no baselines were run:
- `merge5`: the model marked each condition central or side, and was told to use "unclear" only when the material was missing. HBase improved, but VS Code lost 8 reopens (it became overconfident, and some reopen reasons were marked "side"); reverted.
- `merge6`: the verdict says whether missing evidence is code in the repository or something only a run would show (`missing_evidence_kind`). Runtime-only evidence was mostly false alarms.
- `merge6b`, `merge6c`: two repeats of `merge6`, to measure noise.
- `merge7`: `merge6` plus a list of things that are not gaps (visual polish, extra log fields, unreported edge cases, process requests). Reverted: within noise, and it lost VS Code reopens.

The decision rule (`InstanceResult.decision`) became: reopen when there is a validated gap or a break, or when a condition taken from the bug report (an `[R#]` source) is unclear and the missing evidence is not runtime-only. A patch defect on its own no longer counts (over five runs: 5 reopened, 43 not).

| Run | HBase caught | HBase false alarms | HBase MCC | VS Code caught | VS Code false alarms | VS Code MCC |
|---|---|---|---|---|---|---|
| `merge2` / `2b` / `2c` | 7, 9, 6 / 19 | 26, 32, 30 / 127 | 0.069, 0.087, 0.031 | 15, 14, 17 / 27 | 44, 44, 54 / 123 | 0.111, 0.090, 0.104 |
| `merge4` | 10 / 19 | 26 / 126 | 0.135 | 17 / 27 | 53 / 124 | 0.110 |
| `merge6` / `6b` / `6c` | 9, 7, 9 / 19 | 31, 38, 30 / 126 | 0.091, 0.025, 0.095 | 18, 13, 15 / 27 | 45, 42, 44 / 124 | 0.169, 0.081, 0.112 |
| `merge7` | 10 / 19 | 27 / 126 | 0.130 | 15 / 27 | 42 / 124 | 0.122 |
| vote, 2 of `merge6` x3 | 8 / 19 | 33 / 126 | 0.062 | 15 / 27 | 42 / 124 | 0.122 |
| vote, 4 of 5 (`6`, `6b`, `6c`, `4`, `7`) | 6 / 19 | 21 / 126 | 0.069 | 14 / 27 | 32 / 124 | 0.157 |

What the runs show:
- Three runs of one prompt span 0.07 MCC on HBase and 0.09 on VS Code. No prompt change since `merge2` is clearly better than another; ours sits at about MCC 0.1 on both projects.
- A majority vote over repeated runs (`python -m predictor vote`) does not beat a single run on average. A stricter vote trades recall for false alarms at about the same MCC.
- Every kind of flag has about the same precision over eight runs: gaps 20%, breaks 20%, unclear 26%, against base rates of 13% (HBase) and 18% (VS Code). No kind of flag can be dropped to cut false alarms without losing as many reopens.
- Unclear flags on reopened and on not-reopened bugs look the same: number of conditions, share unclear, kind of missing evidence.
- Some HBase "false alarms" are fixes that did break something, but the follow-up went into a new issue instead of a reopen. The gap the model found in HBASE-27270 ("the bulkload-specific limit is not selected because the new name check is always false") is the bug filed 16 days later as HBASE-27325, which Jira marks "is broken by HBASE-27270". HBASE-27426, 27498 and 27788 likewise have a later issue marked "is caused by" them. Five pilot negatives have such a link. Ours flagged them in 30 of 40 runs, against 22% for other negatives and 44% for reopened bugs. Across the usable data, such links (Regression or Problem/Incident, outward, to a later issue) exist for 91 of 2,994 HBase negatives, 86 of 1,256 Hadoop, 102 of 2,055 Cassandra and 24 of 3,042 Spark. These are the "missed reopens" the labelling rule leaves out on purpose; counting them would be a team decision.

Cost: about $6 for these runs.

### Rescored with fixes that caused a later bug counted as reopened (Dec 19, team decision)

`build` now counts a Jira issue as reopened when Jira links it as breaking or causing a Bug filed after t\* (see the main README). Four HBase pilot negatives flipped (HBASE-27270, 27426, 27498, 27788), which gives 23 reopened of 147; VS Code has no such links and is unchanged. The existing runs were rescored without new model calls (unweighted counts and MCC, weighted MCC in brackets):

| Run | Old labels: caught, false alarms, MCC | New labels: caught, false alarms, MCC |
|---|---|---|
| Ours `merge2` / `2b` / `2c` | 7, 9, 6 / 19; 27, 33, 31 / 128; .125, .160, .057 | 10, 13, 9 / 23; 24, 29, 28 / 124; .208, .266, .139 (.212, .272, .170) |
| Ours `merge4` | 10 / 19; 28 / 128; .236 | 11 / 23; 27 / 124; .216 (.097) |
| Ours `merge6` / `6b` / `6c` | 9, 7, 9 / 19; 31, 39, 31 / 127-128; .173, .046, .173 | 11, 10, 12 / 23; 29, 36, 28 / 123-124; .198, .113, .240 (.139, .139, .212) |
| Ours `merge7` | 10 / 19; 28 / 128; .236 | 13 / 23; 25 / 124; .302 (.248) |
| B4 `merge2` / `2b` | 12, 11 / 19; 31, 36 / 128; .287, .214 | 12, 13 / 23; 31, 34 / 124; .217, .227 (.037, .140) |
| B5 `merge2` | 7 / 19; 25 / 128; .141 | 8 / 23; 24 / 124; .136 (.069) |

Over the eight runs, ours averages MCC .21 (weighted .19) with the new labels, against .15 (.08) with the old. B4 averages .22 (.09) and B5 .14 (.07). Ours flagged the four flipped bugs in 22 of 32 run-instances; the margin over B4 in weighted MCC rests on those four bugs, which carry large sample weights.

The baselines B1 to B3 and the LLM test and validation samples were built on the old labels. Hadoop and Cassandra gain the most positives, so their results are the most out of date.

## Test results (Dec 20): every system on the same LLM test sample

All three LLM systems ran once with GPT-6 Luna (OpenAI API) on the LLM test sample: 1,835 instances, 367 reopened (`baseline_comparison/output/llm_sample/llm_test_sample.csv`; labels with caused-later bugs). The prompt is `merge6` with the decision rule of Dec 19. Inputs are `data/context/predictor/<project>_test.jsonl`; results are `test/<project>_test_<rag|b4|b5>_luna.jsonl`, and the metrics are `test/metrics_test_llm.csv`. Every call succeeded (one B5 call was retried). Cost: about $12.

Metrics are weighted by `sample_weight`, exactly as for the baselines in `baseline_comparison/README.md`. "Caught" and "false alarms" are unweighted counts. B1 and B3 are the models chosen by validation F1.

| Project | Reopened | Ours: caught, false alarms | Ours F1 / MCC | B4 F1 / MCC | B5 F1 / MCC | B1 F1 / MCC | B3 F1 / MCC |
|---|---|---|---|---|---|---|---|
| Spark | 42 of 210 | 12, 44 | .031 / .007 | .053 / .054 | .032 / .009 | .013 / -.036 | .040 / .031 |
| HBase | 39 of 195 | 22, 48 | .182 / .132 | .144 / .066 | .144 / .066 | .200 / .163 | .157 / .105 |
| Hadoop | 21 of 105 | 12, 32 | .193 / .106 | .226 / .150 | .196 / .105 | .107 / .040 | .193 / .117 |
| Cassandra | 8 of 40 | 3, 15 | .029 / -.026 | .021 / -.052 | .024 / -.035 | .058 / .035 | .033 / -.017 |
| VS Code | 257 of 1,285 | 116, 380 | .140 / .043 | .128 / .019 | .146 / .053 | .153 / .068 | .121 / -.005 |
| **Mean** | | | **.115 / .052** | .114 / .047 | .108 / .039 | .106 / .054 | .109 / .046 |

Mean precision, recall and false-alarm rate: ours .068, .450, .358; B4 .069, .397, .318; B5 .066, .362, .302; B1 .078, .242, .163; B3 .061, .576, .480.

Paired bootstrap of the mean MCC (instances resampled within each project, 2,000 replicates; `data/context/resume/boot_test.py`): ours minus B4 +.005 [-.025, +.036], minus B5 +.013 [-.016, +.043], minus B1 -.002 [-.102, +.058], minus B3 +.006 [-.044, +.056]. No difference is significant.

What the results show:
- Every system is close to chance on average (mean MCC .04 to .05). Ours has the highest recall of the LLM systems and the highest mean F1, by a margin the bootstrap cannot separate from noise.
- Ours is clearly ahead of B4 and B5 on HBase only (22 of 39 caught against 15). B4 leads on Spark and Hadoop.
- Spark: only 6 of the 42 reopened instances are Jira Bugs; the rest are improvements, sub-tasks and features. 26 were reverted, mostly with no reason given, and 11 of them are CI, build or test changes (an R version in a Windows CI job, dependency upgrades, new CI jobs) that failed in environments the patch does not show. Some reopens look administrative: SPARK-47684 and SPARK-48823 were closed again with the same pull request. SPARK-42965 and SPARK-48322 share one pull request, as do SPARK-49122 and SPARK-49249.
- Cassandra: 8 reopened instances are too few to judge. Three of the five misses failed only in tests: a test profile, the separate dtest repository, and a unit test.
- Ours named the real defect in two missed Spark instances, but the decision rule does not count a patch defect on its own: the reversed traversal order in SPARK-49977 (filed later as SPARK-50749), and the failing test assertion in SPARK-48172 ("Reverted to restore CI"). Such defects were reopens in 6 of 14 test instances, but in only 7 of 30 validation run-instances (HBase 6 of 9, VS Code 1 of 21), so the rule was left unchanged.

### With the Spark revert rule (Dec 20)

After the results above, the Spark reopens were audited: 99 reverted Spark fixes, with the revert reasons read from the reopen comments, the revert commits and the fix PR's comments after the merge (`data/raw_revert/spark/`, `data/context/resume/fetch_reverts.py`). The rule was fixed before the reasons were read, and no system's predictions were looked at while classifying. A revert is excluded when its reason is a failure outside what the patch and its base revision show (another branch, a non-default build profile or cross-build, another Python or pandas version or OS, the CI, release or dev-tool machinery, an upstream bug, a change merged after the PR's base), or when the revert was itself reverted (`reopen_data/labels/spark_reverts.csv`). That excludes 34 instances, 9 of them in the test sample; Spark's test reopens go from 42 to 33. The split and the rest of the sample are unchanged, and the LLM predictions were reused. The Spark baselines were retrained.

| Project | Reopened | Ours: caught, false alarms | Ours F1 / MCC | B4 F1 / MCC | B5 F1 / MCC | B1 F1 / MCC | B3 F1 / MCC |
|---|---|---|---|---|---|---|---|
| Spark | 33 of 201 | 10, 44 | .026 / .010 | .047 / .060 | .030 / .018 | .011 / -.029 | .021 / -.009 |
| Other four | unchanged | | | | | | |
| **Mean** | | | **.114 / .053** | .113 / .048 | .108 / .041 | .106 / .055 | .105 / .038 |

Bootstrap of the mean MCC (`boot_test.py`, B1 Spark model now nb): ours minus B4 +.005 [-.026, +.035], minus B5 +.012 [-.017, +.044], minus B1 -.002 [-.103, +.057], minus B3 +.015 [-.034, +.063]. Nothing changes: Spark stays near chance for every system, because most of its remaining reopens are reverts of features and improvements, reverted for test failures, regressions or design reversals that the patch-to-issue check does not target. Both sets of results are reported; the rule was decided after seeing the test results.

### Bigger patch budget for the cut-short patches (Dec 20, after the test results)

155 test-sample patches (Spark 34, HBase 26, Hadoop 26, Cassandra 19, VS Code 50) were longer than the 9,000-token patch budget, so the model saw only part of the diff. On them ours had MCC -.080 (30 of 45 reopens caught, 82 false alarms) against B1's +.113. Their contexts were rebuilt with a 30,000-token budget (`python -m context.build <project> --split test --keys data/context/resume/bigpatch_<project>.txt --patch-budget 30000`); 118 of the 155 now show the whole diff. Ours, B4 and B5 were rerun on them (`test/<project>_test_<system>_luna_bigpatch.jsonl`, $1.58); the other bugs keep their results. Scores: `BIGPATCH=1 python data/context/resume/score_test.py` (`test/metrics_test_llm_bigpatch.csv`).

| On the 155 bugs (45 reopened) | 9k patch: caught, false alarms, MCC | 30k patch: caught, false alarms, MCC |
|---|---|---|
| Ours | 30, 82, -.080 | 19, 47, -.005 |
| B4 | 30, 82, -.080 | 15, 45, -.071 |
| B5 | 28, 75, -.057 | 23, 46, +.085 |

| Mean over five projects, weighted (with the Spark revert rule) | Ours | B4 | B5 | B1 | B3 |
|---|---|---|---|---|---|
| MCC, 9k patch | .053 | .048 | .041 | .055 | .038 |
| MCC, 30k patch for the 155 | .027 | .027 | .042 | .055 | .038 |
| F1, 30k patch for the 155 | .096 | .096 | .104 | .106 | .105 |

Seeing the whole patch halves the false alarms on these bugs, but it removes as many reopens caught: with a cut patch the model flagged most large patches as "cannot verify", and large patches do reopen more often (29% against 19%). Ours' mean falls from .053 to .027 (Hadoop .106 to -.041, HBase .132 to .087; Spark .010 to .039 and Cassandra -.026 to .000 rise). Bootstrap: ours minus B1 -.029 [-.128, +.031]. The reported configuration stays the 9k budget, which was fixed before the test run; this rerun is reported as a post-hoc experiment that did not help.

### GPT-6.2 Sol with the 30k patch, HBase and Hadoop (Dec 20, after the test results)

Ours only, on the cut-short patches of two projects (52 bugs, 20 reopened; `test/<project>_test_rag_sol_bigpatch.jsonl`; about $4.80 at an assumed $2 / $12 per million input / output tokens). Sol writes about 4,000 output tokens per bug against Luna's 2,000.

| Cut-short bugs | Luna 9k: caught, FA, MCC | Luna 30k | Sol 30k | B1 |
|---|---|---|---|---|
| HBase (10 of 26 reopened) | 8, 12, +.058 | 4, 10, -.220 | 9, 15, -.068 | 7, 8, +.197 |
| Hadoop (10 of 26) | 9, 14, +.038 | 3, 12, -.443 | 10, 14, +.228 | 0, 3, -.286 |

| Whole project, weighted MCC | Luna 9k | Luna 30k | Sol 30k for the cut-short bugs | B1 |
|---|---|---|---|---|
| HBase | .132 | .087 | .134 | .163 |
| Hadoop | .106 | -.041 | .132 | .040 |

Sol flags 48 of the 52 large patches: it catches 19 of the 20 reopens, with 29 false alarms out of 32. That is the size signal again (flag every large patch), not a sharper reading. At project level Sol matches Luna 9k on HBase and is slightly ahead on Hadoop, within noise. With Sol on these two projects and Luna 9k elsewhere, ours' five-project mean would be about .059 against B1's .055. That mix of models was chosen after seeing test results, so it is not a valid headline comparison.
