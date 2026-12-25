# RQ2: manual check of reopen explanations

RQ2 asks whether the explanation names the reason the fix later failed. This note is the rating procedure. The sample, the blank rating sheets, and the agreement scores are produced by `python -m rq2`.

The check uses the test run of our system (`results/predictor/test/<project>_test_rag_luna.jsonl`). Validation cases were used to develop the prompt, so they stay out of the reported sample.

## What is being judged

A case enters the sampling frame when both of these hold:

- the stored label says the fix failed (a counted reopen, or a later bug that the tracker links as caused by this fix);
- the system's reported decision is `reopen`, so the explanation claims a reason.

Spark reverts that the labelling rule excludes (environment-only failures, and reverts that were themselves undone) are left out of the frame.

The sample is 36 unique cases.

- 12 cases are shared. All four raters label each of them. Fleiss' kappa is computed on these 12.
- The other 24 cases are split evenly. Each rater labels 6 cases that nobody else labels.

Each person therefore labels 18 cases: the 12 shared cases and 6 cases of their own. Across the four of you, that is 36 unique cases.

The 36 cases are spread across the five projects. Each project that has enough frame cases contributes at least 2. The rest of the slots follow the number of frame cases in each project. The draw and the assignment use seed 0. The same four names, in the same order, always rebuild the same sheets.

Read this codebook and freeze it before anyone opens a packet. Do not change a label definition after rating has started.

## Labels

Use exactly one label per case.

| Label | Use it when |
|---|---|
| `correct` | The explanation names the same failure that the later record gives as the reason the fix failed. The wording may differ. A true remark that is not that reason is not enough. |
| `partial` | The explanation is in the right area, or it names a real contributing problem, and the later record gives a different main reason, or it names only one of several reasons the later record treats as necessary. |
| `incorrect` | The explanation names a failure the later record does not support, or it gives no usable cause. |
| `unjudgeable` | The later thread, the revert, and any linked follow-up give no technical reason. "Still broken", with nothing further, is unjudgeable. |

Rules that decide the close cases:

1. The answer key is what happened after the prediction time printed on the packet. Comments from before that time were available to the model. They are background, and they are not the answer key.
2. Read the reopen comment, the later fix or revert, and any issue linked as caused by this fix. The excerpt in the packet is a starting point. The tracker page is the source.
3. A short reopen comment can still be judgeable when the later fix shows the specific mistake.
4. A wrong citation does not by itself make a right cause `incorrect`. Write the bad citation in the note.
5. Judge the explanation that was written. Do not replace it with a better explanation you can see after reading the thread.
6. If the later record is only a process note (backport, wrong issue type, revert of the revert), the case should not have been sampled. Mark it `unjudgeable` and say so in the note.

`unjudgeable` cases stay in the agreement score. They leave the accuracy denominator, because there is no recorded cause to match.

## Procedure

1. Build the sample from the repository root, with the four names in a fixed order:

```bash
PYTHONPATH=src python -m rq2 sample --out results/rq2 --raters name1,name2,name3,name4
```

This writes `results/rq2/ratings_<name>.csv` for each person. The sheet lists that person's 18 cases. The packet itself does not say whether the case is shared.

2. Each rater labels the cases on their own sheet, independently, in `results/rq2/ratings_<name>.csv`. Do not discuss a shared case until every rater has submitted that file. The packet shows the issue, the prediction time, and the explanation.

3. Compute agreement before any discussion of the shared cases:

```bash
PYTHONPATH=src python -m rq2 score --dir results/rq2
```

This writes `results/rq2/agreement.json` and prints Fleiss' kappa on the 12 shared cases, a bootstrap interval, and raw agreement. The score refuses a sheet that skips an assigned case or uses a label outside the four above.

4. After the agreement score is saved, discuss only the shared cases where the four labels differ. Write one adjudicated label per shared case to `results/rq2/adjudicated.csv` (`case_id,label,note`).

5. Score again with the adjudicated file:

```bash
PYTHONPATH=src python -m rq2 score --dir results/rq2 --adjudicated results/rq2/adjudicated.csv
```

The accuracy rate uses all 36 cases. A shared case takes the adjudicated label. A case labelled by one person keeps that person's label. The report gives the strict `correct` rate, the `partial` share, and a Wilson 95% interval. Say in the paper that 24 of the 36 accuracy labels come from a single rater.

## What the paper can say

Report the frame size, the 36 cases, the project counts, raw agreement and Fleiss' kappa on the 12 shared cases, the number of unjudgeable cases, and the strict accuracy with its count and Wilson interval.

Twelve shared cases is a small agreement sample, and the interval will be wide. On 36 cases, 25 correct is 69%, and the 95% Wilson interval is about 53% to 82%. Write the observed rate and the interval. The sentence "at least 70%" is supported only when the lower end of that interval is at least 0.70.

Kappa describes agreement among the four raters. The accuracy rate describes the explanations. Report both.
