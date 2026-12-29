# M1: one turn against the published method (registered)

Registered by the commit that adds this file; no run of the gate came before it.

**Question.** On rows of the one-turn 3D scan we have not used, does our method give a better picture than the published
one (arXiv 2406.01299), as rebuilt and run by us?

## What it can and cannot show
Rows 28 to 40 show the same object making the same movement. A pass means the lead is not a fluke of one row or its
noise. It says nothing about other objects or motions; gate M3 covers those.

## Data
- Moving scan, rows 30, 33 and 39: every third row from 30, leaving out 36, which the dry run used with 35 and 37.
- Reference: the published frames, brightness set per row from the still scan. They fit the still scan's rays to within
  3.5 to 4.8% on rows 28 to 40, and 9% or worse outside.
- `pins.json` holds the SHA-256 of the three scan files and of the code in `motion/`.
- Seen before registering: every second row of the still scan as pictures, and its fit to the reference on rows 26 to
  43. Of the moving scan, rows 35 to 37; rows 30, 33 and 39 were only checked for size and missing values.

## Dry run, rows 35 to 37 (`runs/m1_dry`)
| | Row 35 | Row 36 | Row 37 | Spread (SD) |
|---|---|---|---|---|
| Ours, mean of 3 seeds | 23.29 dB | 23.26 dB | 23.03 dB | 0.05 between seeds, 0.13 over all nine |
| Published method, plain, best in 2,000 passes, one seed a row | 15.76 dB | 15.78 dB | 15.62 dB | 0.09 |
| Lead | 7.53 dB | 7.48 dB | 7.41 dB | |
| Ours without Gaussians | 21.08 dB | 21.02 dB | 20.89 dB | |
| Ours with motion switched off | 14.10 dB | 14.08 dB | 14.07 dB | |

- Our method was improved on these rows after a first dry run (lead 6.82 dB): the search now finds when the part starts
  and stops, and the fit settings changed. All rows show one movement, so this tuning also suits the gate rows. The
  published method keeps its paper's settings. The 3 dB bar was set before the improvement and is unchanged.
- Average lead 7.48 dB, 95% interval 7.34 to 7.62 over the three rows (each with its own seed for theirs).
- Sources: row 36 of the published method is the first 2,000 passes of `runs/rival_cont360_s0.json`; the eight-turn
  scores are in `runs/motion_seq8x45_s0.json` and `runs/rival_seq8x45_s0.json`. The two weakened versions
  are under `simpler` in each of our files.
- 2,000 passes understate the published method a little: on row 36 it gained another 0.16 dB by 10,000.
- The bar can fail: with motion off we are about 1.6 dB behind, and on the eight-turn scan 1.5 dB behind.
- Still object: no motion reported on any of the three rows (error ratio 0.97; motion needs 0.5 or less).
- Kaggle's saved frames rescored here give the same scores.

## Bar (set by the owner, 29 Dec 2026: "use the 3 dB bar and one row for raised")
**Our lead, averaged over the three rows, is at least 3 dB**, and no motion is reported on the still scan's
rows 30, 33 and 39. The paper reports 17.39 dB for a version we could only run to 15.66; that is 1.45 dB above the best
score of our copy (15.94), so a 2 dB lead would leave almost nothing over their published number.

The published method's score on a row is its best during training, of the versions run on that row.

## Runs, one seed per row (rows differ more than seeds do)
| Row | Seed | Ours | Plain, 10,000 passes | Penalty raised, 8,000 passes |
|---|---|---|---|---|
| 30 | 3 | yes | yes | yes |
| 33 | 4 | yes | yes | no |
| 39 | 5 | yes | yes | no |

The raised version runs on row 30 only (owner, 29 Dec 2026), so the other two rows could understate the published
method. It scored 0.28 dB below plain on row 36, and would have to beat plain by about 4.5 dB on every row to change the verdict.

Kaggle: about 16.6 GPU hours, in sessions of 6.8 and 9.8. They start only when the owner says so; our own runs
come first, and nothing about our method, the bar or the rows changes in between.
Ours takes about 4 minutes and 2 GB a run on this computer.

## Validity (INVALID, not FAIL)
- A run crashes, diverges or is cut off, or an input's SHA-256 differs. It may be replaced once.
- Kaggle's saved frames rescored here differ by more than 0.01 dB.
- Our copy no longer matches the paper's plain version within 1 dB on both 2D scans (it does: +0.52 and +0.76 dB).

Also reported, not judged: our lead over the paper's 17.39 dB, their score at the end of training, our score without
Gaussians, path error.

**Prediction:** a lead of 7 to 8 dB.

## Running it
`runs/m1` is empty when this is registered, so no older result can be mistaken for a run of the gate.

Results go to `runs/m1` as `ours_r30`, `still_r30`, `plain_r30`, `raised_r30` and so on, each a .json and an .npz. Then
`python gates/m1/verdict.py` checks the validity rules, applies the bar and writes `result.json`. It does not check the
last rule, the 1 dB match, which is settled above. Only the published method's final frames are saved, so its best score
during training is read from the run, not scored again.

Lints checked: A4 (both methods scored on the same frames; ours fits 80 exposures, theirs all 90, which favours
theirs), A10 (cost from full-length runs), A18 (Kaggle rescored here), A26 (gate rows loaded, not scored), A31 (one
seed a row, as the bar averages), A37 (what a pass leaves out), A42 (hashes).
