# M3: several parts moving separately (registered)

Registered by the commit that adds this file; no run of the gate came before it.

**Question.** From one turn of 90 exposures, does the search find how many parts move, and each part's own path, in scenes
it has never seen?

## What it can and cannot show
The scenes are simulated, so the true paths are known exactly. A pass says the search works on scenes like these: two
solid parts that each move in a straight line at a changing speed while turning, among things that stay still. It says
nothing about bent paths, which one turn cannot tell from a change of speed, about parts that change shape, or about real
scans with several moving parts.

## Data
- `motion/sim.py` makes each scene, with its noise, from a seed. Seeds 1000 to 1019 have two moving parts, 1020 to 1024
  have none.
- 70 exposures fit, 10 choose, 10 only score.
- `pins.json` holds the SHA-256 of the code.
- Seen before registering: seeds 0 to 41 and 100 to 159. No seed from 1000 up has been generated.

## Dry run (`runs/m3_dry2`, made with the code pinned here)
| Scenes | Seeds | Fully right | Largest path error | Largest centre error |
|---|---|---|---|---|
| Two parts | 130 to 149 | 20 of 20 | 0.38 px | 1.11 px |
| None | 150 to 154 | 5 of 5 | | |
| Three parts, not in this gate | 155 to 159 | 4 of 5: seed 155 missed a part | 0.35 px in the four | 0.94 px in the four |

- An earlier, slower search got 19 of 20 two-part scenes on seeds 100 to 119 and missed a part in seed 116
  (`runs/m3_dry`).
- The bar can fail: a search that is right on 80% of scenes would pass about one time in five.
- Turning at the part's rim was off by up to 1.84 px in two-part scenes, so turning is reported only.
- On still scene 21 the search once took specks of noise for 35 parts and did not finish in an hour. It now keeps at
  most the 6 heaviest pieces.
- These runs were made on Kaggle's CPU machines. A two-part scene took 48 to 195 seconds.

## Limits (set by the owner, 1 Jan 2027)
M3 passes if both hold:
1. **Moving scenes:** at least **18 of the 20** two-part scenes are fully right. That means exactly two parts found, each
   path within **1 px** of the truth, RMS over the middle 80% of the scan, and each part's centre within **3 px** of the
   true one.
2. **Still scenes:** no moving part found in any of the 5.

The path is measured at the point of the found part that follows the true path best, because the motion alone does not say
which point is the part's middle. The 3 px limit is on the distance from that point to the found centre.

## Runs
Each scene once:

```
python gates/m3/run.py SEED --parts 2      # seeds 1000 to 1019
python gates/m3/run.py SEED --parts 0      # seeds 1020 to 1024
python gates/m3/verdict.py
```

All on one computer. `runs/m3` does not exist when this is registered.

## Validity (INVALID, not FAIL)
A run crashes, diverges or is cut off, or a pinned file differs. It may be replaced once. A valid FAIL is not rerun.

Also reported, not judged: how well each part's turning is found, and the error on unseen exposures.

**Prediction:** a pass, with 19 or 20 of the 20 two-part scenes right.
