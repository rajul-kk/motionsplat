# M2: one turn in 3D (registered)

Registered by the commit that adds this file; no run of the gate came before it.

**Question.** Does the 3D fit recover the moving part's path, in all three directions, and predict unseen exposures of the
one-turn scan nearly as well as those of a still object?

## What it can and cannot show
The one-turn scan shows the same object and in-slice movement as the development scans, so a pass says the method holds
in 3D from a single turn. It says nothing about other objects or motions; gate M3 covers those.

## Data
- One-turn scan and still scan (STEMPO, binning 32), detector rows 27 to 73, every fourth of 360 exposures. In rows 0 to
  26 the object is wider than the detector.
- 80 exposures fit, 10 only score. The search uses 70 of the 80 to fit and 10 to choose the motion.
- `pins.json` holds the SHA-256 of the scan files and of the code.
- Seen before registering: 2D runs on the one-turn scan's rows 30, 33, 35, 36, 37 and 39, with their path scores. The motion
  search was developed on row 36, which is also the row it uses here. No 3D fit of the one-turn scan has been run and the
  height of the part in it has not been measured.

## Dry run (`runs/m2_dry`, made with the code pinned here)
| | Seed | Error on unseen exposures | Against the still scan | Path in the slice, middle 80% | Path along the axis |
|---|---|---|---|---|---|
| Still scan | 0 | 0.0224 | 1 | no motion reported | |
| Eight turns | 0 | 0.0304 | 1.36 | 0.28 px | 0.045 px |
| Eight turns | 1 | 0.0302 | 1.35 | 0.28 px | 0.045 px |
| Eight turns | 2 | 0.0303 | 1.35 | 0.28 px | 0.040 px |

- Each row solved alone: 0.0317 on the still scan, 0.0398 on eight turns, 1.78 times the 3D still fit.
- **The eight-turn scan misses the ray limit** (1.35 to 1.36). It is the harder scan for this measure: in 2D on row 36 it gives 1.45
  times the still scan's error, while the one-turn scan gives 1.01 to 1.04 on rows 35 to 37 (`runs/m1_dry`).

## Limits (set by the owner, 30 Dec 2026)
M2 passes if all four hold:
1. **Ray error:** the one-turn scan's error on the 10 unseen exposures is at most **1.25 times** the still scan's.
2. **Path in the slice:** within **1 px** (1.19 mm) of the motor record, RMS over the middle 80% of the scan, constant
   offset removed.
3. **Path along the axis:** within **0.15 px** of the part's measured top edge, RMS over the whole scan in means of ten
   exposures, constant offset removed.
4. **Still scan:** no motion reported.

A motion the search misses on the one-turn scan is a FAIL.

The limits can fail. With motion off, the 2D ray error is about 9.8 times the still scan's. On eight turns a path with no movement
along the axis is 0.33 px from the edge, and one moving the wrong way 0.67 px.

## The measured top edge
The motor record has no movement along the axis, but the part sinks by about 1 px in the eight-turn scan. Its top edge
lies near row 41, so its height is measured from how much of its shadow is missing in rows 38 to 43, compared with rows 34
to 37 (`edge_height` in `motion/volume.py`). This uses no Gaussians, but it is not fully independent: it uses the 2D
search's path, a start image of the part, and all 90 exposures, 80 of which also fit the Gaussians. On a made-up
one-turn scan with a known 2 px drop it is right to within 0.05 px, measured as in limit 3 (`tests/test_volume.py`).

## Runs
One run each with seed 3, not used in the dry run, on one computer:

```
python -m motion.volume cont360 --seed 3 --out runs/m2/one_turn.json
python -m motion.volume static --seed 3 --out runs/m2/still.json
python gates/m2/verdict.py
```

`runs/m2` does not exist when this is registered. A run takes 25 minutes to 2 hours, depending on what else the computer is doing.

## Validity (INVALID, not FAIL)
A run crashes, diverges or is cut off, or a pinned file differs. It may be replaced once. A valid FAIL is not rerun.

Also reported, not judged: the error of each row solved alone, and the path error over the whole scan.

**Prediction:** a pass, with a ray error of 1.0 to 1.2 times the still scan's.
