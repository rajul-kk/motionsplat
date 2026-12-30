# motionsplat: design, dry runs and gates

The shape and path come from one turn, with no earlier turn to compare.

This is the claim to test; M1 is registered, not yet decided. The other bars are accepted by the owner as starting points and
confirmed after each dry run. Diagram: [design.html](design.html).

## Components

| Part | Moving parts | State |
| --- | --- | --- |
| Fetch and check | `motion/data.py`: scans, exposure split, orientation and brightness fixed from the still scan | built |
| Geometry | `motion/geometry.py`: where a shadow lands on the detector; shared by the search and the Gaussians | built |
| Core | `motion/search.py`: tries straight motions, then when they start and stop; keeps the one that best predicts the choosing exposures | built |
| Refine | `motion/model.py`: Gaussians and a free path | built |
| Rival | `motion/rival.py`: the published method we compare with, rebuilt from the paper | built |
| Score | `motion/score.py`: picture and path scores; the ray error comes from the search and the fit | built |
| 3D | `motion/cone.py`: 3D Gaussians, cone beam and a path in space; not on the command line yet | started |
| Scale | several parts, turning parts | planned |
| Trust | error bars, refusal when the motion is not visible | planned |
| Product | one command, mesh per part, time slider, report | planned |

## Gaussian machinery

The usual splatting renderer sorts opaque blobs front to back. Here contributions add up along a line, so each blob's
effect has a formula and nothing is sampled along rays. PyTorch supplies gradients.

|  | Moving parts, now | Moving parts, planned |
| --- | --- | --- |
| Blob | round 2D blob, amount | 3D ellipsoid, amount |
| Adds up as | column along the ray | same, projected to the detector plane |
| Motion | the search's path plus a shared 6-point correction | rotation and path per part, soft part labels |
| Count | 1,600, fixed | split where error stays high, drop empty ones |
| Start | drawn from the motion search's pixel images | same |

The search finds the motion; the Gaussians mainly improve the picture. On one turn (row 36) they take it from 21.0 to
23.3 dB and the ray error from 0.025 to 0.022; on eight turns from 20.7 to 23.0 dB and from 0.035 to 0.031. M1 and M2
also report the pixel version, so the Gaussians have to earn their place.

## Dry runs (`runs/*.json`)

Of the 90 exposures, 70 fit the images while the search runs, 10 choose the motion and 10 only score. The final fit uses
the first two groups.

| Moving parts | Picture score | Ray error on the scoring exposures (no motion) | Path error, middle 80% / whole |
|---|---|---|---|
| One turn, seed 0 / 1 | 23.3 / 23.3 dB | 0.022 / 0.022 (0.209) | 0.19 / 0.21 px; 0.54 / 0.54 px |
| Eight turns | 23.0 dB | 0.031 (0.241) | 0.27 / 0.30 px |
| Control: object that never moves | 26.2 dB | 0.021 (0.025) | no motion reported, correct |

The published method (arXiv 2406.01299), run by us on all 90 exposures, one seed. Plain rows: 10,000 passes; the
other two: 8,000, because 10,000 do not fit one 12-hour Kaggle session.

| Scan | Published | Our copy, best during training | Difference | Our copy, end of training |
|---|---|---|---|---|
| Eight turns | 23.91 dB | 24.43 dB | +0.52 dB | 23.30 dB |
| One turn | 15.18 dB | 15.94 dB | +0.76 dB | 15.78 dB |
| One turn, flow penalty raised | 17.39 dB | 15.66 dB | -1.73 dB | 15.43 dB |
| One turn, same penalties never raised | not given | 14.72 dB | - | 12.02 dB |

- Both plain rows are within the 1 dB set by the owner. The paper reports the best score during training, which needs the
  reference; ours is the best of one check every 100 passes. On eight turns the copy scores above our 23.0 dB, on one turn well below.
- We did not reproduce the paper's 17.39 dB. The paper says only that the flow penalty goes from 0.001 to 0.01 when the
  flow error increases. Ours goes up once, when the 50-pass average is 10% above its lowest since pass 167 (the paper
  saw the rise after about 15,000 steps); that was after pass 432. Their rule, their training length and a single seed
  may each explain the gap. Raising does help here: 0.95 dB at best, 3.4 dB at the end.
- The plain version is therefore the best we have run on one turn, but only on one seed, so M1 runs both on its own data
  and takes the higher (the raised version on row 30 only). Any claim must also quote their 17.39 dB.
- We copied the binning, frames and image grid; their brightness scaling is not fully stated.
- One pixel is 1.19 mm. Path errors are after removing the constant offset between the two paths.
- Our method assumes one rigid part and starts from straight motion. Theirs assumes neither.

### Does more help our method? (`runs/scaling_row36.json`)

Row 36, one turn, two seeds unless noted; one thing changed at a time from 1,600 Gaussians, 90 exposures, 400 steps.
Run before the search looked for start and stop times and before the current fit settings, so 22.7 dB is the old method.
Scores leave out the last reference frame, which lies after the last of 23 or 45 exposures.

| Changed | From smallest to largest | Mean picture score |
|---|---|---|
| Gaussians | 100 / 200 / 400 / 800 / 1,600 / 3,200 / 6,400 | 15.6 / 20.0 / 22.2 / 22.5 / 22.7 / 22.7 / 22.8 dB |
| Exposures | 23 / 45 / 90 / 180 / 360 | 22.1 / 22.4 / 22.7 / 22.5 / 22.5 dB |
| Steps | 100 / 200 / 400 / 800 / 1,600 | 22.0 / 22.3 / 22.7 / 22.9 / 22.5 dB |
| Exposures and steps | 360 with 1,600 | 22.9 dB |
| Exposures, steps and Gaussians, one seed | 360 with 1,600 and 6,400 | 22.3 dB |
| Smoothing at 90 exposures | a quarter / half / normal / double | 22.9 / 22.8 / 22.7 / 22.3 dB |

The score levels off near 23 dB. The still object reaches 25.8 to 26.7 dB (one seed each), so about 3 dB is lost with
motion. Much of that was the path: the motor rests for about the last 8 of 90 exposures, which a steady motion misses.
Searching for start and stop times adds about 0.4 dB on row 36, and 800 steps with a falling rate and a third of the
smoothing 0.2 dB more (23.3 dB). Finer detector data was not tried.

## Dry run and gate procedure

Each gate runs in this order: tests, dry run, owner sets the bar, registration committed, one run, scripted verdict.
A dry run on development data must give:
1. Noise: three seeds, plus the interval on the same average the bar uses.
2. Cost: time and peak memory on a slice, then scaled up. Kaggle runs first prove they match this computer.
3. Proof the bar can fail: a control or today's version fails it.

The 2D STEMPO scans are development data. The 2D one-turn scan is exactly row 36 of the 3D one-turn scan
(checked), so the 3D file is new rays of the same motion, not a new motion. Rows 28 to 40 even show the same cross-section. New motions come only from M3.

| Gate | Question | Data | Proposed bar | Why it can fail |
|---|---|---|---|---|
| M1 one turn | Do we beat the published method, run by us? | Rows 30, 33 and 39 of the 3D one-turn scan, same scoring for both; dry run done on rows 35 to 37, [registered](gates/m1/registration.md) | 3 dB or more ahead, mean of the three rows (set by the owner); still control reports no motion. Their score is the best during training, of whichever of their versions scores highest. Our copy must match the paper's plain version within 1 dB on both 2D scans (it does, above); if not, INVALID, not FAIL | their method may do better in our scoring |
| M2 3D | Does it hold in 3D? | Rows 27 to 73 of the 3D one-turn scan (same motion as the 2D one; in the other rows the object is wider than the detector); reference from the 3D still scan moved by the motor record | path within 1 px over the middle 80%; ray error within 1.25 times the still scan's | movement along the turning axis may be invisible (below) |
| M3 hard motion | Two parts, turning, changing speed? | Simulated scans with noise copied from real ones | every part's path within 1 px in 8 of 10 scenes | the search only tries one straight path |
| M4 trust | Does it say so when it cannot see the motion? | Still objects and motion along the rays | no false motion in 20 simulated still scans and the real one; bad paths flagged in 9 of 10 | the ends of the scan are weakly seen today |

A failed gate is recorded, not rerun.

## Route to a finished product

| Step | Moving parts |
| --- | --- |
| 1 | command that turns one 2D scan into shape and path |
| 2 | 3D model, mesh and path in mm |
| 3 | several parts; refuses scans it cannot solve |
| 4 | time-slider viewer, report, public release |

Steps are released by M1, then M2, then M3 and M4, then the owner.

| If this fails | The product becomes |
|---|---|
| M1 | a working tool, with no claim to beat published methods |
| M2 | a 2D slice tool |
| M3 | a tool for one part moving roughly straight, stated up front |
| M4 | no error bars shown; every result marked unverified |

## Known limits
- Ten scoring exposures are few, so one can dominate.
- The start and stop search and the fit settings were chosen on row 36 of the one motion we have. M3 tests other motions.
- The 3D fit has been tried once on a moving object: rows 27 to 42 of the eight-turn scan, one seed, 14,000 Gaussians and
  900 steps, starting from each row's own images and the motion found on row 36. The ray error on the scoring exposures
  (rows 28 to 40) is 0.034 against 0.042 for the start images, but the picture score is the same (22.6 dB, mean of seven rows).
- In that trial the path drifted 1.5 px along the turning axis, where the motor does not move. The object hardly changes
  from row to row there, so these rows cannot show such a movement.
- That trial took 10 minutes and at most 1.5 GB on this computer. All 47 usable rows need about three times the Gaussians;
  their time and memory are not measured, and decide whether M2 needs Kaggle. The published method does: 7 to 10 hours
  a scan on a T4 GPU.
- The scans (STEMPO, Zenodo 8239013) are CC-BY 4.0.
