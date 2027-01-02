# motionsplat: moving parts from one X-ray turn

Recovers the shape and the path of a part that moves while an object is being X-rayed, from a single turn.

The command below handles one rigid part in one 2D slice. On the scan it was developed on, it scores 23.3 dB from one
turn, with a path within 0.3 pixels (0.36 mm) of the motor record over the middle 80% of the scan, ignoring any constant
offset. `python -m motion.volume` fits many slices at once in 3D. Used from Python only, `motion/parts.py` finds several
parts moving along separate straight paths in one slice. It assumes speed changes gradually: in simulated scans it
followed little or none (at most 36%) of a lurch that lasted 3 of the 90 exposures (`gates/m3a`).

```
pip install -r requirements.txt
python -m pytest tests
python -m motion cont360 --out runs/motion_cont360_s0.json
python -m motion static --out runs/motion_static_s0.json
```

`--rival` runs the published method we compare with (arXiv 2406.01299). It takes 7 to 10 hours a scan on a GPU, so
`kaggle_job.py` packs it as a Kaggle job. On one turn it reaches 15.9 dB at best; on eight turns 24.4 dB, against our 23.0.
On three other detector rows of the one-turn scan, showing the same object and movement, ours leads by 7.5 dB on average
(`gates/m1`). That lead relies on the part being solid and moving in a straight line, as it does here.

The scans (about 160 MB with the 3D files) come from STEMPO, Zenodo 8239013 (CC-BY 4.0); each is downloaded when first used.

Licence: [BSD 3-Clause](LICENSE).
