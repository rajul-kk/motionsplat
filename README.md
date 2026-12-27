# motionsplat: moving parts from one X-ray turn

Recovers the shape and the path of a part that moves while an object is being X-rayed, from a single turn.

One rigid part in one 2D slice works: 22.5 dB from one turn, and a path within 0.17 pixels (0.2 mm) of the motor record
over the middle 80% of the scan, ignoring any constant offset. 3D and several parts are not built. No gate has been run.

```
pip install -r requirements.txt
python -m pytest tests
python -m motion cont360 --out runs/motion_cont360_s0.json
python -m motion static --out runs/motion_static_s0.json
```

The scans (about 160 MB with the 3D files) come from STEMPO, Zenodo 8239013 (CC-BY 4.0); each is downloaded when first used.

Design, results so far and planned gates: [DESIGN.md](DESIGN.md).
