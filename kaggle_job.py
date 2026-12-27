"""Build a private Kaggle GPU job from the working tree: python kaggle_job.py <folder> <user/slug> "<command>" ...

Runs the tests, then each command on its own GPU (two at most); commands write to /kaggle/working. Push with:
kaggle kernels push -p <folder> --accelerator NvidiaTeslaT4
"""
import base64
import io
import json
import sys
import zipfile
from pathlib import Path

RUN = '''import base64, io, os, subprocess, sys, zipfile
os.makedirs("/tmp/job")
os.chdir("/tmp/job")
zipfile.ZipFile(io.BytesIO(base64.b64decode("{code}"))).extractall()
subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], check=True)
load = "from motion import data; data.load('cont360'); data.load('seq8x45')"  # so two jobs never download at once
subprocess.run([sys.executable, "-c", load], check=True)
jobs = [subprocess.Popen([sys.executable, *c.split()], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i)))
        for i, c in enumerate({commands})]
sys.exit(max(abs(j.wait()) for j in jobs))
'''

folder, slug, commands = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
if not 1 <= len(commands) <= 2:
    sys.exit("give one or two commands: the job has two GPUs")
folder.mkdir(parents=True, exist_ok=True)
code = io.BytesIO()
with zipfile.ZipFile(code, "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted([*Path("motion").glob("*.py"), *Path("tests").glob("*.py")]):
        z.write(path, path.as_posix())
(folder / "run.py").write_text(RUN.format(code=base64.b64encode(code.getvalue()).decode(), commands=commands))
(folder / "kernel-metadata.json").write_text(json.dumps(dict(
    id=slug, title=slug.split("/")[1], code_file="run.py", language="python", kernel_type="script", is_private=True,
    enable_gpu=True, enable_internet=True)))
