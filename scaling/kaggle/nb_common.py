# Shared cell for the offline notebooks (pasted verbatim by make_notebooks.py).
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

ASSETS_GLOB = "/kaggle/input/**/hqsvc-scaling-assets/assets"   # output of 00_assets
SPLITS_GLOB = "/kaggle/input/**/hqsvc-scaling-splits/**/runs.json"   # private dataset: local scaling/splits/
WORK_REPO = Path("/tmp/HQ-SVC")                                   # writable copy, not saved


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert len(hits) == 1, f"{pattern}: {hits}"
    return Path(hits[0])


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


ASSETS = find_one(ASSETS_GLOB)
print("assets:", ASSETS, json.loads((ASSETS / "manifest.json").read_text())["code"])
sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels local-attention==1.9.3 einops==0.8.0 -q")
if WORK_REPO.exists():
    shutil.rmtree(WORK_REPO)
shutil.copytree(ASSETS / "HQ-SVC", WORK_REPO, symlinks=True)
hits = sorted(glob.glob(SPLITS_GLOB, recursive=True))     # not in the repo (dataset-derived)
if hits:
    assert len(hits) == 1, hits
    shutil.copytree(Path(hits[0]).parent, WORK_REPO / "scaling" / "splits", dirs_exist_ok=True)
    print("splits:", Path(hits[0]).parent, json.loads(Path(hits[0]).read_text())["version"])
else:
    print("splits: not attached (only 01_listing runs without them)")
os.chdir(WORK_REPO)
sys.path.insert(0, str(WORK_REPO))
PRETRAIN = ASSETS / "pretrain"
