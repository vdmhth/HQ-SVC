# Shared cell for the offline notebooks (pasted verbatim by make_notebooks.py).
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path

ASSETS_GLOB = "/kaggle/input/**/assets/manifest.json"           # output of 00_assets (any notebook name)
SPLITS_GLOB = "/kaggle/input/**/runs.json"   # private dataset = local scaling/splits/ (any dataset name)
WORK_REPO = Path("/tmp/HQ-SVC")                                   # writable copy, not saved


def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        subprocess.run("find /kaggle/input -maxdepth 4 -type d | head -60", shell=True)
        raise AssertionError(f"{pattern}: expected 1 match, got {hits} (inputs listed above)")
    return Path(hits[0])


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


ASSETS = find_one(ASSETS_GLOB).parent
print("assets:", ASSETS, json.loads((ASSETS / "manifest.json").read_text())["code"])
sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels local-attention==1.9.3 einops==0.8.0 -q")
if WORK_REPO.exists():
    shutil.rmtree(WORK_REPO)
shutil.copytree(ASSETS / "HQ-SVC", WORK_REPO, symlinks=True)
hits = sorted(h for h in glob.glob(SPLITS_GLOB, recursive=True)   # not in the repo (dataset-derived)
              if (Path(h).parent / "clips.tsv").exists() and (Path(h).parent / "singers.tsv").exists())
if hits:
    assert len(hits) == 1, hits
    shutil.copytree(Path(hits[0]).parent, WORK_REPO / "scaling" / "splits", dirs_exist_ok=True)
    print("splits:", Path(hits[0]).parent, json.loads(Path(hits[0]).read_text())["version"])
else:
    print("splits: NOT attached (needed by 02_preprocess and 03_train)")
os.chdir(WORK_REPO)
sys.path.insert(0, str(WORK_REPO))
PRETRAIN = ASSETS / "pretrain"
