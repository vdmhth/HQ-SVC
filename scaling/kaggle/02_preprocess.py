# %% [markdown]
# # HQ-SVC scaling · 02 preprocess (offline, GPU)
#
# One copy of this notebook per shard (`gt`, `ms1`..`ms4`, `pb`); only `SHARD` changes.
# Output: `/kaggle/working/features/<SHARD>/part_*.npz` + `shard.json`. If a session
# stops early, attach this notebook's previous output as `RESUME_FROM` and run again:
# finished parts are copied and skipped.

# %%
SHARD = "gt"                 # gt | ms1 | ms2 | ms3 | ms4 | pb
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-prep-ms1/features/ms1"
LIMIT = None                 # pilot: e.g. 64 clips
ROOTS = {
    "ms": "/kaggle/input/**/datasetv2/tcsinger_work",
    "gt": "/kaggle/input/**/gtsinger-en/English",
    "pb": "/kaggle/input/**/popbutfy/data",
}

# %%
# <<nb_common>>

# %%
assert Path("scaling/splits/clips.tsv").exists(), "attach the splits dataset (local scaling/splits/)"
from scaling.common import deadline_from_session
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=20.0)
OUT = Path("/kaggle/working/features")
if RESUME_FROM:
    src = find_one(RESUME_FROM)
    shutil.copytree(src, OUT / SHARD, dirs_exist_ok=True)
sh(f"python -m scaling.check_setup --pretrain_dir {PRETRAIN} --bench_steps 0")
roots = " ".join(f"--root {k}={find_one(v)}" for k, v in ROOTS.items())
sh(f"python -m scaling.preprocess --shard {SHARD} --out {OUT} --pretrain_dir {PRETRAIN} {roots} "
   f"--deadline_unix {DEADLINE}" + (f" --limit {LIMIT}" if LIMIT else ""))

# %%
meta = json.loads((OUT / SHARD / "shard.json").read_text())
print({k: meta[k] for k in ("shard", "complete", "n_requested", "n_ok")}, "failed:", meta["failed"][:20])
sh(f"du -sh {OUT / SHARD}")
