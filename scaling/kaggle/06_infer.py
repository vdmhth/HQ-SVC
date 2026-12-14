# %% [markdown]
# # HQ-SVC scaling · 06 infer (offline, GPU)
#
# Converts every evaluation pair with every checkpoint (22 exported + the release
# checkpoint) and both reference modes (`ref20` main, `ref1` = the FreeSVC reference clip).
# Noise is seeded per pair, so checkpoints differ only by their weights. See
# `scaling/infer.py`. The session stops ~30 min before Kaggle's 12 h cap; to continue,
# attach this notebook's previous output and set `RESUME_FROM`. To split the work over
# accounts, give each copy its own `CKPTS`.
#
# Disk: /kaggle/working holds ~20 GB. Outputs are FLAC (same 16-bit samples as wav, about half
# the size) and the session stops cleanly (state "full") at `MAX_GB`. Then save the version and
# run again with its output attached and matched by `SKIP_FROM` (`RESUME_FROM` unset): what is
# there is skipped, not copied. 07 takes all these outputs together.
#
# **Inputs:** assets, the 04_export output (`index.json`), the 05_eval_pairs output, the
# FreeSVC output holding `inference_pack/`, PopBuTFy.
# **Output:** `/kaggle/working/infer/`: `wavs/<checkpoint>/<ref_mode>/<split>/*.wav`,
# `rows/<checkpoint>.jsonl`, `targets.npz`, `infer_meta.json`, `STATUS.json`.

# %%
CKPTS = "all"                # all | exported (all but the release) | release | e.g. "N000_step0047506,N000_step0250000"
REF_MODES = "ref20,ref1"
SPLITS = "report,monitor"
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-infer/infer" (copied: only when it is small)
SKIP_FROM = None             # e.g. "/kaggle/input/**/infer/infer_meta.json": every earlier output it matches
FORMAT = "flac"              # flac | wav
MAX_GB = 18.0                # stop before /kaggle/working/infer passes this size
EXPORT = "/kaggle/input/**/index.json"                  # 04_export output
EVAL = "/kaggle/input/**/eval_pairs/meta.json"          # 05_eval_pairs output
PACK = "/kaggle/input/**/inference_pack/pairs.csv"
PB = "/kaggle/input/**/popbutfy/data"

# %%
# <<nb_common>>

# %%
from scaling.common import deadline_from_session
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
export = [Path(p).parent for p in glob.glob(EXPORT, recursive=True) if (Path(p).parent / "SHA256SUMS").exists()]
assert len(export) == 1, f"expected one 04_export output, got {export}"
sh(f"cd {export[0]} && sha256sum -c --quiet SHA256SUMS && echo checkpoints OK")
cmd = (f"python -m scaling.infer --eval_dir {find_one(EVAL).parent} --pack {find_one(PACK).parent} "
       f"--pb_root {find_one(PB)} --ckpt_dir {export[0]} --pretrain_dir {PRETRAIN} "
       f"--ckpts {CKPTS} --ref_modes {REF_MODES} --splits {SPLITS} "
       f"--out /kaggle/working/infer --deadline_unix {DEADLINE} --format {FORMAT} --max_gb {MAX_GB}")
if SKIP_FROM:
    skip = sorted({str(Path(q).parent) for q in glob.glob(SKIP_FROM, recursive=True)})
    assert skip, f"SKIP_FROM matches nothing: {SKIP_FROM}"
    print("skip_from:", *skip, sep="\n  ")
    cmd += " --skip_from " + " ".join(skip)
if RESUME_FROM:
    cmd += f" --resume_from {find_one(RESUME_FROM)}"
sh(cmd)

# %%
sh("cat /kaggle/working/infer/STATUS.json && wc -l /kaggle/working/infer/rows/*.jsonl | tail -3 && "
   "du -sh /kaggle/working/infer")
