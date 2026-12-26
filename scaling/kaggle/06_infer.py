# %% [markdown]
# # HQ-SVC scaling · 06 infer (offline, GPU)
#
# Converts every evaluation pair with every checkpoint (all exported + the release
# checkpoint) and both reference modes (`ref20` main, `ref1` = the FreeSVC reference clip).
# Noise is seeded per pair, so checkpoints differ only by their weights. See
# `scaling/infer.py`. The session stops ~30 min before Kaggle's 12 h cap; to continue,
# attach this notebook's previous output and set `RESUME_FROM`. To split the work over
# accounts, give each copy its own `CKPTS`.
#
# NUS-48E: attach the 05_eval_pairs_nus output instead of 05_eval_pairs (`CORPUS = "auto"`
# picks the set from the attached output; no FreeSVC pack, no PopBuTFy needed). NUS-48E has only
# `ref20`. The 05 outputs of the 46-singer study are used as they are: they do not depend on the
# training singers.
#
# Disk: /kaggle/working holds ~20 GB. Outputs are FLAC (same 16-bit samples as wav, about half
# the size) and the session stops cleanly (state "full") at `MAX_GB`. Then save the version and
# run again with its output attached and matched by `SKIP_FROM` (`RESUME_FROM` unset): what is
# there is skipped, not copied. 07 takes all these outputs together.
#
# **Inputs:** assets, the 04_export output (`index.json`), the 05_eval_pairs output, the
# FreeSVC output holding `inference_pack/`, PopBuTFy (NUS-48E: assets, 04_export, 05_eval_pairs_nus).
# **Output:** `/kaggle/working/infer/`: `wavs/<checkpoint>/<ref_mode>/<split>/*.wav`,
# `rows/<checkpoint>.jsonl`, `targets.npz`, `infer_meta.json`, `STATUS.json`.

# %%
CORPUS = "auto"               # auto (from the attached 05 output) | popbutfy | nus48e
CKPTS = "all"                # all | exported (all but the release) | release | e.g. "N000_step0047506,N000_step0250000"
REF_MODES = None             # None: "ref20,ref1" (popbutfy), "ref20" (nus48e); extra snapshots: "ref20"
SPLITS = None                # None: "report,monitor" (popbutfy), "report" (nus48e); extra snapshots: "report"
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-infer/infer" (copied: only when it is small)
SKIP_FROM = None             # e.g. "/kaggle/input/**/infer/infer_meta.json": every earlier output it matches
FORMAT = "flac"              # flac | wav
MAX_GB = 18.0                # stop before /kaggle/working/infer passes this size
ZIP_FULL = False             # also zip the audio for download (doubles the output; it then fails to become a dataset)
EXPORT = "/kaggle/input/**/index.json"                  # 04_export output
EVALS = {"popbutfy": "/kaggle/input/**/eval_pairs/meta.json",          # 05_eval_pairs output
         "nus48e": "/kaggle/input/**/eval_pairs_nus48e/meta.json"}        # 05_eval_pairs_nus output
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
found = {c: sorted(glob.glob(g, recursive=True)) for c, g in EVALS.items()}
if CORPUS == "auto":
    have = [c for c, v in found.items() if v]
    assert len(have) == 1, f"attach one 05 output (05_eval_pairs or 05_eval_pairs_nus), or set CORPUS: {found}"
    CORPUS = have[0]
EVAL = EVALS[CORPUS]
REF_MODES = REF_MODES or {"popbutfy": "ref20,ref1", "nus48e": "ref20"}[CORPUS]
SPLITS = SPLITS or {"popbutfy": "report,monitor", "nus48e": "report"}[CORPUS]
print(f"corpus {CORPUS} | ref modes {REF_MODES} | splits {SPLITS} | checkpoints {CKPTS}")
assert CORPUS == "popbutfy" or REF_MODES == "ref20", "NUS-48E has only ref20"
cmd = (f"python -m scaling.infer --eval_dir {find_one(EVAL).parent} --corpus {CORPUS} "
       + (f"--pack {find_one(PACK).parent} --pb_root {find_one(PB)} " if CORPUS == "popbutfy" else "") +
       f"--ckpt_dir {export[0]} --pretrain_dir {PRETRAIN} "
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

# %%
# download links (interactive session). infer_meta.zip: rows, meta, timbre vectors, input map (small).
# infer_full.zip (ZIP_FULL): everything incl. the audio, stored without compression (FLAC does not
# shrink); made only when the copy still fits under Kaggle's ~20 GB of /kaggle/working.
from IPython.display import FileLink, display
os.chdir("/kaggle/working")
sh("rm -f infer_meta.zip infer_full.zip")
sh("zip -qr infer_meta.zip infer -x 'infer/wavs/*' 'infer/inputs/*' && ls -la infer_meta.zip")
links = [FileLink("infer_meta.zip")]
size = sum(f.stat().st_size for f in Path("infer").rglob("*") if f.is_file())
if ZIP_FULL and 2 * size < 19.0e9:
    sh("zip -0 -qr infer_full.zip infer && ls -la infer_full.zip")
    links.append(FileLink("infer_full.zip"))
elif ZIP_FULL:
    print(f"infer is {size / 1e9:.1f} GB: no full zip (it would pass the 20 GB output limit); "
          "download the output from the notebook's Output tab or attach it as a dataset")
display(*links)
