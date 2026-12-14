# %% [markdown]
# # HQ-SVC scaling · 07 eval (GPU, offline)
#
# Scores every conversion of 06_infer with the protocol of the FreeSVC evaluation
# (`scaling/eval_common.py`): ReDimNet-b6 and ReDimNet2-b6 (code and weights from the
# torch.hub cache of the assets, `assets/torch_hub/`: no Internet), calibration on the reference banks of 05_eval_pairs, WORLD F0 against the source
# transposed by the pair's key. `scaling/eval_metrics.py` writes raw per-pair values and
# caches; `scaling/eval_stats.py` then computes the curves, slopes and paired tests.
#
# **Inputs:** assets, the splits dataset (`runs.json`), the 05_eval_pairs output, every
# 06_infer output (several accounts: attach them all; a conversion found twice with
# different audio stops the run), the FreeSVC output holding `inference_pack/`, PopBuTFy.
# Optional: an earlier output of this notebook (`RESUME_FROM`: embeddings and F0 are
# reused), the FreeSVC `calibration.json` (`EXPECT_CALIBRATION`: printed next to ours).
# **Output:** `/kaggle/working/eval/` (`per_pair.tsv`, `calibration.json`, caches) and
# `/kaggle/working/eval/stats/` (`points.csv`, `slopes.csv`, `paired.csv`).

# %%
REF_MODES = "ref20,ref1"
SPLITS = "report"
CKPTS = "all"
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-eval/eval"
EXPECT_CALIBRATION = None    # e.g. "/kaggle/input/**/en_scaling_metrics/calibration.json"
INFER = "/kaggle/input/**/infer/infer_meta.json"         # every 06_infer output
EVAL = "/kaggle/input/**/eval_pairs/meta.json"           # 05_eval_pairs output
PACK = "/kaggle/input/**/inference_pack/pairs.csv"
PB = "/kaggle/input/**/popbutfy/data"

# %%
# <<nb_common>>

# %%
if not glob.glob(f"{ASSETS}/wheels/pyworld-*.whl"):
    print("no pyworld wheel in the assets: installing from PyPI (needs Internet ON; rerun 00_assets)")
    sh("pip install pyworld==0.3.5 -q")
else:
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
HUB = ASSETS / "torch_hub"
if HUB.exists():
    print("speaker encoders from", HUB, json.loads((ASSETS / "manifest.json").read_text()).get("torch_hub"))
else:
    print("no torch_hub in the assets: encoders downloaded by torch.hub (needs Internet ON; rerun 00_assets)")
import importlib; importlib.import_module("pyworld")
assert Path("scaling/splits/runs.json").exists(), "attach the splits dataset (runs.json)"
infer_dirs = sorted(str(Path(p).parent) for p in glob.glob(INFER, recursive=True))
print("infer outputs:", *infer_dirs, sep="\n  ")
assert infer_dirs, "attach the 06_infer output(s)"

# %%
cmd = (f"python -m scaling.eval_metrics --eval_dir {find_one(EVAL).parent} --infer_dir {' '.join(infer_dirs)} "
       f"--pack {find_one(PACK).parent} --pb_root {find_one(PB)} --ref_modes {REF_MODES} --splits {SPLITS} "
       f"--ckpts {CKPTS} --out /kaggle/working/eval")
if HUB.exists():
    cmd += f" --torch_hub {HUB}"
if RESUME_FROM:
    cmd += f" --resume_from {find_one(RESUME_FROM)}"
if EXPECT_CALIBRATION:
    cmd += f" --expect_calibration {find_one(EXPECT_CALIBRATION)}"
sh(cmd)

# %%
sh(f"python -m scaling.eval_stats --per_pair /kaggle/working/eval/per_pair.tsv --ref_modes {REF_MODES} "
   f"--out /kaggle/working/eval/stats")

# %%
sh("ls -la /kaggle/working/eval /kaggle/working/eval/stats && du -sh /kaggle/working/eval")

# %%
# download links (interactive session): results only (small), and everything incl. the caches
from IPython.display import FileLink, display
os.chdir("/kaggle/working")
sh("rm -f eval_results.zip eval_full.zip")
sh("zip -qr eval_results.zip eval -x 'eval/emb/*' 'eval/f0/*' && zip -qr eval_full.zip eval && ls -la *.zip")
display(FileLink("eval_results.zip"), FileLink("eval_full.zip"))
