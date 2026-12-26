# %% [markdown]
# # HQ-SVC scaling · 05 evaluation pairs (CPU, run once)
#
# The output of the 46-singer study stays valid for the 66-singer one (nothing here depends on the
# training singers), so this need not run again.
#
# Builds the PopBuTFy evaluation set from the FreeSVC pair list (`pairs_infer.txt` in the
# splits dataset): matches every clip of the old `inference_pack` back to PopBuTFy, picks
# the 20 reference clips per target singer (`ref20`) and computes the Eq. 6 key of every
# pair for `ref20` and `ref1` (WORLD median F0). See `scaling/eval_pairs.py`.
#
# **Inputs:** assets, the splits dataset (with `pairs_infer.txt` and
# `listings/audio_listing.tsv`), the FreeSVC notebook output holding `inference_pack/`,
# PopBuTFy. Internet only if the assets hold no pyworld wheel.
# **Output:** `/kaggle/working/eval_pairs/` (a few hundred kB): attach it to 06_infer.

# %%
PACK = "/kaggle/input/**/inference_pack/pairs.csv"     # the FreeSVC inference pack
PB = "/kaggle/input/**/popbutfy/data"                  # PopBuTFy audio root (as in 01_listing)
N_REF = 20

# %%
# <<nb_common>>

# %%
if not glob.glob(f"{ASSETS}/wheels/pyworld-*.whl"):
    print("no pyworld wheel in the assets: installing from PyPI (needs Internet ON)")
    sh("pip install pyworld==0.3.5 -q")
else:
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
import importlib; importlib.import_module("pyworld")

# files of the splits dataset may sit next to the splits folder (uploaded later): take them from anywhere
SPLITS = Path("scaling/splits")
for f in ("pairs_infer.txt", "listings/audio_listing.tsv", "clips.tsv"):
    if not (SPLITS / f).exists():
        hits = sorted(glob.glob(f"/kaggle/input/**/{Path(f).name}", recursive=True))
        assert len(hits) == 1, f"{f}: expected one file under /kaggle/input, got {hits}"
        (SPLITS / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hits[0], SPLITS / f)
        print(f"{f} <- {hits[0]}")

# %%
sh(f"python -m scaling.eval_pairs --pack {find_one(PACK).parent} --pb_root {find_one(PB)} "
   f"--n_ref {N_REF} --out /kaggle/working/eval_pairs")

# %%
sh("cd /kaggle/working/eval_pairs && ls -la && head -4 pairs_popbutfy.tsv && "
   "grep -c 'pack_' clips_popbutfy.tsv && python -c \"import json; m = json.load(open('meta.json')); "
   "print('unmatched:', m['unmatched_pack_clips']); print('pairs:', m['n_pairs'])\"")
