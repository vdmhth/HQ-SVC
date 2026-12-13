# %% [markdown]
# # HQ-SVC scaling · 05 evaluation pairs (CPU, run once)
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
try:
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
except subprocess.CalledProcessError:
    sh("pip install pyworld==0.3.5 -q")                  # needs Internet ON
for f in ("pairs_infer.txt", "listings/audio_listing.tsv", "clips.tsv"):
    assert (Path("scaling/splits") / f).exists(), f"splits dataset without {f}: upload a new version"

# %%
sh(f"python -m scaling.eval_pairs --pack {find_one(PACK).parent} --pb_root {find_one(PB)} "
   f"--n_ref {N_REF} --out /kaggle/working/eval_pairs")

# %%
sh("cd /kaggle/working/eval_pairs && ls -la && head -4 pairs_popbutfy.tsv && "
   "grep -c 'pack_' clips_popbutfy.tsv && python -c \"import json; m = json.load(open('meta.json')); "
   "print('unmatched:', m['unmatched_pack_clips']); print('pairs:', m['n_pairs'])\"")
