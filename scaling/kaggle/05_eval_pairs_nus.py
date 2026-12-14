# %% [markdown]
# # HQ-SVC scaling · 05 evaluation pairs, NUS-48E (CPU, run once)
#
# Builds the NUS-48E evaluation set (6 F + 6 M singers; PopBuTFy has 16 F / 4 M targets):
# gender from the median F0 of the read files, sung files cut into 3-10 s segments at
# silences, per singer 1 source song, 2 bank songs and 1 reference song (`ref20`), every
# ordered pair of singers with 3 source segments (396 pairs), Eq. 6 key. See
# `scaling/eval_pairs_nus.py`. Only `ref20` (NUS-48E has no FreeSVC reference clip).
#
# **Inputs:** assets, the splits dataset (`listings/audio_listing.tsv`, optional), NUS-48E
# (`nus-smc-corpus_48`).
# **Output:** `/kaggle/working/eval_pairs_nus48e/` (pairs, references, banks and the cut
# segments, ~0.3 GB): attach it to 06_infer and 07_eval with `CORPUS = "nus48e"`.

# %%
NUS = "/kaggle/input/**/nus-smc-corpus_48"        # NUS-48E root: <SINGER>/sing/NN.wav, <SINGER>/read/NN.wav
N_REF = 20
GENDERS = None                                     # override, e.g. "ADIZ=F,JLEE=M,..." (only if the F0 rule fails)

# %%
# <<nb_common>>

# %%
if not glob.glob(f"{ASSETS}/wheels/pyworld-*.whl"):
    print("no pyworld wheel in the assets: installing from PyPI (needs Internet ON; rerun 00_assets)")
    sh("pip install pyworld==0.3.5 -q")
else:
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
import importlib; importlib.import_module("pyworld")
nus = [p for p in glob.glob(NUS, recursive=True) if Path(p).is_dir()]
assert len(nus) == 1, f"attach NUS-48E ({NUS}): found {nus}"

# %%
cmd = f"python -m scaling.eval_pairs_nus --nus_root {nus[0]} --n_ref {N_REF} --out /kaggle/working/eval_pairs_nus48e"
if GENDERS:
    cmd += f" --genders {GENDERS}"
sh(cmd)

# %%
sh("cd /kaggle/working/eval_pairs_nus48e && ls -la && cat singers_nus48e.tsv && head -4 pairs_nus48e.tsv && "
   "du -sh nus_clips && python -c \"import json; m = json.load(open('meta.json')); "
   "print('pairs:', m['n_pairs'], 'bank K:', m['bank']['k'], 'keys:', m['key_ref20_counts'])\"")
