# %% [markdown]
# # HQ-SVC scaling · 04 collect + export checkpoints (CPU)
#
# Gathers the 12 runs into ONE output, so inference needs a single input: this
# notebook's output (or a dataset made from it).
#
# **Inputs:** the outputs of the 03_train sessions, as notebook outputs or as datasets
# made from them (each run once), plus the assets. A run is any folder
# `.../runs/<RUN>/run_info.json` under /kaggle/input. Versions of a notebook that cannot be
# attached side by side can instead be listed in `SOURCES` (`owner/slug/versions/N`,
# needs Internet ON); kagglehub fetches them. A run found twice stops the notebook.
#
# **Output** `/kaggle/working/<RUN>/`, the run directory's own layout:
# `run_info.json`, `STATUS.json`, `logs/...` (every file except *.pt), the raw snapshots
# of `RAW_STEPS` under `snapshots/`, and the inference checkpoints of `STEPS`:
# `<RUN>_stepXXXXXXX.pth` (bare state_dict, loaded back with `load_hq_svc` and compared
# tensor by tensor) + `.json`. `index.json` and `SHA256SUMS` at the top.
# Kaggle keeps at most ~19 GB per output: latest.pt and the other snapshots stay behind.

# %%
STEPS = "paper"              # inference checkpoints: paper (epoch-matched + 250k) | final | grid | all | rest (all - paper) | "25000,50000"
RAW_STEPS = "none"           # raw snapshots to keep as well: none | paper | grid | ... (paper ones hold the optimizer, ~3x)
ONLY = None                  # e.g. "N010,N100"; None = every run found
SOURCES = []                 # optional: ["owner/notebook-slug/versions/N", ...]
CODE_COMMIT = "20df7a5b3c14bf379120334f55e774f8cc89cd83"   # assets commit the training sessions used
OUT = "/kaggle/working"

# %%
# <<nb_common>>

# %%
roots = ["/kaggle/input"]
if SOURCES:
    import kagglehub
    for h in SOURCES:
        p = kagglehub.notebook_output_download(h)
        print(h, "->", p, flush=True)
        roots.append(p)
for p in sorted(glob.glob("/kaggle/input/**/runs/*/run_info.json", recursive=True)):
    print("found", p)

# %%
cmd = (f"python -m scaling.export_checkpoints --runs_root {' '.join(roots)} --out {OUT} "
       f"--steps {STEPS} --raw_steps {RAW_STEPS} --code_commit {CODE_COMMIT}")
if ONLY:
    cmd += f" --only {ONLY}"
sh(cmd)

# %%
sh(f"cd {OUT} && sha256sum -c SHA256SUMS | tail -3 && du -sh {OUT}/* && find {OUT} -maxdepth 3 | sort | head -80")
