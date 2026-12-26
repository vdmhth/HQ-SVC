# %% [markdown]
# # HQ-SVC · 04 collect + export checkpoints (CPU)
#
# Gathers the trained runs into one output that `06_infer` reads.
#
# **Inputs:** `00_assets`, `01_splits66` and the outputs of the `03_train` sessions to export (the
# cooldown sessions; the trunks only when their snapshots are wanted). A run is any folder
# `.../runs/<RUN>/run_info.json`, a branch any `.../runs/<RUN>/cooldown_*/run_info.json`. If a stopped
# session and its continuation are both attached, the finished one is used. Runs of the 46-singer
# study stop the notebook.
#
# **Output** `/kaggle/working/<RUN>-cd<S>/` (branch that started at step S), the directory's own
# layout: `run_info.json`, `STATUS.json`, `logs/...` and the inference checkpoints
# `<RUN>-cd<S>_stepXXXXXXX.pth` (bare state_dict, loaded back with `load_hq_svc` and compared tensor
# by tensor) + `.json`. `index.json` and `SHA256SUMS` at the top. All 12 scaling runs give 22
# checkpoints, about 5.3 GB (N100 and N100-s2 have one branch, the others two).

# %%
STEPS = "ends"               # ends (cooldown ends: the main result) | paper (+ trunk at em and 200k) | all | rest | "25000,50000"
RAW_STEPS = "none"           # raw snapshots to keep as well: none | ends | paper | ... (these hold the optimizer, ~3x)
ONLY = None                  # e.g. "N010-cd200000,N010-cd46208"; None = every run found
SOURCES = []                 # optional: ["owner/notebook-slug/versions/N", ...] (needs Internet ON)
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
for p in sorted(glob.glob("/kaggle/input/**/runs/**/run_info.json", recursive=True)):
    print("found", p)

# %%
VERSION = json.loads(Path("scaling/splits/runs.json").read_text())["version"]
cmd = (f"python -m scaling.export_checkpoints --runs_root {' '.join(roots)} --out {OUT} "
       f"--steps {STEPS} --raw_steps {RAW_STEPS} --splits_version {VERSION} --assets_manifest {ASSETS}/manifest.json")
if ONLY:
    cmd += f" --only {ONLY}"
sh(cmd)

# %%
sh(f"cd {OUT} && sha256sum -c SHA256SUMS | tail -3 && du -sh {OUT}/* && find {OUT} -maxdepth 3 | sort | head -80")
