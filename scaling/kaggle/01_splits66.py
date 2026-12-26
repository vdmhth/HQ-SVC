# %% [markdown]
# # HQ-SVC · 01 splits, 66 singers (CPU, offline)
#
# Attach the output of `00_assets`, the splits of the 46-singer study (the private dataset with
# `clips.tsv`, `singers.tsv`, `runs.json`; only its GTSinger-EN and PopBuTFy rows are read) and
# `splits_v1` (`clips.csv`, `singers.csv`, `ht2_runs/`). Output: `/kaggle/working/splits/`, attached
# to `02_preprocess` and `03_train` in place of the old splits.

# %%
OLD_SPLITS = True            # False: HT1 runs only (no GTSinger-EN, so no scaling runs)
SKIP_SILENT = True           # leave the near-silent clips out of every training list
TRUNK_STEPS = 200_000        # constant-LR part of the scaling runs; change only after the HT1 LR test

# %%
# <<nb_common>>

# %%
v1 = Path("/tmp/splits_v1")      # written by an extra cell in the copy that carries the lists
if not v1.exists():
    v1 = find_one("/kaggle/input/**/ht2_runs").parent
cmd = f"python -m scaling.build_splits66 --splits_v1 {v1} --out /kaggle/working/splits --trunk_steps {TRUNK_STEPS}"
if not SKIP_SILENT:
    cmd += " --keep_silent"
if OLD_SPLITS:
    assert hits, "attach the splits of the 46-singer study"
    old = Path(hits[0]).parent
    assert json.loads((old / "runs.json").read_text())["version"] == 1, f"{old} is not the 46-singer study"
    cmd += f" --old_splits {old}"
sh(cmd)
