# %% [markdown]
# # HQ-SVC scaling · 01 listing (offline, CPU, run once)
#
# Lists the raw audio with durations. Download `audio_listing.tsv` from the output and
# save it locally as `scaling/splits/listings/audio_listing.tsv` (not committed), then run
# `python -m scaling.build_splits` locally (see scaling/README.md).

# %%
# attach: hqsvc-scaling-assets, gtsinger-en, datasetv2 (tcsinger_work), popbutfy, nus-48e
ROOTS = {
    "ms": "/kaggle/input/**/datasetv2/tcsinger_work",
    "gt": "/kaggle/input/**/gtsinger-en/English",
    "pb": "/kaggle/input/**/popbutfy/data",
    "nus": "/kaggle/input/**/nus-smc-corpus_48",   # NUS-48E: evaluation only, not read by build_splits
}

# %%
# <<nb_common>>

# %%
roots = " ".join(f"--root {k}={find_one(v)}" for k, v in ROOTS.items())
sh(f"python -m scaling.list_audio {roots} --out /kaggle/working/audio_listing.tsv")
