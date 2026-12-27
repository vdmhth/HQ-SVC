# %% [markdown]
# # HQ-SVC scaling · 02 preprocess (offline, GPU)
#
# One copy of this notebook per shard; only `SHARD` changes. Attach the output of `00_assets`,
# the splits (output of `01_splits66`) and the audio of the shard: `lead_part1` for `ms1` and
# `ms2`, `lead_part2` for `ms3` and `ms4` (attaching both is fine). The `gt` and `pb` shards of
# the 46-singer study are reused as they are: attach those outputs to `03_train`.
# Output: `/kaggle/working/features/<SHARD>/part_*.npz` + `shard.json`. If a session
# stops early, attach this notebook's previous output as `RESUME_FROM` and run again:
# finished parts are copied and skipped.
#
# Several processes share the GPU, each with its own audio workers. The log says how many and ends
# with the seconds spent. Parts made with an earlier copy of this notebook stay valid.

# %%
SHARD = "ms1"                # ms1 | ms2 | ms3 | ms4 (gt | pb only to redo the old shards)
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-prep-ms1/features/ms1"
LIMIT = None                 # pilot: e.g. 64 clips
PROCS = None                 # extractor processes sharing the GPU(s); None: chosen from the CPUs; fewer if out of memory
ROOTS = {                    # ms: the lead_partN folders are found by themselves
    "gt": "/kaggle/input/**/gtsinger-en/English",
    "pb": "/kaggle/input/**/popbutfy/data",
}

# %%
# <<nb_common>>

# %%
assert Path("scaling/splits/clips.tsv").exists(), "attach the splits dataset (local scaling/splits/)"
from scaling.common import deadline_from_session
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=20.0)
OUT = Path("/kaggle/working/features")
if RESUME_FROM:
    src = find_one(RESUME_FROM)
    shutil.copytree(src, OUT / SHARD, dirs_exist_ok=True)
sh(f"python -m scaling.check_setup --pretrain_dir {PRETRAIN} --bench_steps 0")
group = SHARD.rstrip("0123456789")
if group == "ms":            # one folder of links over every attached lead_partN
    root = Path("/tmp/lead")
    shutil.rmtree(root, ignore_errors=True)
    parts = sorted({Path(p) for p in glob.glob("/kaggle/input/**/lead_part*", recursive=True) if Path(p).is_dir()})
    assert parts, "attach the output of the separation notebook (lead_part1 / lead_part2)"
    for part in parts:
        for wav in part.glob("*/*.wav"):
            link = root / wav.parent.name / wav.name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(wav)
    print("audio:", *parts, "->", sum(1 for _ in root.glob("*/*.wav")), "wavs")
else:
    root = find_one(ROOTS[group])
    import re
    from scaling.common import read_tsv
    want = [r["relpath"] for r in read_tsv("scaling/splits/clips.tsv") if r["shard"] == SHARD]
    have = {p.relative_to(root).as_posix() for p in root.rglob("*.[wm][ap][v3]")}
    if not set(want) <= have:        # Kaggle refuses some characters, so the uploaded copy has _ instead: link the old names
        kaggle_name = lambda p: p if p in have else re.sub("['\"*:<>?|\uff1f]", "_", p)
        links = Path("/tmp/named")
        shutil.rmtree(links, ignore_errors=True)
        for p in want:
            (links / p).parent.mkdir(parents=True, exist_ok=True)
            (links / p).symlink_to(root / kaggle_name(p))
        print(f"{len(set(want) - have)} files have another name in {root}, "
              f"{sum(kaggle_name(p) not in have for p in want)} of them not found")
        root = links
roots = f"--root {group}={root}"
sh(f"python -m scaling.preprocess --shard {SHARD} --out {OUT} --pretrain_dir {PRETRAIN} {roots} "
   f"--deadline_unix {DEADLINE}" + (f" --limit {LIMIT}" if LIMIT else "") + (f" --procs {PROCS}" if PROCS else ""))

# %%
meta = json.loads((OUT / SHARD / "shard.json").read_text())
print({k: meta[k] for k in ("shard", "complete", "n_requested", "n_ok")}, "failed:", meta["failed"][:20],
      "length mismatch:", meta["length_mismatch"][:20])
sh(f"du -sh {OUT / SHARD}")
