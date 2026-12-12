"""Build the clip lists of every training run (deterministic, run once, output committed).

Inputs
  * ``splits/listings/audio_listing.tsv`` output of ``scaling.list_audio`` on Kaggle; every
    MultiSinger-EN file of ``tcsinger_work/<Folder>/<NNNNNNNN>.wav`` is used (20,575 files),
    the same audio as the earlier FreeSVC / Seed-VC scaling runs (checked singer by singer)
  * ``multisinger_en_manifest.csv``      display names only: the manifest is a different
    segmentation of the same videos, so its clip ids do not name the same audio
  * ``splits/freesvc_scaling_split.json`` split of the earlier study ("Seed-VC balanced
    nested draw", fingerprint e57e16b7b6402aaa): the nested singer subsets and the exact
    GTSinger-EN base file list ("base.files", 4,827 singing files) are reused unchanged

Outputs (``scaling/splits/``)
  * ``clips.tsv``     every clip the study can touch, with singer, shard and duration
  * ``singers.tsv``   fixed singer -> spk_id map (InfoNCE labels)
  * ``runs.json``     the 12 runs: singers, clip-list hash, snapshot steps
  * ``runs/<clips>.txt`` sorted clip ids per run

Runs
  * nested   N000..N100: GTSinger-EN (3 singers) + MultiSinger-EN subset of the old split
  * seed 2   N010-s2, N100-s2: same clips as N010 / N100, another seed
  * clip-fraction F010..F075: all 46 MultiSinger-EN singers, each keeping the first
    max(4, round(f * n_s)) of its clips in a fixed hash order; f is chosen so that the
    MultiSinger-EN hours match the nested run of the same row.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scaling.common import (REPO_DIR, SPLITS_DIR, order_key, read_json, read_tsv,
                            sha256_bytes, write_json_atomic, write_tsv)

NESTED_POINTS = [0, 10, 25, 50, 75, 100]
FRACTION_POINTS = [10, 25, 50, 75]
SEEDS = {1: 1234, 2: 4321}            # seed 1 = the author's config seed
SECOND_SEED_POINTS = [10, 100]
STEPS = 250_000                       # author's budget
BATCH = 64                            # P x K = 16 x 4
P_SINGERS, K_CLIPS = 16, 4
SNAPSHOT_EVERY = 25_000
EPOCH_FRACTIONS = [0.25, 0.5, 0.75, 1.0]
MIN_DURATION = 2.1                    # author's data loader skips clips < wav_sec + 0.1
EXPECTED_MS = 20_575                  # tcsinger_work = old split, point 100
EXPECTED_GT = 4_827
FREESVC_FP = "e57e16b7b6402aaa"
N_MS_SHARDS = 4
DEV_VOICES = 8


def norm(name):
    return re.sub(r"[^0-9a-z]", "", name.lower())


def run_name(kind, point, seed_idx=1):
    base = f"{'N' if kind == 'nested' else 'F'}{point:03d}"
    return base if seed_idx == 1 else f"{base}-s{seed_idx}"


def resolve(names, candidates, what):
    """Map old-split names onto keys of ``candidates`` (exact, then normalised)."""
    by_norm = defaultdict(list)
    for c in candidates:
        by_norm[norm(c)].append(c)
    out = {}
    for n in names:
        if n in candidates:
            out[n] = n
            continue
        hits = by_norm.get(norm(n), [])
        if len(hits) != 1:
            hits = [c for c in candidates if norm(c).startswith(norm(n)) or norm(n).startswith(norm(c))]
        if len(hits) != 1:
            raise SystemExit(f"cannot map {what} name {n!r} (candidates: {hits or 'none'})")
        out[n] = hits[0]
    assert len(set(out.values())) == len(out), f"{what}: two names map to the same singer"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO_DIR / "multisinger_en_manifest.csv"))
    ap.add_argument("--listing", default=str(SPLITS_DIR / "listings" / "audio_listing.tsv"))
    ap.add_argument("--freesvc_split", default=str(SPLITS_DIR / "freesvc_scaling_split.json"))
    ap.add_argument("--dev_clips", default=None,
                    help="optional text file of PopBuTFy relpaths (one per dev voice)")
    ap.add_argument("--out", default=str(SPLITS_DIR))
    ap.add_argument("--expect_fingerprint", default=FREESVC_FP, help="tests only")
    ap.add_argument("--expect_gt", type=int, default=EXPECTED_GT, help="tests only")
    args = ap.parse_args()
    out = Path(args.out)
    report = {}

    # ---------------------------------------------------------------- listing
    listing = read_tsv(args.listing)
    by_root = defaultdict(list)
    for r in listing:
        r["duration"] = float(r["duration"])
        by_root[r["root"]].append(r)

    # ---------------------------------------------------------------- MultiSinger-EN (tcsinger_work)
    # All files are used. The singer of a file is its folder; the first 4 digits of the file
    # id identify the same singer (checked).
    prefix_dir, clips = {}, []
    for r in by_root["ms"]:
        parts = r["relpath"].split("/")
        stem = Path(parts[-1]).stem
        assert len(parts) == 2 and re.fullmatch(r"\d{8}", stem), r["relpath"]
        prefix = stem[:4]
        assert prefix_dir.setdefault(prefix, parts[0]) == parts[0], f"prefix {prefix} in two folders"
        clips.append(dict(clip_id=f"ms/{stem}", group="ms", singer=f"MS{prefix}", root="ms",
                          relpath=r["relpath"], duration=r["duration"]))
    assert len({c["clip_id"] for c in clips}) == len(clips), "duplicate clip id"
    assert len(set(prefix_dir.values())) == len(prefix_dir), "one folder holds two singers"
    assert len(clips) == EXPECTED_MS, len(clips)
    prefix_name = {}                                   # display names from the manifest, if present
    if Path(args.manifest).exists():
        with open(args.manifest, encoding="utf-8", newline="") as f:
            for m in csv.DictReader(f):
                prefix_name.setdefault(m["utterance"].rsplit("_", 1)[1][:4], m["singer"])
    report["ms"] = {"clips": len(clips), "singers": len(prefix_dir),
                    "hours": round(sum(c["duration"] for c in clips) / 3600, 3)}
    dir_to_key = {d: f"MS{p}" for p, d in prefix_dir.items()}

    # ---------------------------------------------------------------- old split
    old = read_json(args.freesvc_split)
    fp = sha256_bytes(json.dumps(old["subsets"], sort_keys=True).encode())[:16]
    assert fp == old.get("fingerprint") == args.expect_fingerprint, f"old split fingerprint {fp}"
    subsets = {int(k): v for k, v in old["subsets"].items()}
    assert sorted(subsets) == NESTED_POINTS, sorted(subsets)
    for a, b in zip(NESTED_POINTS, NESTED_POINTS[1:]):
        assert set(subsets[a]) <= set(subsets[b]), f"subsets {a} not inside {b}"
    ms_map = resolve(subsets[100], list(dir_to_key), "MultiSinger-EN")
    assert len(ms_map) == len(dir_to_key) == 46, (len(ms_map), len(dir_to_key))
    # same audio as the earlier study: per-singer file counts and hours of the old split
    ms_by_dir = defaultdict(list)
    for c in clips:
        ms_by_dir[c["relpath"].split("/")[0]].append(c["duration"])
    for name, folder in ms_map.items():
        ref = old["per_singer"][name]
        n, h = len(ms_by_dir[folder]), sum(ms_by_dir[folder]) / 3600
        assert n == ref["files"] and abs(h - ref["hours"]) < 0.01, (name, n, ref["files"], h, ref["hours"])
    assert len(clips) == old["stats"]["100"]["files"], (len(clips), old["stats"]["100"]["files"])
    report["old_split"] = {"fingerprint": fp, "source": old.get("source"),
                           "singers_per_point": {p: len(subsets[p]) for p in NESTED_POINTS}}

    # ---------------------------------------------------------------- GTSinger-EN base
    # The base is the exact file list of the old split ("GTSinger English, singing only",
    # speech dropped). Paths there start with "English/"; the listing root may be the
    # GTSinger folder or its "English" sub-folder, so both are matched without that prefix.
    def strip_en(p):
        return p[len("English/"):] if p.startswith("English/") else p

    base = old["base"]
    base_files = [strip_en(p) for p in base["files"]]
    assert len(base_files) == len(set(base_files)) == args.expect_gt, len(base_files)
    gt_rows = {strip_en(r["relpath"]): r for r in by_root["gt"]}
    lost = [p for p in base_files if p not in gt_rows]
    assert not lost, f"{len(lost)} GTSinger base files not in the listing, e.g. {lost[:3]}"
    for p in base_files:
        r = gt_rows[p]
        clips.append(dict(clip_id="gt/" + p.rsplit(".", 1)[0], group="gt", singer="GT:" + p.split("/")[0],
                          root="gt", relpath=r["relpath"], duration=r["duration"]))
    gt_singers = sorted({c["singer"] for c in clips if c["group"] == "gt"})
    assert len(gt_singers) == 3, gt_singers
    gt_hours = sum(c["duration"] for c in clips if c["group"] == "gt") / 3600
    report["gt"] = {"files": len(base_files), "singers": gt_singers, "hours": round(gt_hours, 3),
                    "hours_in_old_split": base.get("hours"),
                    "listing_wavs_not_in_base": sum(1 for k in gt_rows if k.lower().endswith(".wav")) - len(base_files)}
    assert abs(gt_hours - base["hours"]) < 0.05, f"GTSinger base: {gt_hours:.3f} h vs {base['hours']} h"

    # ---------------------------------------------------------------- PopBuTFy dev (monitoring only)
    # Explicit list (--dev_clips) or, by default, one clip of each of DEV_VOICES voices chosen
    # in a fixed hash order. Dev is never used to select a checkpoint (GUIDELINES 3).
    pb = [r for r in by_root.get("pb", []) if r["duration"] >= MIN_DURATION]
    voice_of = lambda rel: rel.split("/")[0].split("_singing")[0]   # Female10_singing_<song>_<take>
    dev_rel = []
    if args.dev_clips:
        dev_rel = [l.strip() for l in Path(args.dev_clips).read_text().splitlines() if l.strip()]
    elif pb:
        voices = sorted({voice_of(r["relpath"]) for r in pb}, key=lambda v: order_key("dev-voice/" + v))
        for v in voices[:DEV_VOICES]:
            dev_rel.append(min((r["relpath"] for r in pb if voice_of(r["relpath"]) == v),
                               key=lambda p: order_key("dev-clip/" + p)))
    else:
        print("[warn] no PopBuTFy listing and no --dev_clips: no dev set")
    pb_by_rel = {r["relpath"]: r for r in by_root.get("pb", [])}
    for rel in dev_rel:
        r = pb_by_rel[rel]
        clips.append(dict(clip_id="pb/" + rel.rsplit(".", 1)[0], group="pb",
                          singer="PB:" + voice_of(rel), root="pb", relpath=rel,
                          duration=r["duration"]))
    report["dev"] = {"clips": len(dev_rel)}

    # ---------------------------------------------------------------- filters, singers, shards
    short = [c["clip_id"] for c in clips if c["duration"] < MIN_DURATION]
    report["dropped_shorter_than_s"] = {"threshold": MIN_DURATION, "count": len(short),
                                        "by_group": dict(Counter(c.split("/")[0] for c in short))}
    usable = [c for c in clips if c["duration"] >= MIN_DURATION]
    by_singer = defaultdict(list)
    for c in usable:
        by_singer[c["singer"]].append(c)

    singer_keys = (gt_singers + sorted(set(dir_to_key.values()))
                   + sorted({c["singer"] for c in usable if c["group"] == "pb"}))
    spk_id = {k: i for i, k in enumerate(singer_keys)}
    name_of = {f"MS{p}": n for p, n in prefix_name.items()}
    folder_of = {v: k for k, v in dir_to_key.items()}
    singers_rows = [dict(singer=k, spk_id=spk_id[k], group=k[:2].lower(),
                         name=name_of.get(k, k.split(":", 1)[-1]), folder=folder_of.get(k, k.split(":", 1)[-1]),
                         clips=len(by_singer[k]),
                         hours=round(sum(c["duration"] for c in by_singer[k]) / 3600, 4))
                    for k in singer_keys]

    # shards for preprocessing: GTSinger, 4 MultiSinger-EN shards balanced by hours, dev
    ms_hours = sorted(((sum(c["duration"] for c in by_singer[k]), k) for k in dir_to_key.values()),
                      reverse=True)
    load = [0.0] * N_MS_SHARDS
    shard_of = {}
    for h, k in ms_hours:
        i = min(range(N_MS_SHARDS), key=lambda j: (load[j], j))
        shard_of[k] = f"ms{i + 1}"
        load[i] += h
    for c in clips:
        c["shard"] = {"gt": "gt", "pb": "pb"}.get(c["group"]) or shard_of[c["singer"]]
        c["usable"] = int(c["duration"] >= MIN_DURATION)

    # ---------------------------------------------------------------- runs
    def ms_keys_at(point):
        return sorted(dir_to_key[ms_map[n]] for n in subsets[point])

    def hours(cl):
        return sum(c["duration"] for c in cl) / 3600

    clip_lists, runs = {}, {}

    def add_run(name, kind, point, seed_idx, singers, cl, extra):
        ids = sorted(c["clip_id"] for c in cl)
        key = name.split("-s")[0]
        clip_lists[key] = ids
        ms = [c for c in cl if c["group"] == "ms"]
        runs[name] = dict(name=name, kind=kind, point=point, seed=SEEDS[seed_idx], seed_index=seed_idx,
                          singers=sorted(singers), n_singers=len(singers),
                          n_singers_ms=len({c["singer"] for c in ms}),
                          n_clips=len(ids), n_clips_ms=len(ms),
                          hours=round(hours(cl), 4), hours_ms=round(hours(ms), 4),
                          clips_file=f"runs/{key}.txt",
                          clips_sha256=sha256_bytes(("\n".join(ids) + "\n").encode()), **extra)

    for p in NESTED_POINTS:
        singers = gt_singers + ms_keys_at(p)
        cl = [c for s in singers for c in by_singer[s]]
        for si in [1] + ([2] if p in SECOND_SEED_POINTS else []):
            add_run(run_name("nested", p, si), "nested", p, si, singers, cl, {})

    ms_all = sorted(dir_to_key.values())
    ranked = {s: sorted(by_singer[s], key=lambda c: order_key(c["clip_id"])) for s in ms_all}

    cum = {}
    for s in ms_all:
        acc = [0.0]
        for c in ranked[s]:
            acc.append(acc[-1] + c["duration"])
        cum[s] = acc

    def keep(s, f):
        return max(K_CLIPS, round(f * len(ranked[s])))

    def fraction_hours(f):
        return sum(cum[s][keep(s, f)] for s in ms_all) / 3600

    def fraction_subset(f):
        return [c for s in ms_all for c in ranked[s][:keep(s, f)]]

    for p in FRACTION_POINTS:
        target = runs[run_name("nested", p)]["hours_ms"]
        best = min((abs(fraction_hours(i / 2000) - target), i / 2000) for i in range(1, 2001))
        f = best[1]
        cl = [c for s in gt_singers for c in by_singer[s]] + fraction_subset(f)
        add_run(run_name("fraction", p), "clip_fraction", p, 1, gt_singers + ms_all, cl,
                {"f": f, "target_hours_ms": target})

    # epoch bookkeeping: E* = epochs of the reference run (N100) after STEPS updates
    n_ref = runs["N100"]["n_clips"]
    e_star = STEPS * BATCH / n_ref
    for r in runs.values():
        spe = r["n_clips"] / BATCH
        em = round(e_star * spe)
        r.update(steps=STEPS, steps_per_epoch=round(spe, 3), epoch_matched_step=em,
                 epochs_at_end=round(STEPS / spe, 2),
                 snapshot_steps=sorted(set(range(SNAPSHOT_EVERY, STEPS + 1, SNAPSHOT_EVERY))
                                       | {round(q * em) for q in EPOCH_FRACTIONS}),
                 full_snapshot_steps=sorted({em, STEPS}))

    # nesting sanity: nested runs and fraction runs are each nested in clip lists
    for seq in (["N000", "N010", "N025", "N050", "N075", "N100"], ["N000", "F010", "F025", "F050", "F075", "N100"]):
        for a, b in zip(seq, seq[1:]):
            assert set(clip_lists[a]) <= set(clip_lists[b]), f"{a} not inside {b}"

    # ---------------------------------------------------------------- write
    write_tsv(out / "clips.tsv", sorted(clips, key=lambda c: c["clip_id"]),
              ["clip_id", "group", "singer", "shard", "usable", "duration", "root", "relpath"])
    write_tsv(out / "singers.tsv", singers_rows,
              ["singer", "spk_id", "group", "name", "folder", "clips", "hours"])
    for key, ids in clip_lists.items():
        p = out / "runs" / f"{key}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(ids) + "\n", encoding="utf-8")
    meta = dict(version=1, steps=STEPS, batch=BATCH, P=P_SINGERS, K=K_CLIPS,
                min_duration_s=MIN_DURATION, reference_run="N100", E_star=round(e_star, 3),
                inputs={"manifest_sha256": (hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
                                            if Path(args.manifest).exists() else None),
                        "listing_sha256": hashlib.sha256(Path(args.listing).read_bytes()).hexdigest(),
                        "freesvc_split_fingerprint": fp},
                report=report, runs=runs)
    write_json_atomic(out / "runs.json", meta)
    # the split files are not in the repo (dataset-derived); their hashes are what a run cites
    sums = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [out / "clips.tsv", out / "singers.tsv", out / "runs.json", *sorted((out / "runs").glob("*.txt"))]}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {k}\n" for k, h in sums.items()), encoding="utf-8")
    print("splits fingerprint (sha256 of SHA256SUMS):",
          hashlib.sha256((out / "SHA256SUMS").read_bytes()).hexdigest()[:16])

    print(f"E* = {e_star:.1f} epochs (N100 after {STEPS} steps)")
    print(f"{'run':9s} {'singers':>7s} {'ms':>3s} {'clips':>6s} {'hours':>6s} {'ms_h':>6s} "
          f"{'f':>6s} {'ep@end':>7s} {'ep-match':>8s}")
    for r in runs.values():
        print(f"{r['name']:9s} {r['n_singers']:7d} {r['n_singers_ms']:3d} {r['n_clips']:6d} "
              f"{r['hours']:6.2f} {r['hours_ms']:6.2f} {r.get('f', ''):>6} "
              f"{r['epochs_at_end']:7.1f} {r['epoch_matched_step']:8d}")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
