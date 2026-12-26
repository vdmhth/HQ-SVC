"""Clip lists of the 66-singer study, in the format ``preprocess`` and ``train`` read.

    python -m scaling.build_splits66 --splits_v1 DIR --old_splits DIR --out scaling/splits

Inputs
  * ``--splits_v1``   the frozen split of the 66-singer MultiSinger-EN: ``clips.csv`` (clip_id,
    wav, singer, duration, ht1_split, ht1_role, eval_ok), ``singers.csv`` and ``ht2_runs/<RUN>.txt``;
    optional ``skip_clips.txt``: near-silent clips. Their features are extracted like all others,
    but no run trains on them; ``--keep_silent`` leaves them in, without extracting anything again
  * ``--old_splits``  ``scaling/splits/`` of the 46-singer study. Only its GTSinger-EN base and
    its PopBuTFy dev clips are taken, with unchanged clip ids, so the ``gt`` and ``pb`` feature
    shards of that study are reused as they are. Without it only the HT1 runs are written.

Runs (version 2 of ``runs.json``; the audio and singers differ from version 1, so a run name
shared with the earlier study does not mean the same training data)
  * ``HT1``        model comparison: the clips with ht1_role = train, no GTSinger-EN. Constant LR
    for 200k updates; 150k and 200k keep the optimizer, so both cooldown schedules (200k + 50k and
    150k + 100k, 250k updates in total) branch off one trunk. Monitored on the valid singers.
  * ``HT1-ft``     the same clips, fine-tuned from the released checkpoint (recipe of R100)
  * ``N000`` .. ``N100``, ``F010`` .. ``F075``, ``-s2``   scaling runs: GTSinger-EN + the list in
    ``ht2_runs``. The trunk is 200k updates at constant LR. It keeps the optimizer at the start
    points of both cooldown schedules, so it can be trained before the HT1 LR test picks one.

``cooldowns`` of a scaling run lists its branches per schedule: ``final`` (as many updates as every
other run) and ``epoch_matched`` (as many epochs as N100), each with 1/5 or 2/5 of its updates in
the cooldown. Both schedules end at the same step, 1.25 x the trunk step of that reading.

Feature shards ``ms1`` .. ``ms4`` hold whole singers. ms1 + ms2 are the singers of ``lead_part1``
and ms3 + ms4 those of ``lead_part2`` (same greedy balance as the separation notebook).
"""
import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from scaling.add_finetune_runs import FT_EARLY, FT_LR, FT_SNAPSHOT_EVERY, FT_STEPS, FT_WARMUP, RELEASE_FILE
from scaling.common import SPLITS_DIR, order_key, read_tsv, sha256_bytes, write_json_atomic, write_tsv

BATCH, P_SINGERS, K_CLIPS = 64, 16, 4
MIN_DURATION = 2.1                    # paper and author's loader: shorter clips are excluded
SEEDS = {1: 1234, 2: 4321}
SNAPSHOT_EVERY = 25_000
EPOCH_FRACTIONS = [0.25, 0.5, 0.75, 1.0]
HT1_TRUNK, HT1_FULL = 200_000, [150_000, 200_000]
TRUNK = 200_000                       # constant-LR updates of the scaling runs
COOLDOWNS = {"200k+50k": (1.0, 0.25), "150k+100k": (0.75, 0.5)}   # start, length as a share of the reading's step
DEV_CLIPS_PER_SINGER = 10
CLIP_HEADER = ["clip_id", "group", "singer", "shard", "usable", "duration", "root", "relpath"]
SINGER_HEADER = ["singer", "spk_id", "group", "name", "folder", "clips", "hours"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def hours(clips):
    return sum(c["duration"] for c in clips) / 3600


def balance(by_singer, keys, n):
    """Greedy: longest singer first, always into the lightest bin."""
    bins, load = [[] for _ in range(n)], [0.0] * n
    for k in sorted(keys, key=lambda k: (-hours(by_singer[k]), k)):
        i = load.index(min(load))
        bins[i].append(k)
        load[i] += hours(by_singer[k])
    return bins


def cooldown_branches(em, start, length):
    """Branches of one schedule for a run whose epoch-matched step is ``em``; N100 has one for both readings."""
    out = {}
    for reading, step in (("final", TRUNK), ("epoch_matched", em)):
        s, end = round(start * step), round((start + length) * step)
        out.setdefault(s, dict(from_step=s, steps=end - s, readings=[]))["readings"].append(reading)
    return list(out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_v1", required=True)
    ap.add_argument("--old_splits", default=None)
    ap.add_argument("--out", default=str(SPLITS_DIR))
    ap.add_argument("--keep_silent", action="store_true", help="train on the clips of skip_clips.txt too")
    args = ap.parse_args()
    v1, out = Path(args.splits_v1), Path(args.out)

    # ---------------------------------------------------------------- MultiSinger-EN, 66 singers
    clips, role, no_eval = [], {}, set()
    for r in read_csv(v1 / "clips.csv"):
        cid = r["clip_id"]
        assert re.fullmatch(r"\d{8}", cid) and r["wav"] == f"{r['singer']}/{r['singer']}_{cid}.wav", r
        clips.append(dict(clip_id=f"ms/{cid}", group="ms", singer=f"MS{cid[:4]}", root="ms",
                          relpath=r["wav"], duration=float(r["duration"]), name=r["singer"]))
        role[f"ms/{cid}"] = (r["ht1_split"], r["ht1_role"])
        if r["eval_ok"] == "0":
            no_eval.add(f"ms/{cid}")
    ms = {c["clip_id"]: c for c in clips}
    assert len(ms) == len(clips), "duplicate clip id"
    name_of = {}
    for c in clips:
        assert name_of.setdefault(c["singer"], c["name"]) == c["name"], f"{c['singer']} has two names"
    assert len(set(name_of.values())) == len(name_of) == len(read_csv(v1 / "singers.csv"))
    ms_singers = sorted(name_of)
    by_singer = defaultdict(list)
    for c in clips:
        by_singer[c["singer"]].append(c)
    shard_of = {}
    # the separation notebook breaks ties by singer name, balance() by id: no two singers tie
    for p, part in enumerate(balance(by_singer, ms_singers, 2)):
        for q, keys in enumerate(balance(by_singer, part, 2)):
            shard_of.update({k: f"ms{2 * p + q + 1}" for k in keys})
    for c in clips:
        c["shard"], c["usable"] = shard_of[c["singer"]], int(c["duration"] >= MIN_DURATION)

    # ---------------------------------------------------------------- GTSinger-EN base and dev clips
    old_singers = {}
    if args.old_splits:
        old = Path(args.old_splits)
        old_singers = {r["singer"]: r for r in read_tsv(old / "singers.tsv")}
        for r in read_tsv(old / "clips.tsv"):
            if r["group"] in ("gt", "pb"):
                clips.append(dict(r, duration=float(r["duration"]), usable=int(r["usable"])))
                by_singer[r["singer"]].append(clips[-1])
    usable = {c["clip_id"]: c for c in clips if c["usable"]}
    gt = [c for c in usable.values() if c["group"] == "gt"]
    gt_singers = sorted({c["singer"] for c in gt})
    pb_singers = sorted({c["singer"] for c in usable.values() if c["group"] == "pb"})
    if args.old_splits:
        assert len(gt_singers) == 3 and pb_singers, (gt_singers, pb_singers)
    singers_rows = []
    for i, k in enumerate(gt_singers + ms_singers + pb_singers):
        have = [c for c in by_singer[k] if c["usable"]]
        o = old_singers.get(k, {})
        singers_rows.append(dict(singer=k, spk_id=i, group=have[0]["group"], name=name_of.get(k) or o["name"],
                                 folder=name_of.get(k) or o["folder"], clips=len(have),
                                 hours=round(hours(have), 4)))

    # ---------------------------------------------------------------- runs
    lists, runs, skip = {}, {}, set()
    if (v1 / "skip_clips.txt").exists() and not args.keep_silent:
        skip = {"ms/" + x for x in (v1 / "skip_clips.txt").read_text(encoding="utf-8").split()}
        assert skip <= set(ms), "skip_clips.txt names unknown clips"

    def add(name, kind, point, seed_idx, ids, list_name, steps, full, **extra):
        ids = sorted(i for i in ids if i in usable and i not in skip)
        lists[list_name] = ids
        cl = [usable[i] for i in ids]
        n = Counter(c["singer"] for c in cl)
        assert min(n.values()) >= K_CLIPS, f"{name}: a singer has fewer than {K_CLIPS} clips"
        m = [c for c in cl if c["group"] == "ms"]
        runs[name] = dict(name=name, kind=kind, point=point, seed=SEEDS[seed_idx], seed_index=seed_idx,
                          singers=sorted(n), n_singers=len(n), n_singers_ms=len({c["singer"] for c in m}),
                          n_clips=len(ids), n_clips_ms=len(m), hours=round(hours(cl), 4),
                          hours_ms=round(hours(m), 4), clips_file=f"runs/{list_name}.txt",
                          clips_sha256=sha256_bytes(("\n".join(ids) + "\n").encode()),
                          steps=steps, steps_per_epoch=round(len(ids) / BATCH, 3),
                          epochs_at_end=round(steps * BATCH / len(ids), 2), epoch_matched_step=steps,
                          snapshot_steps=sorted(set(range(SNAPSHOT_EVERY, steps + 1, SNAPSHOT_EVERY)) | set(full)),
                          full_snapshot_steps=sorted(full), **extra)

    by_role = defaultdict(list)
    for i, (split, ro) in role.items():
        by_role[ro].append(i)
    dev = []
    for s in sorted({ms[i]["singer"] for i in by_role["monitor"]}):
        dev += sorted((i for i in by_role["monitor"] if ms[i]["singer"] == s and i not in no_eval), key=order_key)[:DEV_CLIPS_PER_SINGER]
    assert dev and all(role[i][0] == "valid" for i in dev)
    lists["HT1_dev"] = sorted(dev)
    dev_file = dict(dev_clips_file="runs/HT1_dev.txt",
                    dev_clips_sha256=sha256_bytes(("\n".join(lists["HT1_dev"]) + "\n").encode()))
    add("HT1", "compare", None, 1, by_role["train"], "HT1", HT1_TRUNK, HT1_FULL, **dev_file)
    add("HT1-ft", "finetune", None, 1, by_role["train"], "HT1", FT_STEPS, [FT_STEPS],
        init=dict(checkpoint=RELEASE_FILE, source="release (Mandarin, author)"),
        optim=dict(lr=FT_LR, warmup_steps=FT_WARMUP), **dev_file)
    runs["HT1-ft"]["snapshot_steps"] = sorted(set(FT_EARLY) | set(range(FT_SNAPSHOT_EVERY, FT_STEPS + 1,
                                                                        FT_SNAPSHOT_EVERY)))
    assert {role[i][0] for i in lists["HT1"]} == {"train"} and not set(dev) & set(lists["HT1"])

    e_star = None
    if args.old_splits:
        gt_ids = [c["clip_id"] for c in gt]
        add("N000", "nested", 0, 1, gt_ids, "N000", TRUNK, [TRUNK])
        for f in sorted((v1 / "ht2_runs").glob("*.txt")):
            m = re.fullmatch(r"([NF])(\d{3})(?:-s(\d))?", f.stem)
            ids = ["ms/" + x for x in f.read_text(encoding="utf-8").split()]
            assert m and len(set(ids)) == len(ids) and set(ids) <= set(ms), f
            # unlike the 46-singer study, N010-s2 draws other singers: every run has its own list
            add(f.stem, "nested" if m[1] == "N" else "clip_fraction", int(m[2]), int(m[3] or 1),
                gt_ids + ids, f.stem, TRUNK, [TRUNK])
        n_ref = runs["N100"]["n_clips"]
        e_star = round(TRUNK * BATCH / n_ref, 3)
        for r in runs.values():
            if r["kind"] in ("nested", "clip_fraction"):       # same epochs as N100 at its end
                em = round(TRUNK * r["n_clips"] / n_ref)
                cooldowns = {name: cooldown_branches(em, *x) for name, x in COOLDOWNS.items()}
                full = {b["from_step"] for bs in cooldowns.values() for b in bs}
                r.update(epoch_matched_step=em, cooldowns=cooldowns, full_snapshot_steps=sorted(full),
                         snapshot_steps=sorted(set(r["snapshot_steps"]) | full | {round(q * em) for q in EPOCH_FRACTIONS}))
        for seq in (["N000", "N010", "N025", "N050", "N075", "N100"], ["N000", "F010", "F025", "F050", "F075", "N100"]):
            for a, b in zip(seq, seq[1:]):
                assert set(lists[a]) < set(lists[b]), f"{a} not inside {b}"

    # ---------------------------------------------------------------- write
    write_tsv(out / "clips.tsv", sorted(clips, key=lambda c: c["clip_id"]), CLIP_HEADER)
    write_tsv(out / "singers.tsv", singers_rows, SINGER_HEADER)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    for f in (out / "runs").glob("*.txt"):
        f.unlink()
    for name, ids in lists.items():
        (out / "runs" / f"{name}.txt").write_bytes(("\n".join(ids) + "\n").encode("utf-8"))
    report = dict(ms=dict(clips=len(ms), singers=len(ms_singers), hours=round(hours(ms.values()), 3)),
                  gt=dict(clips=len(gt), hours=round(hours(gt), 3)),
                  silent_not_trained_on=len(skip),
                  dropped_shorter_than_s=dict(threshold=MIN_DURATION, count=len(clips) - len(usable)))
    write_json_atomic(out / "runs.json", dict(
        version=2, steps=TRUNK, batch=BATCH, P=P_SINGERS, K=K_CLIPS, min_duration_s=MIN_DURATION,
        reference_run="N100", E_star=e_star, report=report, runs=runs,
        inputs=dict(clips_csv_sha256=hashlib.sha256((v1 / "clips.csv").read_bytes()).hexdigest(),
                    old_clips_tsv_sha256=(hashlib.sha256((Path(args.old_splits) / "clips.tsv").read_bytes()).hexdigest()
                                          if args.old_splits else None))))
    files = [out / "clips.tsv", out / "singers.tsv", out / "runs.json", *sorted((out / "runs").glob("*.txt"))]
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n" for p in files), encoding="utf-8")

    print(report)
    for s in ("ms1", "ms2", "ms3", "ms4"):
        cl = [c for c in ms.values() if c["shard"] == s]
        print(f"{s}: {len({c['singer'] for c in cl}):2d} singers {len(cl):5d} clips {hours(cl):6.2f} h")
    print(f"{'run':8s} {'singers':>7s} {'clips':>6s} {'hours':>6s} {'steps':>7s} {'epochs':>7s} {'ep-match':>8s}")
    for r in runs.values():
        print(f"{r['name']:8s} {r['n_singers']:7d} {r['n_clips']:6d} {r['hours']:6.2f} {r['steps']:7d} "
              f"{r['epochs_at_end']:7.1f} {r['epoch_matched_step']:8d}")


if __name__ == "__main__":
    main()
