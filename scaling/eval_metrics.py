"""Objective metrics of every conversion, per pair, raw (Kaggle GPU; GUIDELINES 9.1).

Protocol of the FreeSVC scaling evaluation (``scaling.eval_common``): reference banks from
``eval_pairs``, calibration on the banks (K-clip centroids, 20 splits), ReDimNet-b6 and
ReDimNet2-b6 embeddings, WORLD F0 against the source transposed by the pair's key.

Everything is stored raw and per file, so other aggregations (another calibration, a
merged PopBuTFy + NUS-48E set, another ID candidate set) need no new embedding or F0:

    <out>/emb/<encoder>/real.npz            bank, source and reference clips (keys "pb:..." / "pack:...")
    <out>/emb/<encoder>/<checkpoint>.npz    outputs, keys "<ref_mode>|<pair_id>", with the wav sha256
    <out>/f0/real.npz, f0/<checkpoint>.npz  WORLD F0 contours (16 kHz, 10 ms)
    <out>/calibration.json                  per encoder: ceiling, floor, gender floors, d', AUC, EER
    <out>/centroids.npz                     per encoder: the mean centroid of every bank singer
    <out>/per_pair.tsv                      one row per (checkpoint, ref_mode, pair): raw cosines,
                                            SECS, leakage (pooled and gender-matched), same-gender
                                            ID, F0 metrics, output checks
Caches are reused when the output is attached again (``--resume_from``); a changed wav
(sha256) is recomputed.

    python -m scaling.eval_metrics --eval_dir .../eval_pairs --infer_dir .../infer [.../infer ...] \
        --pack .../inference_pack --pb_root .../popbutfy/data --out /kaggle/working/eval
"""
import argparse
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scaling.common import env_info, git_info, read_json, read_tsv, sha256_file, write_json_atomic, write_tsv
from scaling import eval_common as ec

GUARD_DUR_RATIO = (0.8, 1.25)
GUARD_SILENT_DB = -55.0


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- caches
def load_emb(path):
    if not path.exists():
        return {}, {}
    z = np.load(path, allow_pickle=False)
    keys = z["keys"].tolist()
    return dict(zip(keys, z["emb"])), dict(zip(keys, z["sha"].tolist()))


def save_emb(path, emb, sha):
    keys = sorted(emb)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, keys=np.array(keys), sha=np.array([sha[k] for k in keys]),
             emb=np.stack([emb[k] for k in keys]).astype(np.float32))
    os.replace(tmp, path)


def load_f0(path):
    if not path.exists():
        return {}, {}
    z = np.load(path, allow_pickle=False)
    keys, off, val = z["keys"].tolist(), z["offsets"], z["values"]
    return ({k: val[off[i]:off[i + 1]] for i, k in enumerate(keys)}, dict(zip(keys, z["sha"].tolist())))


def save_f0(path, f0, sha):
    keys = sorted(f0)
    path.parent.mkdir(parents=True, exist_ok=True)
    off = np.cumsum([0] + [len(f0[k]) for k in keys])
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, keys=np.array(keys), sha=np.array([sha[k] for k in keys]), offsets=off,
             values=np.concatenate([f0[k] for k in keys]).astype(np.float32) if keys else np.zeros(0, np.float32))
    os.replace(tmp, path)


def probe(p):
    import soundfile as sf
    x, sr = sf.read(str(p), dtype="float32", always_2d=True)
    x = x.mean(1)
    rms = float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0
    return dict(dur=len(x) / sr, rms_db=20 * math.log10(rms + 1e-12))


class Embedder:
    def __init__(self, encoders, device):
        self.encoders, self.device, self.fns = encoders, device, None

    def __call__(self, items):
        """items: [(key, path)] -> {enc: {key: unit vector}} (files < 0.5 s or unreadable are left out)."""
        if self.fns is None:
            self.fns = {e: ec.make_encoder(e, self.device) for e in self.encoders}
        out = {e: {} for e in self.encoders}

        def safe(p):
            try:
                return ec.load16(p)
            except Exception as ex:
                print("  unreadable:", p, repr(ex)[:100])
                return None
        with ThreadPoolExecutor(4) as ex:
            for (k, _), x in zip(items, ex.map(safe, [p for _, p in items])):
                if x is None or len(x) < ec.SR // 2:
                    continue
                for e, fn in self.fns.items():
                    out[e][k] = fn(x)
        return out


def f0_many(paths, workers):
    if os.name == "nt" or workers <= 1:
        with ThreadPoolExecutor(max(1, workers)) as ex:
            return list(ex.map(ec.f0_track, paths))
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        return list(ex.map(ec.f0_track, paths, chunksize=8))


def update_cache(path_emb, path_f0, items, embedder, encoders, want_f0, workers):
    """items: {key: (abs path, sha256)}. Embeds / tracks what is missing or changed; returns the caches."""
    emb = {e: load_emb(path_emb(e)) for e in encoders}
    f0, f0_sha = load_f0(path_f0)
    todo = [k for k, (_, s) in items.items() if any(emb[e][1].get(k) != s for e in encoders)]
    if todo:
        got = embedder([(k, items[k][0]) for k in todo])
        for e in encoders:
            E, S = emb[e]
            for k in todo:
                if k in got[e]:
                    E[k], S[k] = got[e][k], items[k][1]
                else:
                    E.pop(k, None)
                    S.pop(k, None)
            save_emb(path_emb(e), E, S)
    todo_f0 = [k for k in want_f0 if f0_sha.get(k) != items[k][1]]
    if todo_f0:
        for k, v in zip(todo_f0, f0_many([items[k][0] for k in todo_f0], workers)):
            f0[k], f0_sha[k] = v, items[k][1]
        save_f0(path_f0, f0, f0_sha)
    return {e: emb[e][0] for e in encoders}, f0, len(todo), len(todo_f0)


def checkpoint_info(tag):
    if tag == "release":
        return "release", 250000
    run, step = tag.rsplit("_step", 1)
    return run, int(step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="output of scaling.eval_pairs")
    ap.add_argument("--infer_dir", required=True, nargs="+", help="one or more outputs of scaling.infer")
    ap.add_argument("--corpus", default="popbutfy")
    ap.add_argument("--pack", default=None, help="FreeSVC inference_pack (PopBuTFy set)")
    ap.add_argument("--pb_root", default=None, help="PopBuTFy audio (PopBuTFy set)")
    ap.add_argument("--encoders", default=",".join(ec.SPK_ENCODERS))
    ap.add_argument("--splits", default="report")
    ap.add_argument("--ref_modes", default="ref20,ref1")
    ap.add_argument("--ckpts", default="all", help="all | comma-separated checkpoint tags")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume_from", default=None, help="an earlier output of this script (its caches are reused)")
    ap.add_argument("--expect_calibration", default=None, help="calibration.json of the FreeSVC evaluation, to compare")
    ap.add_argument("--f0_workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--torch_hub", default=None,
                    help="torch.hub cache of 00_assets (encoder code + weights): no download, no Internet")
    args = ap.parse_args()
    if args.torch_hub:
        ec.use_local_hub(args.torch_hub)

    out = Path(args.out)
    if args.resume_from and not (out / "emb").exists():
        log(f"reusing caches of {args.resume_from}")
        shutil.copytree(args.resume_from, out, dirs_exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    encoders = args.encoders.split(",")
    modes = args.ref_modes.split(",")
    ev = Path(args.eval_dir)
    ev_meta = read_json(ev / "meta.json")
    pairs = [p for p in read_tsv(ev / f"pairs_{args.corpus}.tsv") if p["split"] in args.splits.split(",")]
    refs = [r for r in read_tsv(ev / f"refs_{args.corpus}.tsv") if r["ref_mode"] in modes]
    bank_rows = read_tsv(ev / f"bank_{args.corpus}.tsv")
    roots = {"pack": args.pack, "pb": args.pb_root, "ev": ev}     # ev: clips written by eval_pairs_nus

    def resolve(k):
        kind, rel = k.split(":", 1)
        assert roots[kind] is not None, f"{k}: pass --{kind if kind == 'pack' else 'pb_root'}"
        return Path(roots[kind]) / rel

    # ---- bank, in the order of the FreeSVC evaluation: singers by (gender, name), clips in pick order.
    #      calibrate() draws the random centroids singer by singer, so this order fixes its numbers.
    by_singer = defaultdict(list)
    for r in sorted(bank_rows, key=lambda r: int(r["rank"])):
        by_singer[r["singer"]].append(r.get("path") or f"pb:{r['pb_relpath']}")
    # gender: from the pair list (NUS-48E: measured by eval_pairs_nus), else from the PopBuTFy name
    G = {x: ec.gender(x) for x in set(by_singer) | {p["src_singer"] for p in pairs} | {p["tgt_singer"] for p in pairs}}
    for p in pairs:
        G[p["src_singer"]] = p.get("src_gender") or G[p["src_singer"]]
        G[p["tgt_singer"]] = p.get("tgt_gender") or G[p["tgt_singer"]]
    assert all(g in ("F", "M") for g in G.values()), G
    BANK = {x: by_singer[x] for x in sorted(by_singer, key=lambda x: (G[x], x))}
    TARGETS = sorted({p["tgt_singer"] for p in pairs}, key=lambda t: (G[t], t))
    missing = [x for x in TARGETS + [p["src_singer"] for p in pairs] if x not in BANK]
    assert not missing, f"singers without a bank: {sorted(set(missing))}"
    K = ev_meta["bank"]["k"]

    versions = {read_json(Path(d) / "infer_meta.json").get("splits_version")
                for d in args.infer_dir if (Path(d) / "infer_meta.json").exists()}

    # ---- outputs of the inference
    by_src = {p["pair_id"]: p["src_path"] for p in pairs}
    rows, seen, other = {}, {}, 0
    for d in args.infer_dir:
        d = Path(d)
        for rp in sorted((d / "rows").glob("*.jsonl")):
            for line in rp.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # cut short (session killed while writing)
                    print(f"  skipped a broken row line in {rp}", flush=True)
                    continue
                if r["pair_id"] not in by_src:     # another corpus (its own eval_metrics run)
                    other += 1
                    continue
                if r["ref_mode"] not in modes or r["split"] not in args.splits.split(","):
                    continue
                if args.ckpts != "all" and r["checkpoint"] not in args.ckpts.split(","):
                    continue
                key = (r["checkpoint"], r["ref_mode"], r["pair_id"])
                if key in rows and rows[key]["sha256"] != r["sha256"]:
                    raise SystemExit(f"{key} found twice with different audio: {seen[key]} and {d}")
                r["_path"] = d / r["wav"]
                r.setdefault("src_input", by_src[r["pair_id"]])     # the audio the conversion started from
                rows[key], seen[key] = r, d
    ckpts = sorted({k[0] for k in rows})
    if other:
        log(f"{other} rows of pairs outside pairs_{args.corpus}.tsv skipped (another corpus)")
    # a (checkpoint, mode) with no output at all was not converted in that mode (e.g. the extra
    # snapshots, ref20 only): listed once; inside a converted (checkpoint, mode) every pair is expected
    done_cm = {(k[0], k[1]) for k in rows}
    not_converted = sorted((c, m) for c in ckpts for m in modes if (c, m) not in done_cm)
    want = {(c, m, p["pair_id"]) for c, m in done_cm for p in pairs}
    gaps = sorted(want - set(rows))
    log(f"{len(pairs)} pairs, {len(TARGETS)} targets, {len(ckpts)} checkpoints, modes {modes}: "
        f"{len(rows)} outputs, {len(gaps)} missing; {len(not_converted)} (checkpoint, mode) not converted")
    for g in gaps[:10]:
        print("  missing:", g)

    # ---- real clips: bank, sources, references
    real = {}
    src_inputs = sorted({r["src_input"] for r in rows.values()})
    for k in {c for v in BANK.values() for c in v} | set(src_inputs) | {r["path"] for r in refs}:
        real[k] = (str(resolve(k)), sha256_file(resolve(k)))
    embedder = Embedder(encoders, args.device)
    E_real, F0_real, n_e, n_f = update_cache(lambda e: out / "emb" / e / "real.npz", out / "f0" / "real.npz", real,
                                            embedder, encoders, src_inputs, args.f0_workers)
    log(f"real clips: {len(real)} ({n_e} embedded, {n_f} F0 tracked now)")

    # ---- calibration on the banks
    calib, CMs, floors = {}, {}, {}
    expect = read_json(args.expect_calibration) if args.expect_calibration else None
    for e in encoders:
        cal, floor_g, _, CM = ec.calibrate(E_real[e], BANK, G, K, ec.SPLITS, ec.SEED)
        calib[e], CMs[e], floors[e] = cal, CM, floor_g
        log(f"{ec.ENC_NAME[e]}: ceiling {cal['ceiling']:.4f} | floor {cal['floor']:.4f} | d' {cal['dprime']:.2f} | "
            f"AUC {cal['auc']:.3f} | EER {100 * cal['eer']:.1f}% | gender floors {cal['floor_by_gender']}")
        if expect and e in expect:
            x = expect[e]
            log(f"   FreeSVC evaluation: ceiling {x['ceiling']:.4f} | floor {x['floor']:.4f} -> "
                f"diff {cal['ceiling'] - x['ceiling']:+.4f} / {cal['floor'] - x['floor']:+.4f}")
    bank_sha = {k: real[k][1] for v in BANK.values() for k in v}
    write_json_atomic(out / "calibration.json", dict(
        corpus=args.corpus, encoders={e: dict(ec.ENC_HUB[e], name=ec.ENC_NAME[e]) for e in encoders},
        calibration=calib, K=K, splits=ec.SPLITS, seed=ec.SEED, bank_sha256=bank_sha,
        hub_weights_sha256=ec.hub_weights_sha256(), torch_hub=args.torch_hub or "online"))
    np.savez(out / "centroids.npz", **{f"{e}/singers": np.array(sorted(CMs[e])) for e in encoders},
             **{f"{e}/centroids": np.stack([CMs[e][s] for s in sorted(CMs[e])]) for e in encoders})

    # ---- outputs, checkpoint by checkpoint
    by_pair = {p["pair_id"]: p for p in pairs}
    table = []
    for c in ckpts:
        t0 = time.time()
        items = {f"{m}|{pid}": (str(r["_path"]), r["sha256"]) for (cc, m, pid), r in rows.items() if cc == c}
        E_out, F0_out, n_e, n_f = update_cache(lambda e: out / "emb" / e / f"{c}.npz", out / "f0" / f"{c}.npz", items,
                                              embedder, encoders, sorted(items), args.f0_workers)
        run, step = checkpoint_info(c)
        shift_err = []
        for (cc, m, pid), r in sorted(rows.items()):
            if cc != c:
                continue
            p = by_pair[pid]
            s, t, key = p["src_singer"], p["tgt_singer"], int(r["key"])
            k = f"{m}|{pid}"
            pr = probe(r["_path"])
            src_f0 = F0_real[r["src_input"]]
            src_dur = len(src_f0) * ec.HOP_MS / 1000
            row = dict(corpus=args.corpus, checkpoint=c, run=run, step=step, ref_mode=m, split=p["split"], pair_id=pid,
                       source_singer=s, target_singer=t, condition=f"{G[s]}->{G[t]}", key=key, src_input=r["src_input"],
                       wav_sha256=r["sha256"],
                       dur_ratio=round(pr["dur"] / src_dur, 4) if src_dur else float("nan"),
                       rms_db=round(pr["rms_db"], 2), peak=r.get("peak"), clipped=r.get("clipped"))
            for e in encoders:
                v = E_out[e].get(k)
                if v is None:
                    row.update({f"{n}_{e}": float("nan") for n in ("secs_raw", "leak_raw", "secs", "leak", "leak_gm", "idg")})
                    continue
                cal, CM = calib[e], CMs[e]
                ce, fl = cal["ceiling"], cal["floor"]
                fg = floors[e].get((G[s], G[t]))
                tgt, src = float(v @ CM[t]), float(v @ CM[s])
                same_g = [x for x in TARGETS if G[x] == G[t]]
                top = max(same_g, key=lambda x: float(v @ CM[x]))
                row.update({f"secs_raw_{e}": tgt, f"leak_raw_{e}": src, f"secs_{e}": (tgt - fl) / (ce - fl),
                            f"leak_{e}": (src - fl) / (ce - fl),
                            f"leak_gm_{e}": (src - fg) / (ce - fg) if fg is not None else float("nan"),
                            f"idg_{e}": float(top == t) if len(same_g) > 1 else float("nan")})
            fo, fs = F0_out.get(k, np.zeros(0, np.float32)), src_f0
            row.update(ec.f0_metrics(fs, fo, float(key)))
            mo, ms = ec.med_f0(fo), ec.med_f0(fs)
            row.update(f0_med_out=mo, f0_med_src=ms)
            if np.isfinite(mo) and np.isfinite(ms):
                shift_err.append(12 * math.log2(mo / ms) - key)
            table.append(row)
        flags = Counter()
        for r in table:
            if r["checkpoint"] == c:
                flags["silent"] += r["rms_db"] < GUARD_SILENT_DB
                flags["duration"] += not (GUARD_DUR_RATIO[0] <= r["dur_ratio"] <= GUARD_DUR_RATIO[1])
        log(f"[{c}] {len(items)} outputs ({n_e} embedded, {n_f} F0 now, {time.time() - t0:.0f} s); "
            f"measured - applied key: median {np.median(shift_err):+.2f} st, |.| > 2 st on "
            f"{100 * np.mean(np.abs(shift_err) > 2):.0f}% | flags {dict(flags)}")

    cols = list(dict.fromkeys(k for r in table for k in r))
    write_tsv(out / "per_pair.tsv", [{k: r.get(k, "") for k in cols} for r in table], cols)
    write_json_atomic(out / "meta.json", dict(
        corpus=args.corpus, splits=args.splits, ref_modes=modes, encoders=encoders, checkpoints=ckpts,
        splits_versions=sorted(versions - {None}),
        n_rows=len(table), missing_outputs=[list(g) for g in gaps], not_converted=[list(x) for x in not_converted], eval_pairs_meta=ev_meta,
        f0=dict(tracker="pyworld dio + stonemask", sr=ec.SR, hop_ms=ec.HOP_MS, f0_range=[65.0, 1100.0]),
        guard=dict(dur_ratio=GUARD_DUR_RATIO, silent_db=GUARD_SILENT_DB), env=env_info(), git=git_info()))
    log(f"wrote {len(table)} rows to {out / 'per_pair.tsv'}")


if __name__ == "__main__":
    main()
