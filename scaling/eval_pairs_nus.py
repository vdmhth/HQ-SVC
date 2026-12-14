"""Build the NUS-48E evaluation set (CPU, run once; GUIDELINES B5, 9.1).

NUS-48E: 12 singers (6 female, 6 male), each sings and reads 4 songs (``<SINGER>/sing/NN.wav``,
``<SINGER>/read/NN.wav``). It balances the target genders of PopBuTFy (16 F / 4 M) against
mostly male training data. There is no FreeSVC pack, so the set is built here, with the
same roles as the PopBuTFy set:

1. Gender of every singer from the median WORLD F0 of its *read* (spoken) files: below
   ``GENDER_HZ`` male, above female; exactly 6 + 6 is required (``--genders`` overrides).
2. Every sung file is cut into phrases at silences (RMS 35 dB under the file's 95th
   percentile for >= 0.3 s) and the phrases are joined into 3-10 s segments (no join over a
   silence > 1 s). Segments are written to ``nus_clips/`` (FLAC, 24-bit, native rate, mono)
   and referred to as ``ev:nus_clips/...`` (the eval_pairs output).
3. The 4 songs of a singer get roles by a salted hash: 1 source song, 2 bank songs (the
   singer's centroid for SECS / leakage: <= 20 clips >= 3 s, round robin over the 2 songs),
   1 reference song (``ref20``: 20 clips 2.5-15 s, voiced >= 30 %; then other non-bank
   segments of the bank songs, then of the source song, never a source segment or a bank clip).
4. Pairs: every ordered (source, target) of different singers, ``--per_pair`` source segments
   each, rotated over ``N_SRC`` segments of the source song (voiced >= 40 %; the rest of the
   song stays available to ``ref20``): 12 x 11 x 3 = 396 ``report`` pairs.
   Eq. 6 key from WORLD median F0, as for PopBuTFy. Only ``ref20`` (no FreeSVC reference clip).

    python -m scaling.eval_pairs_nus --nus_root .../nus-smc-corpus_48 --out /kaggle/working/eval_pairs_nus48e

Output: ``pairs_nus48e.tsv``, ``refs_nus48e.tsv``, ``bank_nus48e.tsv``, ``clips_nus48e.tsv``,
``singers_nus48e.tsv``, ``nus_clips/`` and ``meta.json``.
"""
import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from scaling.common import SALT, SPLITS_DIR, env_info, read_tsv, sha256_file, write_json_atomic, write_tsv
from scaling.eval_common import BANK_MAX_CLIPS, BANK_MIN_SEC, CENTROID_K
from scaling.eval_pairs import REF_DUR, REF_MIN_VOICED, WORLD, f0_stats, h, key_of, world_f0

CORPUS = "nus48e"
GENDER_HZ = 165.0
SEG_DUR = (3.0, 10.0)
SRC_MIN_VOICED = 0.4
N_SRC = 11                                         # source segments per singer (each serves ~3 targets)
SIL_DB, SIL_MIN_S, JOIN_MAX_GAP_S, PAD_S = 35.0, 0.3, 1.0, 0.1
HOP = 160                                          # 10 ms at 16 kHz


def load(path, sr=None):
    import librosa
    y, s = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float64), s


def phrases(y16):
    """Non-silent runs (in 10 ms frames) of a 16 kHz signal; silences shorter than SIL_MIN_S are bridged."""
    import librosa
    rms = librosa.feature.rms(y=y16, frame_length=400, hop_length=HOP, center=True)[0]
    db = 20 * np.log10(rms + 1e-9)
    loud = db >= np.percentile(db, 95) - SIL_DB
    runs, i, n = [], 0, len(loud)
    while i < n:
        if loud[i]:
            j = i
            while j < n and loud[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < SIL_MIN_S * 100:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged, db


def segments(y16):
    """[(start_s, end_s)]: phrases joined into SEG_DUR segments, long phrases split at energy minima."""
    ph, db = phrases(y16)
    lo, hi = int(SEG_DUR[0] * 100), int(SEG_DUR[1] * 100)
    split = []
    for a, b in ph:                                # phrases longer than the maximum: equal parts at minima
        k = int(np.ceil((b - a) / (0.8 * hi))) if b - a > hi else 1
        cuts = [a]
        for m in range(1, k):
            c = a + (b - a) * m // k
            w = db[max(cuts[-1] + lo, c - 100):min(b - lo, c + 100)]
            cuts.append(c if len(w) == 0 else max(cuts[-1] + lo, c - 100) + int(np.argmin(w)))
        cuts.append(b)
        split += [[cuts[m], cuts[m + 1]] for m in range(k)]
    out, cur = [], None
    for a, b in split:
        if cur and a - cur[1] <= JOIN_MAX_GAP_S * 100 and b - cur[0] <= hi:
            cur[1] = b
            continue
        if cur and cur[1] - cur[0] >= lo:
            out.append(cur)
        cur = [a, b]
    if cur and cur[1] - cur[0] >= lo:
        out.append(cur)
    n = len(y16) / 16000
    return [(max(0.0, a / 100 - PAD_S), min(n, b / 100 + PAD_S)) for a, b in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nus_root", required=True, help="folder with <SINGER>/sing and <SINGER>/read")
    ap.add_argument("--listing", default=str(SPLITS_DIR / "listings" / "audio_listing.tsv"),
                    help="audio listing (root 'nus'); the folder is scanned when the file is missing")
    ap.add_argument("--n_ref", type=int, default=20)
    ap.add_argument("--per_pair", type=int, default=3, help="source segments per (source, target)")
    ap.add_argument("--genders", default=None, help="override, e.g. ADIZ=F,JLEE=M,...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pyworld
    import soundfile as sf
    root, out = Path(args.nus_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.listing).exists():
        rels = sorted(r["relpath"] for r in read_tsv(args.listing) if r["root"] == "nus")
    else:
        rels = sorted(p.relative_to(root).as_posix() for p in root.glob("*/*/*.wav"))
    files = defaultdict(lambda: defaultdict(list))            # singer -> sing/read -> relpaths
    for r in rels:
        parts = r.split("/")
        if len(parts) == 3 and parts[1] in ("sing", "read"):
            files[parts[0]][parts[1]].append(r)
    singers = sorted(files)
    assert len(singers) == 12 and all(len(files[s]["sing"]) == 4 for s in singers), \
        {s: {k: len(v) for k, v in files[s].items()} for s in singers}
    print(f"{len(singers)} singers: {' '.join(singers)}", flush=True)

    # ---- gender from speech F0
    srow = {}
    for s in singers:
        f_read = np.concatenate([world_f0(load(root / r, 16000)[0]) for r in files[s]["read"]])
        srow[s] = dict(singer=s, f0_read_median=round(f0_stats(f_read)["f0_median"], 1))
        srow[s]["gender"] = "F" if srow[s]["f0_read_median"] > GENDER_HZ else "M"
    if args.genders:
        for kv in args.genders.split(","):
            k, v = kv.split("=")
            srow[k]["gender"] = v
    for s in singers:
        print(f"[gender] {s}: read F0 median {srow[s]['f0_read_median']:.0f} Hz -> {srow[s]['gender']}", flush=True)
    n_f = sum(r["gender"] == "F" for r in srow.values())
    assert n_f == 6, f"{n_f} female singers by the {GENDER_HZ} Hz threshold (expected 6): pass --genders"
    G = {s: srow[s]["gender"] for s in singers}

    # ---- segments of every sung file, with F0
    seg = defaultdict(list)                                   # singer -> [segment dict]
    audio = {}
    for s in singers:
        for r in sorted(files[s]["sing"]):
            y, sr0 = load(root / r)
            y16, _ = load(root / r, 16000)
            song = Path(r).stem
            audio[r] = (y, sr0)
            for i, (a, b) in enumerate(segments(y16)):
                f0 = world_f0(y16[int(a * 16000):int(b * 16000)])
                seg[s].append(dict(singer=s, song=song, idx=i, nus_relpath=r, start_s=round(a, 3), end_s=round(b, 3),
                                   duration=round(b - a, 3), _f0=f0, **f0_stats(f0)))
        songs = sorted({x["song"] for x in seg[s]})
        print(f"[segments] {s}: " + ", ".join(f"{g} {sum(x['song'] == g for x in seg[s])}" for g in songs), flush=True)

    # ---- roles of the songs
    role = {}
    for s in singers:
        order = sorted({Path(r).stem for r in files[s]["sing"]}, key=lambda g: h("nus-role", s, g))
        role[s] = dict(source=order[0], bank=order[1:3], ref=order[3])
        srow[s].update(source_song=order[0], bank_songs=" ".join(order[1:3]), ref_song=order[3],
                       f0_sing_median=round(f0_stats(np.concatenate([x["_f0"] for x in seg[s]]))["f0_median"], 1))

    written = {}

    def clip(x, kind):
        """Write the segment once; returns its path key."""
        key = f"ev:nus_clips/{x['singer']}/{x['song']}_{x['idx']:02d}.flac"
        if key not in written:
            y, sr0 = audio[x["nus_relpath"]]
            dst = out / key.split(":", 1)[1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.flac")
            sf.write(tmp, y[int(round(x["start_s"] * sr0)):int(round(x["end_s"] * sr0))], sr0,
                     subtype="PCM_24", format="FLAC")
            os.replace(tmp, dst)
            written[key] = dict({k: v for k, v in x.items() if k != "_f0"}, kind=kind, path=key, sr=sr0,
                                sha256=sha256_file(dst))
        elif kind not in written[key]["kind"].split("+"):
            written[key]["kind"] += "+" + kind
        return key

    # ---- banks: round robin over the 2 bank songs, >= BANK_MIN_SEC
    bank, bank_rows = {}, []
    for s in singers:
        qs = [sorted((x for x in seg[s] if x["song"] == g and x["duration"] >= BANK_MIN_SEC),
                     key=lambda x: h("nus-bank", s, x["song"], x["idx"])) for g in role[s]["bank"]]
        pick = []
        while any(qs) and len(pick) < BANK_MAX_CLIPS:
            for q in qs:
                if q and len(pick) < BANK_MAX_CLIPS:
                    pick.append(q.pop(0))
        bank[s] = pick
        for i, x in enumerate(pick):
            bank_rows.append(dict(singer=s, rank=i, path=clip(x, "bank"), song=x["song"], pb_relpath=""))
    K = min(CENTROID_K, min(len(v) for v in bank.values()) - 1)
    assert K >= 2, {s: len(v) for s, v in bank.items()}

    # ---- sources
    sources = {s: sorted((x for x in seg[s] if x["song"] == role[s]["source"] and x["voiced"] >= SRC_MIN_VOICED),
                         key=lambda x: h("nus-source", s, x["idx"]))[:N_SRC] for s in singers}
    for s in singers:
        assert len(sources[s]) >= args.per_pair, f"{s}: {len(sources[s])} usable source segments"

    # ---- ref20: reference song, then bank songs (not bank clips), then the source song (not sources)
    ref_rows, ref20_f0 = [], {}
    for t in singers:
        used = {(x["song"], x["idx"]) for x in bank[t] + sources[t]}
        tiers = [[role[t]["ref"]], role[t]["bank"], [role[t]["source"]]]
        picked = []
        for songs in tiers:
            qs = [sorted((x for x in seg[t] if x["song"] == g and (g, x["idx"]) not in used
                          and REF_DUR[0] <= x["duration"] <= REF_DUR[1] and x["voiced"] >= REF_MIN_VOICED),
                         key=lambda x: h("nus-ref20", t, x["song"], x["idx"])) for g in songs]
            while any(qs) and len(picked) < args.n_ref:
                for q in qs:
                    if q and len(picked) < args.n_ref:
                        picked.append(q.pop(0))
        assert len(picked) == args.n_ref, f"{t}: only {len(picked)} reference clips"
        ref20_f0[t] = np.concatenate([x["_f0"] for x in picked])
        for i, x in enumerate(picked):
            ref_rows.append(dict(target_singer=t, ref_mode="ref20", rank=i, path=clip(x, "ref20"), pb_relpath="",
                                 song=x["song"], duration=x["duration"], f0_median=round(x["f0_median"], 2),
                                 voiced=round(x["voiced"], 3)))
        n_ref_song = sum(x["song"] == role[t]["ref"] for x in picked)
        print(f"[ref20] {t}: {n_ref_song} from the reference song, {args.n_ref - n_ref_song} from others", flush=True)

    # ---- pairs
    pair_rows = []
    for s in singers:
        tg = sorted((t for t in singers if t != s), key=lambda t: h("nus-target", s, t))
        for j, t in enumerate(tg):
            for i in range(args.per_pair):
                x = sources[s][(j * args.per_pair + i) % len(sources[s])]
                src = clip(x, "source")
                stem = f"{s}_{x['song']}_{x['idx']:02d}"
                f_src, f_r20 = x["f0_median"], f0_stats(ref20_f0[t])["f0_median"]
                pair_rows.append(dict(
                    pair_id=f"{CORPUS}/report/{stem}__{t}", corpus=CORPUS, split="report",
                    src_path=src, src_singer=s, src_gender=G[s], src_song=x["song"], src_pb_relpath="",
                    tgt_singer=t, tgt_gender=G[t], direction=f"{G[s]}-{G[t]}", cross_gender=G[s] != G[t],
                    ref1_path="", f0_src=round(f_src, 2), f0_ref1="", f0_ref20=round(f_r20, 2),
                    key_ref1="", key_ref20=key_of(f_r20, f_src)))
    ids = [r["pair_id"] for r in pair_rows]
    assert len(ids) == len(set(ids)), "pair ids are not unique"

    # ---- disjointness: a reference or a source is never a bank clip; a reference is never a source
    for t in singers:
        b = {r["path"] for r in bank_rows if r["singer"] == t}
        r20 = {r["path"] for r in ref_rows if r["target_singer"] == t}
        src = {r["src_path"] for r in pair_rows if r["src_singer"] == t}
        assert not (b & r20) and not (b & src) and not (r20 & src), t

    write_tsv(out / f"pairs_{CORPUS}.tsv", pair_rows, list(pair_rows[0]))
    write_tsv(out / f"refs_{CORPUS}.tsv", ref_rows, list(ref_rows[0]))
    write_tsv(out / f"bank_{CORPUS}.tsv", bank_rows, list(bank_rows[0]))
    cols = ["kind", "path", "singer", "song", "idx", "nus_relpath", "start_s", "end_s", "duration", "sr", "sha256",
            "f0_median", "voiced", "n_voiced"]
    write_tsv(out / f"clips_{CORPUS}.tsv", [{k: r.get(k, "") for k in cols} for r in written.values()], cols)
    scols = ["singer", "gender", "f0_read_median", "f0_sing_median", "source_song", "bank_songs", "ref_song"]
    write_tsv(out / f"singers_{CORPUS}.tsv", [srow[s] for s in singers], scols)
    keys = defaultdict(int)
    for r in pair_rows:
        keys[r["key_ref20"]] += 1
    meta = dict(corpus=CORPUS, n_pairs={"report": len(pair_rows)}, n_targets=len(singers), n_ref=args.n_ref,
                per_pair=args.per_pair, n_src=N_SRC, ref_modes=["ref20"], genders=G, gender_threshold_hz=GENDER_HZ,
                genders_overridden=bool(args.genders), segment=dict(dur=SEG_DUR, sil_db=SIL_DB, sil_min_s=SIL_MIN_S,
                                                                     join_max_gap_s=JOIN_MAX_GAP_S, pad_s=PAD_S),
                ref_duration=REF_DUR, ref_min_voiced=REF_MIN_VOICED, src_min_voiced=SRC_MIN_VOICED, world=WORLD,
                pyworld=pyworld.__version__, salt=SALT, env=env_info(), key_ref20_counts=dict(sorted(keys.items())),
                bank=dict(k=K, max_clips=BANK_MAX_CLIPS, min_sec=BANK_MIN_SEC, sizes={s: len(v) for s, v in bank.items()}),
                segments={s: len(v) for s, v in seg.items()}, clips_written=len(written))
    write_json_atomic(out / "meta.json", meta)
    print(f"wrote {len(pair_rows)} pairs, {len(ref_rows)} reference rows, {len(written)} clips to {out}; "
          f"bank K = {K}", flush=True)


if __name__ == "__main__":
    main()
