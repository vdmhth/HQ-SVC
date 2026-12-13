"""Build the PopBuTFy evaluation set for inference (CPU, run once; GUIDELINES 9.1).

Input: the pair list of the FreeSVC study (``scaling/splits/pairs_infer.txt``: 380
``report`` pairs = 20 singers x 19 targets, 16 ``monitor`` pairs), its ``inference_pack``
(the source clips and one reference clip per target singer, renamed), the PopBuTFy audio
and the audio listing.

1. Every pack file (sources, ``refs/<singer>.wav``) is matched back to its PopBuTFy clip
   (duration filter, then normalized cross-correlation at 16 kHz). The match is recorded so
   that evaluation can keep these clips out of the singer centroids.
2. Reference banks of the FreeSVC evaluation (``eval_common.build_banks``, unchanged): the
   clips of the target and source centroids and of the calibration, per report singer.
3. ``ref20``: 20 PopBuTFy clips per target singer, chosen by a salted hash, spread over
   the singer's songs (round robin; songs outside the singer's bank first), 2.5-15 s,
   voiced >= 30 %. Never a bank clip (a reference must not be part of the centroid it is
   scored against), a dev clip of the training runs or one of the singer's pack clips.
4. Eq. 6 transpose per pair and reference mode, from WORLD (DIO + StoneMask, 16 kHz)
   median F0: k = clip(round(12 log2(F0_ref / F0_src)), -12, 12). ``ref1`` uses the old
   reference clip (the FreeSVC protocol), ``ref20`` the voiced frames of the 20 clips.

    python -m scaling.eval_pairs --pack .../inference_pack --pb_root .../popbutfy/data \
        --out /kaggle/working/eval_pairs

Output: ``pairs_popbutfy.tsv``, ``refs_popbutfy.tsv``, ``bank_popbutfy.tsv`` (+ ``reference_bank.tsv``
as in the FreeSVC evaluation), ``clips_popbutfy.tsv`` (every pack and reference clip with its
match and F0 statistics) and ``meta.json``.
"""
import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scaling.eval_common import BANK_MAX_CLIPS, BANK_MIN_SEC, NCC_SAME, SEED, build_banks
from scaling.common import (SALT, SPLITS_DIR, env_info, read_tsv, sha256_bytes, sha256_file,
                            write_json_atomic, write_tsv)

CORPUS = "popbutfy"
MATCH_SR = 16000
WORLD = dict(sr=16000, frame_period=5.0, f0_floor=71.0, f0_ceil=800.0)   # pyworld defaults
REF_DUR = (2.5, 15.0)
REF_MIN_VOICED = 0.3
MATCH_MIN_SCORE = 0.9
SINGER_RE = re.compile(r"^((?:Fem|M)ale\d+)_singing_(.+)_(Amateur|Professional)/")


def h(*parts):
    return sha256_bytes("|".join((SALT,) + tuple(str(p) for p in parts)).encode())


def singer_key(name):                       # "female10" (pairs file) -> "Female10" (PopBuTFy)
    m = re.fullmatch(r"(female|male)(\d+)", name.lower())
    assert m, name
    return m.group(1).capitalize() + m.group(2)


def gender_of(name):
    return "F" if name.lower().startswith("female") else "M"


def load16(path):
    import librosa
    x, _ = librosa.load(str(path), sr=MATCH_SR, mono=True)
    return x.astype(np.float64)


def world_f0(x):
    import pyworld
    f0, t = pyworld.dio(x, WORLD["sr"], f0_floor=WORLD["f0_floor"], f0_ceil=WORLD["f0_ceil"],
                        frame_period=WORLD["frame_period"])
    return pyworld.stonemask(x, f0, t, WORLD["sr"])


def f0_stats(f0):
    v = f0[f0 > 0]
    return dict(f0_median=float(np.median(v)) if len(v) else float("nan"),
                voiced=float(len(v) / max(1, len(f0))), n_voiced=int(len(v)))


def xcorr_score(a, b):
    """Max normalized cross-correlation of the shorter signal slid along the longer one."""
    if len(a) > len(b):
        a, b = b, a
    n = len(a)
    if n < MATCH_SR // 4 or np.sqrt(np.sum(a * a)) == 0:
        return 0.0
    size = 1 << int(math.ceil(math.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)[: len(b) - n + 1]
    e = np.concatenate([[0.0], np.cumsum(b * b)])
    win = np.sqrt(np.maximum(e[n:] - e[:-n], 1e-12))
    return float(np.max(c / (win * np.sqrt(np.sum(a * a)))))


class Corpus:
    def __init__(self, listing, pb_root, dev_relpaths):
        self.root = Path(pb_root)
        self.by_singer = defaultdict(list)
        for r in read_tsv(listing):
            if r["root"] != "pb":
                continue
            m = SINGER_RE.match(r["relpath"])
            if not m:
                continue
            self.by_singer[m.group(1)].append(dict(relpath=r["relpath"], song=m.group(2), version=m.group(3),
                                                   duration=float(r["duration"]),
                                                   dev=r["relpath"] in dev_relpaths))
        self.cache = {}

    def audio(self, relpath):
        if relpath not in self.cache:
            self.cache[relpath] = load16(self.root / relpath)
        return self.cache[relpath]

    def match(self, x, singer, song=None):
        """Best PopBuTFy clip of ``singer`` for the audio x (16 kHz)."""
        pool = self.by_singer[singer]
        if song is not None:
            same = [c for c in pool if c["song"].lower() == song.lower()]
            pool = same or pool
        dur = len(x) / MATCH_SR
        tries = [[c for c in pool if abs(c["duration"] - dur) <= 0.1],      # same clip, re-encoded
                 [c for c in pool if c["duration"] >= dur - 0.1]]           # pack clip cut from a longer one
        best = (0.0, None)
        for cands in tries:
            for c in cands:
                s = xcorr_score(x, self.audio(c["relpath"]))
                if s > best[0]:
                    best = (s, c)
            if best[0] >= MATCH_MIN_SCORE:
                break
        return best


def pick_ref20(corpus, singer, exclude, bank_songs, n, f0_of):
    clips = [c for c in corpus.by_singer[singer]
             if not c["dev"] and c["relpath"] not in exclude and REF_DUR[0] <= c["duration"] <= REF_DUR[1]]
    songs = defaultdict(list)
    for c in clips:
        songs[c["song"].lower()].append(c)
    picked, rejected = [], []
    for tier in (False, True):                  # songs outside the bank first, then the bank's songs
        order = sorted((s for s in songs if (s in bank_songs) == tier), key=lambda s: h("ref20-song", singer, s))
        queues = [sorted(songs[s], key=lambda c: h("ref20-clip", c["relpath"])) for s in order]
        while len(picked) < n and any(queues):
            for q in queues:
                if not q or len(picked) >= n:
                    continue
                c = q.pop(0)
                st = f0_of(c["relpath"])
                (picked if st["voiced"] >= REF_MIN_VOICED else rejected).append((c, st))
    assert len(picked) == n, f"{singer}: only {len(picked)} usable reference clips"
    return picked, rejected


def key_of(f_ref, f_src):
    return int(np.clip(round(12 * math.log2(f_ref / f_src)), -12, 12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(SPLITS_DIR / "pairs_infer.txt"))
    ap.add_argument("--pack", required=True, help="the inference_pack folder of the FreeSVC study")
    ap.add_argument("--pb_root", required=True, help="PopBuTFy audio root (relpaths of the listing)")
    ap.add_argument("--listing", default=str(SPLITS_DIR / "listings" / "audio_listing.tsv"))
    ap.add_argument("--clips", default=str(SPLITS_DIR / "clips.tsv"))
    ap.add_argument("--n_ref", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pyworld
    pack = Path(args.pack)
    dev = {r["relpath"] for r in read_tsv(args.clips) if r["group"] == "pb"}
    corpus = Corpus(args.listing, args.pb_root, dev)
    with open(args.pairs, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} pairs, {len(dev)} dev clips, {len(corpus.by_singer)} PopBuTFy singers", flush=True)

    def pack_rel(p):                         # "/kaggle/working/inference_pack/refs/x.wav" -> "refs/x.wav"
        return p.split("inference_pack/", 1)[1]

    f0_cache = {}

    def f0_pb(relpath):
        if relpath not in f0_cache:
            f0_cache[relpath] = world_f0(corpus.audio(relpath))
        return f0_stats(f0_cache[relpath])

    # ---- pack clips: match back to PopBuTFy, F0
    clip_rows = {}

    def pack_clip(rel, singer, song, role):
        if rel in clip_rows:
            return clip_rows[rel]
        x = load16(pack / rel)
        score, c = corpus.match(x, singer_key(singer), song)
        f0 = world_f0(x)
        r = dict(kind=f"pack_{role}", path=f"pack:{rel}", singer=singer, song=song or (c["song"] if c else ""),
                 pb_relpath=c["relpath"] if c and score >= MATCH_MIN_SCORE else "",
                 match_score=round(score, 4), duration=round(len(x) / MATCH_SR, 3),
                 sha256=sha256_file(pack / rel), **f0_stats(f0))
        r["_f0"] = f0
        print(f"[{role}] {rel}: {r['pb_relpath'] or 'NO MATCH'} (score {score:.3f})", flush=True)
        clip_rows[rel] = r
        return r

    for p in rows:
        pack_clip(pack_rel(p["source"]), p["source_singer"], p["source_song"], "source")
        pack_clip(pack_rel(p["target_ref"]), p["target_singer"], None, "ref1")

    # ---- reference banks of the FreeSVC evaluation (report singers; probes = report prompts and sources)
    report = [p for p in rows if p["split"] == "report"]
    probes = defaultdict(list)
    for p in report:
        probes[p["target_singer"]].append(("prompt", str(pack / pack_rel(p["target_ref"]))))
        probes[p["source_singer"]].append(("source", str(pack / pack_rel(p["source"]))))
    bank_abs, bank_csv, bank_k, bank_not_found = build_banks(
        args.pb_root, sorted({p["target_singer"] for p in report} | {p["source_singer"] for p in report}), probes)
    pb_root = Path(args.pb_root)
    bank = {x: [Path(f).relative_to(pb_root).as_posix() for f in fs] for x, fs in bank_abs.items()}
    song_by_rel = {c["relpath"]: c["song"].lower() for cs in corpus.by_singer.values() for c in cs}

    # ---- ref20 per target singer
    targets = sorted({p["target_singer"] for p in rows}, key=lambda s: (gender_of(s), int(re.sub(r"\D", "", s))))
    ref_rows, ref20_f0 = [], {}
    for t in targets:
        T = singer_key(t)
        exclude = {r["pb_relpath"] for r in clip_rows.values() if r["singer"] == t and r["pb_relpath"]}
        exclude |= set(bank.get(t, []))
        bank_songs = {song_by_rel[r] for r in bank.get(t, []) if r in song_by_rel}
        picked, rejected = pick_ref20(corpus, T, exclude, bank_songs, args.n_ref, f0_pb)
        ref20_f0[t] = np.concatenate([f0_cache[c["relpath"]] for c, _ in picked])
        old = next(r for r in clip_rows.values() if r["singer"] == t and r["kind"] == "pack_ref1")
        ref_rows.append(dict(target_singer=t, ref_mode="ref1", rank=0, path=old["path"], pb_relpath=old["pb_relpath"],
                             song=old["song"], duration=old["duration"], f0_median=round(old["f0_median"], 2),
                             voiced=round(old["voiced"], 3)))
        for i, (c, st) in enumerate(picked):
            ref_rows.append(dict(target_singer=t, ref_mode="ref20", rank=i, path=f"pb:{c['relpath']}",
                                 pb_relpath=c["relpath"], song=c["song"], duration=c["duration"],
                                 f0_median=round(st["f0_median"], 2), voiced=round(st["voiced"], 3)))
            clip_rows[c["relpath"]] = dict(kind="ref20", path=f"pb:{c['relpath']}", singer=t, song=c["song"],
                                           pb_relpath=c["relpath"], match_score="", duration=c["duration"],
                                           sha256=sha256_file(corpus.root / c["relpath"]), **st)
        n_songs = len({c["song"].lower() for c, _ in picked})
        shared = sum(c["song"].lower() in bank_songs for c, _ in picked)
        print(f"[ref20] {t}: {len(picked)} clips from {n_songs} songs ({shared} from songs of its bank), "
              f"{len(rejected)} rejected (voiced < {REF_MIN_VOICED}), {len(exclude)} excluded", flush=True)

    # ---- pairs with keys
    pair_rows = []
    for p in rows:
        src = clip_rows[pack_rel(p["source"])]
        ref1 = clip_rows[pack_rel(p["target_ref"])]
        stem = Path(p["source"]).stem
        f_src, f_r1 = src["f0_median"], ref1["f0_median"]
        f_r20 = f0_stats(ref20_f0[p["target_singer"]])["f0_median"]
        assert p["source_singer"] != p["target_singer"]
        assert gender_of(p["source_singer"]) + "-" + gender_of(p["target_singer"]) == p["direction"]
        pair_rows.append(dict(
            pair_id=f"{CORPUS}/{p['split']}/{stem}__{p['target_singer']}", corpus=CORPUS, split=p["split"],
            src_path=src["path"], src_singer=p["source_singer"], src_gender=gender_of(p["source_singer"]),
            src_song=p["source_song"], src_pb_relpath=src["pb_relpath"],
            tgt_singer=p["target_singer"], tgt_gender=gender_of(p["target_singer"]), direction=p["direction"],
            cross_gender=p["cross_gender"], ref1_path=ref1["path"],
            f0_src=round(f_src, 2), f0_ref1=round(f_r1, 2), f0_ref20=round(f_r20, 2),
            key_ref1=key_of(f_r1, f_src), key_ref20=key_of(f_r20, f_src)))
    ids = [r["pair_id"] for r in pair_rows]
    assert len(ids) == len(set(ids)), "pair ids are not unique"

    # ---- disjointness checks
    for t in targets:
        r20 = {r["pb_relpath"] for r in ref_rows if r["target_singer"] == t and r["ref_mode"] == "ref20"}
        own = {r["pb_relpath"] for r in clip_rows.values() if r["singer"] == t and r["kind"].startswith("pack_")}
        assert not (r20 & own) and not (r20 & dev) and not (r20 & set(bank.get(t, []))), t

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / f"pairs_{CORPUS}.tsv", pair_rows, list(pair_rows[0]))
    write_tsv(out / f"refs_{CORPUS}.tsv", ref_rows, list(ref_rows[0]))
    write_tsv(out / f"bank_{CORPUS}.tsv", [dict(singer=x, rank=i, pb_relpath=r, song=song_by_rel.get(r, ""))
                                           for x in sorted(bank) for i, r in enumerate(bank[x])],
              ["singer", "rank", "pb_relpath", "song"])
    write_tsv(out / "reference_bank.tsv", bank_csv, list(bank_csv[0]))
    crow = [{k: v for k, v in r.items() if k != "_f0"} for r in clip_rows.values()]
    cols = ["kind", "path", "singer", "song", "pb_relpath", "match_score", "duration", "sha256",
            "f0_median", "voiced", "n_voiced"]
    write_tsv(out / f"clips_{CORPUS}.tsv", [{k: r.get(k, "") for k in cols} for r in crow], cols)
    unmatched = sorted(r["path"] for r in crow if r["kind"].startswith("pack_") and not r["pb_relpath"])
    keys = defaultdict(int)
    for r in pair_rows:
        keys[(r["key_ref1"], r["key_ref20"])] += 1
    meta = dict(corpus=CORPUS, pairs_file=Path(args.pairs).name, pairs_sha256=sha256_file(args.pairs),
                n_pairs={s: sum(r["split"] == s for r in pair_rows) for s in sorted({r["split"] for r in pair_rows})},
                n_targets=len(targets), n_ref=args.n_ref, ref_duration=REF_DUR, ref_min_voiced=REF_MIN_VOICED,
                world=WORLD, pyworld=pyworld.__version__, match=dict(sr=MATCH_SR, min_score=MATCH_MIN_SCORE),
                unmatched_pack_clips=unmatched, salt=SALT, env=env_info(),
                bank=dict(k=bank_k, max_clips=BANK_MAX_CLIPS, min_sec=BANK_MIN_SEC, ncc_same=NCC_SAME, seed=SEED,
                          sizes={x: len(v) for x, v in bank.items()}, probes_without_song=[list(map(str, t)) for t in bank_not_found]),
                ref20_from_bank_songs={t: sum(r["ref_mode"] == "ref20" and r["target_singer"] == t
                                              and r["song"].lower() in {song_by_rel.get(b) for b in bank.get(t, [])}
                                              for r in ref_rows) for t in targets},
                key_ref1_eq_key_ref20=sum(v for (a, b), v in keys.items() if a == b))
    write_json_atomic(out / "meta.json", meta)
    print(f"wrote {len(pair_rows)} pairs, {len(ref_rows)} reference rows to {out}; "
          f"unmatched pack clips: {len(unmatched)}; key ref1 == key ref20 in {meta['key_ref1_eq_key_ref20']} pairs",
          flush=True)


if __name__ == "__main__":
    main()
