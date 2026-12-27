"""Evaluation protocol of the FreeSVC scaling study, ported unchanged (GUIDELINES 9.1).

Source: the notebook ``objective-metrics-scaling`` (MultiSinger-EN scaling of FreeSVC,
"scored with the Vietnamese protocol"). Functions keep their names, constants and
arithmetic so that HQ-SVC and FreeSVC are scored identically:

* reference banks: other PopBuTFy recordings of every report singer; a song is excluded
  when one of its clips contains that singer's prompt or source segment (normalized
  cross-correlation at 8 kHz); professional takes first, round robin over songs, <= 20 clips;
* calibration: K = 12-clip centroids over 20 random splits -> ceiling, floor, gender-matched
  floors; the mean centroid scores any clip outside the centroids;
* speaker encoders: ReDimNet-b6 (vox2, ft_lm) and ReDimNet2-b6 (lm), unit embeddings of 16 kHz audio;
* F0: WORLD dio + stonemask, 16 kHz, 10 ms, 65-1100 Hz; metrics on frames voiced in both;
* statistics over target singers: cluster bootstrap CI, sign-flip test, Holm.
"""
import collections
import hashlib
import math
import random
import re
from pathlib import Path

import numpy as np

try:                                    # pyworld 0.3.5 reads its version through pkg_resources, which new setuptools dropped
    import pkg_resources  # noqa: F401
except ImportError:
    import importlib.metadata
    import sys
    import types
    sys.modules["pkg_resources"] = types.SimpleNamespace(
        get_distribution=lambda name: types.SimpleNamespace(version=importlib.metadata.version(name)))

SR, HOP_MS = 16000, 10.0
SPK_ENCODERS = ["redimnet", "redimnet2"]          # WavLM-SV was not admitted (paper Table 4)
ENC_NAME = {"redimnet": "ReDimNet-b6", "redimnet2": "ReDimNet2-b6", "wavlm": "WavLM-SV"}
ENC_HUB = {"redimnet": dict(repo="IDRnD/ReDimNet", entry="ReDimNet", kwargs=dict(model_name="b6", train_type="ft_lm",
                                                                               dataset="vox2")),
           "redimnet2": dict(repo="PalabraAI/redimnet2", entry="redimnet2", kwargs=dict(model_name="b6", train_type="lm",
                                                                                      pretrained=True))}
CENTROID_K, SPLITS = 12, 20
BANK_MAX_CLIPS, BANK_MIN_SEC = 20, 3.0
NCC_SAME = 0.9
N_BOOT, SEED = 2000, 2026
AUDIO_EXT = {".wav", ".mp3", ".flac"}


# ----------------------------------------------------------------------------- audio
def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def load16(p):
    import librosa
    return librosa.load(str(p), sr=SR, mono=True)[0].astype(np.float32)


def load8(p):
    import librosa
    return librosa.load(str(p), sr=8000, mono=True)[0]


def duration(p):
    import soundfile as sf
    try:
        return sf.info(str(p)).duration
    except Exception:
        return 0.0


def content_key(p):
    """Size + hash of head and tail: identifies copies of one file stored under different paths."""
    st = Path(p).stat()
    with open(p, "rb") as f:
        head = f.read(1 << 16)
        f.seek(max(0, st.st_size - (1 << 16)))
        tail = f.read()
    return (st.st_size, hashlib.md5(head + tail).hexdigest())


def gender(name):
    n = str(name).lower()
    return "F" if n.startswith("female") else "M" if n.startswith("male") else "?"


# ----------------------------------------------------------------------------- reference banks
def ncc(a, b):
    import scipy.signal as ss_
    if len(a) > len(b):
        a, b = b, a
    n = min(len(a), 8000 * 3)
    s0 = (len(a) - n) // 2
    c = a[s0:s0 + n] - a[s0:s0 + n].mean()
    if len(c) < 800:
        return 0.0
    num = ss_.fftconvolve(b, c[::-1], "valid")
    s1 = ss_.fftconvolve(b, np.ones(len(c)), "valid")
    s2 = ss_.fftconvolve(b * b, np.ones(len(c)), "valid")
    return float(np.max(np.abs(num) / (np.sqrt(np.maximum(s2 - s1 ** 2 / len(c), 1e-12)) * np.linalg.norm(c))))


def song_of(folder):
    return re.sub(r"_(amateur|professional)$", "", folder, flags=re.I).lower()


def build_banks(popbutfy_root, singers, probes, log=print):
    """singers: names ("female10"); probes: singer -> [(kind, path)] (prompt / source clips).

    Returns (bank: singer -> [absolute paths], rows for reference_bank.csv, K)."""
    G = {x: gender(x) for x in singers}
    singers = sorted(singers, key=lambda x: (G[x], x))
    PROBES = collections.defaultdict(dict)
    for x, lst in probes.items():
        for kind, p in lst:
            PROBES[x].setdefault(content_key(p), (kind, str(p)))
    root = Path(popbutfy_root)
    assert root.is_dir(), f"{root} not found"
    dirs = [d for d in root.iterdir() if d.is_dir() and d.name.isascii()]
    BANK, FMAX, brows, not_found = {}, {}, [], []
    for x in singers:
        mine = [d for d in dirs if d.name.lower().startswith(x.lower() + "_")]
        files = [(f, duration(f)) for d in mine for f in sorted(d.rglob("*")) if f.suffix.lower() in AUDIO_EXT]
        w8 = {f: load8(f) for f, _ in files}
        excl = collections.defaultdict(set)
        for kind, q in PROBES[x].values():
            q8 = load8(q)
            sc = {f: ncc(q8, w8[f]) for f, _ in files}
            hit = {song_of(f.parent.name) for f, r in sc.items() if r > NCC_SAME}
            if not hit and sc:
                best = max(sc, key=sc.get)
                if sc[best] > 0.6:
                    hit = {song_of(best.parent.name)}
            if not hit:
                not_found.append((x, kind, q))
            for h in hit:
                excl[h].add(kind)
            for f, r in sc.items():
                FMAX[str(f)] = max(FMAX.get(str(f), 0.0), r)
        ok = [(f, dur) for f, dur in files if dur >= BANK_MIN_SEC and FMAX.get(str(f), 0) <= NCC_SAME]
        pro = [f for f, _ in ok if "professional" in f.parent.name.lower() and song_of(f.parent.name) not in excl]
        ama = [f for f, _ in ok if "professional" not in f.parent.name.lower() and song_of(f.parent.name) not in excl]
        cand, note = pro, ""
        if len(cand) < CENTROID_K + 1 and ama:
            cand = pro + ama
            note = f"{len(pro)} professional clips -> amateur takes added"
        if not cand:
            cand = [f for f, _ in ok]
            note = "no other song -> clips of the excluded song(s) that do not contain the prompt/source"
        by_song = {}
        for f in sorted(cand):
            by_song.setdefault(song_of(f.parent.name), []).append(f)
        rng_ = random.Random(f"{SEED}-{x}")
        qs = [rng_.sample(v, len(v)) for _, v in sorted(by_song.items())]
        rng_.shuffle(qs)
        pick = []
        while qs and len(pick) < BANK_MAX_CLIPS:          # round-robin over songs
            for q in list(qs):
                if len(pick) < BANK_MAX_CLIPS:
                    pick.append(q.pop())
                if not q:
                    qs.remove(q)
        BANK[x] = [str(f) for f in pick]
        brows.append(dict(singer=x, gender=G[x], files=len(files), songs=len({song_of(f.parent.name) for f, _ in files}),
                          excluded=";".join(f"{k}({'+'.join(sorted(v))})" for k, v in sorted(excl.items())) or "(none found!)",
                          bank=len(pick), bank_songs=len(by_song), note=note))
        log(f"[bank] {x}: {len(pick)} clips from {len(by_song)} songs; excluded {brows[-1]['excluded']} {note}")
    K = min(CENTROID_K, min(len(v) for v in BANK.values()) - 1)
    assert K >= 2, "need at least 3 bank clips per singer"
    if not_found:
        log(f"!! probes without a matching song: {not_found}")
    return BANK, brows, K, not_found


# ----------------------------------------------------------------------------- speaker encoders
LOCAL_HUB = None      # set by use_local_hub(): a torch.hub cache made by 00_assets (offline)


def hub_weight_file(name):
    """File name the hub entry downloads into <hub>/checkpoints (both hubconfs: model-dataset-train_type.pt)."""
    kw = ENC_HUB[name]["kwargs"]
    return f"{kw['model_name']}-{kw.get('dataset', 'vox2')}-{kw['train_type']}.pt"


def hub_repo_dir(hub, name):
    owner, repo = ENC_HUB[name]["repo"].split("/")
    found = sorted(Path(hub).glob(f"{owner}_{repo}_*"))
    assert len(found) == 1, f"{hub}: expected one {owner}_{repo}_<branch> folder, found {[p.name for p in found]}"
    return found[0]


def use_local_hub(hub):
    """Load the encoders from a torch.hub cache (code + weights) without any download."""
    global LOCAL_HUB
    import torch
    hub = Path(hub)
    for name in ENC_HUB:
        hub_repo_dir(hub, name)
        w = hub / "checkpoints" / hub_weight_file(name)
        assert w.exists(), f"{w} missing: rerun 00_assets"
    torch.hub.set_dir(str(hub))
    LOCAL_HUB = hub


def make_encoder(name, dev):
    import os
    import torch
    if os.environ.get("HQSVC_EVAL_FAKE_ENCODER"):      # local smoke test only: deterministic stand-in
        W = np.random.default_rng({"redimnet": 1, "redimnet2": 2, "wavlm": 3}[name]).standard_normal((48, 257))

        def fake(x):
            x = np.pad(x, (0, max(0, 512 * 8 - len(x))))
            fr = x[: len(x) // 512 * 512].reshape(-1, 512)
            return unit(W @ np.log1p(np.abs(np.fft.rfft(fr, axis=1))).mean(0))
        return fake
    h = ENC_HUB[name]
    if LOCAL_HUB is not None:
        m = torch.hub.load(str(hub_repo_dir(LOCAL_HUB, name)), h["entry"], source="local", **h["kwargs"])
    else:
        m = torch.hub.load(h["repo"], h["entry"], trust_repo=True, **h["kwargs"])
    m = m.eval().to(dev)

    @torch.no_grad()
    def f(x):
        return unit(m(torch.from_numpy(x)[None].to(dev)).squeeze(0).float().cpu().numpy())
    return f


def hub_weights_sha256():
    """sha256 of every file in torch.hub's checkpoint cache (provenance of the encoder weights)."""
    import torch
    d = Path(torch.hub.get_dir()) / "checkpoints"
    out = {}
    for p in sorted(d.glob("*")) if d.exists() else []:
        if p.is_file():
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            out[p.name] = h.hexdigest()
    return out


# ----------------------------------------------------------------------------- F0
def f0_track(p):
    try:
        x = load16(p).astype(np.float64)
    except Exception:
        return np.zeros(0, np.float32)
    import pyworld
    f0, t = pyworld.dio(x, SR, f0_floor=65.0, f0_ceil=1100.0, frame_period=HOP_MS)
    return pyworld.stonemask(x, f0, t, SR).astype(np.float32)


def med_f0(f):
    v = f[f > 0]
    return float(np.median(v)) if len(v) > 20 else float("nan")


def f0_metrics(src_f0, out_f0, shift):
    """Output F0 against the source F0 transposed by `shift` semitones, on frames voiced in both."""
    keys = ("f0_rmse_cents", "f0_med_cents", "f0_mae_hz", "fpc", "gross_err")
    n = min(len(src_f0), len(out_f0))
    if not np.isfinite(shift) or n == 0:
        return {"vuv_err": np.nan, **{k: np.nan for k in keys}}
    s, o = src_f0[:n].astype(np.float64) * 2.0 ** (shift / 12.0), out_f0[:n].astype(np.float64)
    sv, ov = s > 0, o > 0
    both = sv & ov
    r = {"vuv_err": float(np.mean(sv != ov))}
    if both.sum() < 20:
        return {**r, **{k: np.nan for k in keys}}
    cents = 1200.0 * np.log2(o[both] / s[both])
    r.update(f0_rmse_cents=float(np.sqrt(np.mean(cents ** 2))), f0_med_cents=float(np.median(np.abs(cents))),
             f0_mae_hz=float(np.mean(np.abs(o[both] - s[both]))),
             fpc=float(np.corrcoef(np.log(s[both]), np.log(o[both]))[0, 1]),
             gross_err=float(np.mean(np.abs(cents) > 50.0)))
    return r


# ----------------------------------------------------------------------------- calibration
def split_centroids(E, clips, K, n_splits, seed):
    """n_splits random draws; in each, every singer's centroid is the mean of exactly K of its clips."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_splits):
        cent, mem = {}, {}
        for s, cs in clips.items():
            idx = rng.permutation(len(cs))[:K]
            cent[s] = unit(np.mean([E[cs[i]] for i in idx], 0))
            mem[s] = {cs[i] for i in idx}
        out.append((cent, mem))
    return out


def calibrate(E, clips, G, K, n_splits, seed):
    """Ceiling = held-out real clip vs its own singer's centroid; floor = vs other singers' centroids;
    gender-matched floors per (centroid gender, clip gender). Returns (calibration, floor_g, splits, mean
    centroid per singer). mean_split cos(x, c_split) = x . mean_split(c_split)."""
    clips = {s: [c for c in cs if c in E] for s, cs in clips.items()}
    splits = split_centroids(E, clips, K, n_splits, seed)
    names = sorted(clips)
    same, diff, diff_g = [], [], collections.defaultdict(list)
    for cent, mem in splits:
        C = np.stack([cent[s] for s in names])
        for j, s in enumerate(names):
            held = [c for c in clips[s] if c not in mem[s]]
            if not held:
                continue
            S = np.stack([E[c] for c in held]) @ C.T
            same.extend(S[:, j])
            for k, o in enumerate(names):
                if k != j:
                    diff.extend(S[:, k])
                    diff_g[(G.get(o), G.get(s))].extend(S[:, k])
    same, diff = np.array(same), np.array(diff)
    ce, fl = float(same.mean()), float(diff.mean())
    dp = (ce - fl) / np.sqrt(0.5 * (same.var() + diff.var()))
    ds, ss = np.sort(diff), np.sort(same)
    auc = float(np.searchsorted(ds, same, "left").sum() / (len(same) * len(diff)))
    thr = np.unique(np.r_[same, diff])
    far = 1 - np.searchsorted(ds, thr, "left") / len(diff)
    frr = np.searchsorted(ss, thr, "left") / len(same)
    i = int(np.argmin(np.abs(far - frr)))
    floor_g = {k: float(np.mean(v)) for k, v in diff_g.items() if k[0] in ("F", "M") and k[1] in ("F", "M")}
    cal = dict(ceiling=ce, floor=fl, dprime=float(dp), auc=auc, eer=float((far[i] + frr[i]) / 2), centroid_k=K,
               splits=n_splits, n_singers=len(names), n_same=int(len(same)), n_diff=int(len(diff)),
               floor_by_gender={f"{a}->{b}": v for (a, b), v in sorted(floor_g.items())})
    CM = {s: np.mean([cent[s] for cent, _ in splits], 0) for s in names}
    return cal, floor_g, splits, CM


# ----------------------------------------------------------------------------- statistics
def finite(v):
    return isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(v)


def clusters(values, groups):
    d = collections.defaultdict(list)
    for v, g in zip(values, groups):
        if finite(v):
            d[g].append(float(v))
    return d


def boot_ci(d, n=None, seed=None):
    s = list(d)
    if len(s) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(SEED if seed is None else seed)
    # same draws as the FreeSVC notebook (rng.choice of len(s) clusters, once per resample);
    # the resample mean from cluster sums and counts instead of a concatenated list (same value
    # up to float rounding, ~5x faster)
    idx = np.stack([rng.choice(len(s), len(s)) for _ in range(n or N_BOOT)])
    sums = np.array([float(np.sum(d[x])) for x in s])
    cnt = np.array([len(d[x]) for x in s])
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def signflip_p(d, n=10000):
    means = np.array([np.mean(v) for v in d.values()])
    if len(means) < 2:
        return float("nan")
    obs, rng = abs(means.mean()), np.random.default_rng(SEED)
    flips = rng.choice([-1, 1], size=(n, len(means)))
    return float((np.sum(np.abs((flips * means).mean(1)) >= obs - 1e-12) + 1) / (n + 1))


def holm(ps):
    out, run = [float("nan")] * len(ps), 0.0
    order = sorted((i for i in range(len(ps)) if finite(ps[i])), key=lambda i: ps[i])
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - rank) * ps[i]))
        out[i] = run
    return out
