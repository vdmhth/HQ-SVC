"""Convert the evaluation pairs with every checkpoint (Kaggle GPU, resumable; GUIDELINES 9.1).

Inference follows the released app (``gradio_app.predict``) step by step:
``get_processed_file`` features (RMVPE F0 interpolated over unvoiced frames, FACodec
content and timbre, volume), target timbre = mean FACodec timbre of the reference clips,
source F0 x 2^(key/12), ``HQ_SVC(..., infer=True, infer_speedup=10, method='dpm-solver',
k_step=100)``, NSF-HiFiGAN at 44.1 kHz. Differences, all deliberate:
  * the key is the Eq. 6 transpose from ``eval_pairs`` (not the app's AUTO PITCH, and no
    ``pred_f0``), so every checkpoint converts with the same key;
  * the weights are loaded with strict key matching (``load_hq_svc`` uses strict=False);
  * the diffusion and vocoder noise is seeded per pair (same seed for every checkpoint and
    reference mode), so checkpoints differ only by their weights.

Reference modes: ``ref20`` (mean of 20 PopBuTFy clips of the target singer, main result),
``ref1`` (the single reference clip of the FreeSVC study).

Input audio (``--input_audio native``, default): the FreeSVC pack holds its clips resampled
for FreeSVC (24 kHz), which would feed HQ-SVC (44.1 kHz) audio without its top band. Every
pack clip was matched back to its PopBuTFy file by ``eval_pairs``; that original 44.1 kHz
file is used instead (match score >= 0.99). When the pack clip is the whole file (same
duration within 50 ms) the file is read as it is; when it was cut from a longer file (the
10 s reference clips), the same segment is cut from the original at its own rate (offset from
the cross-correlation peak, checked >= 0.99 at 16 kHz) and written to ``<out>/inputs/``.
The rows' ``src_input`` (what eval_metrics compares the output with) is the PopBuTFy file
for whole files and the pack clip for cut ones; ``src_audio`` is what was converted.
``--input_audio pack`` uses the pack files as they are.

    python -m scaling.infer --eval_dir .../eval_pairs --pack .../inference_pack \
        --pb_root .../popbutfy/data --ckpt_dir .../export --pretrain_dir .../pretrain \
        --out /kaggle/working/infer [--ckpts all|exported|release|N000_step0047506,...] \
        [--ref_modes ref20,ref1] [--splits report,monitor] [--resume_from DIR] [--deadline_unix T] \
        [--format flac|wav] [--max_gb 18] [--skip_from DIR ...]

Disk: Kaggle's /kaggle/working holds ~20 GB. ``--format flac`` (default) stores the same 16-bit
samples as the wav at about half the size. ``--max_gb`` stops the session cleanly (state "full")
before the output passes that size; the rest goes in a new session started with
``--skip_from <previous outputs>``: conversions present there are skipped (not copied) and the
timbre vectors are taken from there, so the outputs of all sessions are evaluated together.

Output ``<out>/``:
  wavs/<checkpoint>/<ref_mode>/<split>/<source>__<target>.flac  16-bit, 44.1 kHz (.wav with --format wav)
  rows/<checkpoint>.jsonl     one line per (ref_mode, pair): wav, sha256, key, seed, peak, ...
  targets.npz                 the timbre vector used for every (ref_mode, target singer)
  inputs/, inputs.json        segments cut from the originals (native input) and the mapping
  infer_meta.json, STATUS.json
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from scaling.common import (CONFIG_DIR, SALT, env_info, git_info, read_json, read_tsv, sha256_bytes,
                            sha256_file, write_json_atomic)

SR = 44100
INFER = dict(infer_speedup=10, method="dpm-solver", k_step=100)        # configs/hq_svc_infer.yaml
RELEASE_FILE = "250000_step_val_loss_0.50.pth"


def pair_seed(pair_id):
    return int(sha256_bytes(f"{SALT}|infer|{pair_id}".encode())[:8], 16)


def list_checkpoints(ckpt_dir, pretrain_dir, want):
    """{tag: (path, expected sha256, is_release)} for the requested checkpoints."""
    ck = {}
    if ckpt_dir:
        index = read_json(Path(ckpt_dir) / "index.json")
        for e in index["files"]:
            if e.get("kind", "checkpoint") == "checkpoint" and e["path"].endswith(".pth"):
                ck[Path(e["path"]).stem] = (Path(ckpt_dir) / e["path"], e["sha256"], False)
    manifest = Path(pretrain_dir).parent / "manifest.json"
    rel_sha = read_json(manifest)["hf"]["sha256"].get(RELEASE_FILE) if manifest.exists() else None
    ck["release"] = (Path(pretrain_dir) / RELEASE_FILE, rel_sha, True)
    if want == "all":
        return ck
    if want == "exported":                       # the export's checkpoints, without the release
        return {t: v for t, v in ck.items() if t != "release"}
    tags = [t for t in want.split(",") if t]
    bad = [t for t in tags if t not in ck]
    if bad:
        raise SystemExit(f"unknown checkpoints {bad}; available: {sorted(ck)}")
    return {t: ck[t] for t in tags}


def load_model(model_cfg, path, is_release, device):
    import torch
    from logger.utils import DotDict
    from utils.models.models_v2_beta import HQ_SVC
    from scaling.model import RELEASE_N_KEYS, RELEASE_UNUSED_PREFIXES
    model = HQ_SVC(model_cfg["hop_size"], DotDict({k: v for k, v in model_cfg.items() if k != "hop_size"}))
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if is_release:
        sd = {k: v for k, v in sd.items() if not k.startswith(RELEASE_UNUSED_PREFIXES)}
    assert len(sd) == RELEASE_N_KEYS, f"{path}: {len(sd)} tensors"
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def cut_original(pack_path, pb_path, out, rel):
    """Write the segment of the original file that the (resampled, cut) pack clip holds.

    The offset comes from the cross-correlation peak at the original's rate; the segment is
    checked against the pack clip at 16 kHz (normalized correlation >= 0.99)."""
    import librosa
    import soundfile as sf
    from scaling.eval_pairs import MATCH_SR, xcorr_score
    y, sr0 = librosa.load(pb_path, sr=None, mono=True)
    xp, srp = librosa.load(pack_path, sr=None, mono=True)
    x = librosa.resample(xp, orig_sr=srp, target_sr=sr0).astype(np.float64)
    y64 = y.astype(np.float64)
    n = len(x)
    assert n < len(y64), (pack_path, n, len(y64))
    size = 1 << int(np.ceil(np.log2(n + len(y64))))
    c = np.fft.irfft(np.fft.rfft(y64, size) * np.conj(np.fft.rfft(x, size)), size)[: len(y64) - n + 1]
    e = np.concatenate([[0.0], np.cumsum(y64 * y64)])
    c = c / np.sqrt(np.maximum(e[n:] - e[:-n], 1e-12))
    start = int(np.argmax(c))
    seg = y[start:start + n]
    score = xcorr_score(librosa.resample(seg, orig_sr=sr0, target_sr=MATCH_SR).astype(np.float64),
                        librosa.resample(xp, orig_sr=srp, target_sr=MATCH_SR).astype(np.float64))
    assert score >= 0.99, f"{pack_path}: the cut at {start / sr0:.3f} s of {pb_path} scores {score:.4f}"
    dst = Path(out) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.wav")
    sf.write(tmp, seg, sr0, subtype="FLOAT")
    os.replace(tmp, dst)
    return f"out:{rel}", dict(start=start, samples=n, sr=int(sr0), start_s=round(start / sr0, 4),
                              score_16k=round(score, 5), sha256=sha256_file(dst))


def set_numerics(cfg):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["matmul_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["cudnn_tf32"])
    torch.backends.cudnn.deterministic = bool(cfg["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(cfg["cudnn_benchmark"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="output of scaling.eval_pairs")
    ap.add_argument("--corpus", default="popbutfy")
    ap.add_argument("--pack", default=None, help="FreeSVC inference_pack (PopBuTFy set)")
    ap.add_argument("--pb_root", default=None, help="PopBuTFy audio (PopBuTFy set)")
    ap.add_argument("--ckpt_dir", default=None, help="output of 04_export (index.json)")
    ap.add_argument("--pretrain_dir", required=True)
    ap.add_argument("--ckpts", default="all",
                    help="all | exported (all but the release) | release | comma-separated tags, e.g. N000_step0047506")
    ap.add_argument("--ref_modes", default="ref20,ref1")
    ap.add_argument("--splits", default="report,monitor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--input_audio", default="native", choices=["native", "pack"])
    ap.add_argument("--resume_from", default=None)
    ap.add_argument("--skip_from", nargs="*", default=[],
                    help="earlier infer outputs: conversions present there are skipped, their timbre vectors reused")
    ap.add_argument("--format", default="flac", choices=["flac", "wav"])
    ap.add_argument("--max_gb", type=float, default=None, help="stop (state 'full') before <out> passes this size")
    ap.add_argument("--deadline_unix", type=float, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import soundfile as sf
    import yaml
    from scaling.preprocess import extract, load_extractors

    out = Path(args.out)
    if args.resume_from and not (out / "rows").exists():
        print(f"copying previous session {args.resume_from} -> {out}", flush=True)
        shutil.copytree(args.resume_from, out, dirs_exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((CONFIG_DIR / "train.yaml").read_text(encoding="utf-8"))
    ev = Path(args.eval_dir)
    pairs = [p for p in read_tsv(ev / f"pairs_{args.corpus}.tsv") if p["split"] in args.splits.split(",")]
    refs = read_tsv(ev / f"refs_{args.corpus}.tsv")
    modes = args.ref_modes.split(",")
    assert pairs and set(modes) <= {"ref20", "ref1"}, (len(pairs), modes)
    ckpts = list_checkpoints(args.ckpt_dir, args.pretrain_dir, args.ckpts)
    print(f"{len(pairs)} pairs x {len(modes)} reference modes x {len(ckpts)} checkpoints", flush=True)

    meta_path = out / "infer_meta.json"
    meta = dict(corpus=args.corpus, eval_meta=read_json(ev / "meta.json"),
                pairs_sha256=sha256_file(ev / f"pairs_{args.corpus}.tsv"),
                refs_sha256=sha256_file(ev / f"refs_{args.corpus}.tsv"),
                infer=INFER, sr=SR, numerics=cfg["numerics"], model=cfg["model"], input_audio=args.input_audio,
                seed="int(sha256(SALT|infer|pair_id)[:8], 16)", salt=SALT)
    # which study the checkpoints belong to: run names repeat between studies (None: unknown or release only)
    exported = any(not is_rel for _, _, is_rel in ckpts.values())
    meta["splits_version"] = read_json(Path(args.ckpt_dir) / "index.json").get("splits_version") if exported else None
    sessions = []
    if meta_path.exists():
        old = read_json(meta_path)
        for k in ("pairs_sha256", "refs_sha256", "infer", "model", "seed", "input_audio"):
            assert old[k] == meta[k], f"resumed output was made with another {k}"
        sessions = old.get("sessions", [])
    write_json_atomic(meta_path, dict(meta, sessions=sessions))
    skip_dirs = [Path(d) for d in args.skip_from]
    for d in skip_dirs:
        old = read_json(d / "infer_meta.json")
        for k in ("pairs_sha256", "refs_sha256", "infer", "model", "seed", "input_audio"):
            assert old[k] == meta[k], f"--skip_from {d} was made with another {k}"

    roots = {"pack": args.pack, "pb": args.pb_root, "out": out, "ev": ev}   # ev: clips written by eval_pairs_nus

    def resolve(p):
        kind, rel = p.split(":", 1)
        assert roots[kind] is not None, f"{p}: pass --{kind if kind == 'pack' else 'pb_root'}"
        return str(Path(roots[kind]) / rel)

    # ---- pack clips -> their original PopBuTFy audio (44.1 kHz)
    for p in pairs:
        p["src_eval"] = p["src_path"]            # the clip the evaluation compares the output with
    if args.input_audio == "native":
        clips = {r["path"]: r for r in read_tsv(ev / f"clips_{args.corpus}.tsv")}
        cuts = []

        def duration(path):
            try:
                return sf.info(path).duration
            except Exception:
                import librosa
                return librosa.get_duration(path=path)

        native = {}
        for pk in sorted({p["src_path"] for p in pairs if p["src_path"].startswith("pack:")}
                         | {r["path"] for r in refs if r["path"].startswith("pack:")}):
            c = clips[pk]
            assert c["pb_relpath"] and float(c["match_score"]) >= 0.99, f"{pk}: no PopBuTFy match ({c['match_score']})"
            d_pack, d_pb = duration(resolve(pk)), duration(resolve("pb:" + c["pb_relpath"]))
            if abs(d_pack - d_pb) <= 0.05:       # the whole file
                native[pk] = "pb:" + c["pb_relpath"]
                continue
            assert d_pack < d_pb, f"{pk}: {d_pack:.3f} s but its PopBuTFy file {d_pb:.3f} s"
            native[pk], info = cut_original(resolve(pk), resolve("pb:" + c["pb_relpath"]),
                                            out, "inputs/" + pk.split(":", 1)[1])
            cuts.append(dict(pack=pk, pb_relpath=c["pb_relpath"], **info))
            print(f"[cut] {pk}: {d_pack:.3f} s at {info['start_s']:.3f} s of {c['pb_relpath']} "
                  f"({d_pb:.3f} s, score {info['score_16k']:.4f})", flush=True)
        for p in pairs:
            if p["src_path"] not in native:      # already the original audio (NUS-48E segments)
                continue
            p["src_pack"], p["src_path"] = p["src_path"], native[p["src_path"]]
            if p["src_path"].startswith("pb:"):
                p["src_eval"] = p["src_path"]
        for r in refs:
            r["path"] = native.get(r["path"], r["path"])
        write_json_atomic(out / "inputs.json", dict(native=native, cuts=cuts))
        print(f"input audio: {len(native)} pack clips replaced by their PopBuTFy originals "
              f"({len(cuts)} of them cut from a longer file, written to {out / 'inputs'})", flush=True)

    # ---- features (checkpoint-independent): sources and every reference clip
    set_numerics(cfg["numerics"])
    ex, stubbed = load_extractors(args.pretrain_dir, args.device)
    need = sorted({p["src_path"] for p in pairs} |
                  {r["path"] for r in refs if r["ref_mode"] in modes
                   and r["target_singer"] in {p["tgt_singer"] for p in pairs}})
    t0 = time.time()
    feats = {}
    for i, p in enumerate(need):
        f = extract(ex, resolve(p))
        assert f is not None, f"feature extraction failed: {p}"
        feats[p] = f
        if (i + 1) % 100 == 0:
            print(f"features {i + 1}/{len(need)}", flush=True)
    print(f"features of {len(need)} clips in {time.time() - t0:.0f} s", flush=True)

    targets = {}
    for mode in modes:
        for t in sorted({p["tgt_singer"] for p in pairs}):
            paths = [r["path"] for r in sorted((r for r in refs if r["target_singer"] == t and r["ref_mode"] == mode),
                                               key=lambda r: int(r["rank"]))]
            assert len(paths) == (20 if mode == "ref20" else 1), (mode, t, len(paths))
            spk = torch.stack([torch.from_numpy(feats[p]["spk"]) for p in paths]).mean(dim=0)
            targets[(mode, t)] = spk
    npz = {f"{m}/{t}": v.numpy() for (m, t), v in targets.items()}
    timbre_diff = None
    saved = [d / "targets.npz" for d in [out] + skip_dirs if (d / "targets.npz").exists()]
    if saved:                                    # resumed / continued: keep the timbre of the first session
        old = dict(np.load(saved[0]))
        for q in saved[1:]:
            o2 = dict(np.load(q))
            d2 = max([float(np.abs(o2[k] - old[k]).max()) for k in set(o2) & set(old)] or [0.0])
            print(f"timbre vectors of {q.parent} vs {saved[0].parent}: max |diff| {d2:.2e}", flush=True)
        np.savez(out / "targets.npz", **old)
        assert set(npz) <= set(old), f"targets missing in the resumed output: {sorted(set(npz) - set(old))}"
        timbre_diff = max(float(np.abs(old[k] - v).max()) for k, v in npz.items())
        print(f"resumed: reusing saved timbre vectors (max |diff| to recomputed: {timbre_diff:.2e})", flush=True)
        targets = {(k.split("/")[0], k.split("/")[1]): torch.from_numpy(old[k]) for k in npz}
    else:
        np.savez(out / "targets.npz", **npz)
    elsewhere = {}                               # (checkpoint, mode, pair_id) converted in a --skip_from output
    for d in skip_dirs:
        for rp in sorted((d / "rows").glob("*.jsonl")):
            for line in rp.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # cut short (session killed while writing)
                    print(f"  skipped a broken row line in {rp}", flush=True)
                    continue
                if (d / r["wav"]).exists():
                    elsewhere[(r["checkpoint"], r["ref_mode"], r["pair_id"])] = d
    if skip_dirs:
        print(f"--skip_from: {len(elsewhere)} conversions present in {len(skip_dirs)} earlier output(s)", flush=True)

    def du(d):
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    start_bytes = du(out)
    if args.max_gb:
        print(f"output {start_bytes / 1e9:.2f} GB at start, budget {args.max_gb:.1f} GB", flush=True)

    # ---- convert
    vocoder = ex["vocoder"]
    session = dict(start_unix=time.time(), env=env_info(), git=git_info(), stubbed=stubbed, done=0,
                   timbre_max_diff_vs_saved=timbre_diff)
    state, n_done, n_bytes = "done", 0, 0
    t_run = time.time()
    for tag, (path, want_sha, is_release) in ckpts.items():
        rows_path = out / "rows" / f"{tag}.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        done = {}
        if rows_path.exists():                   # keep rows whose wav is present and intact (last one wins)
            for line in rows_path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:   # cut short (session killed while writing)
                    print(f"  skipped a broken row line in {rows_path}", flush=True)
                    continue
                if (out / r["wav"]).exists() and sha256_file(out / r["wav"]) == r["sha256"]:
                    done[(r["ref_mode"], r["pair_id"])] = r
            tmp = rows_path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")
            os.replace(tmp, rows_path)
        todo = [(m, p) for m in modes for p in pairs
                if (m, p["pair_id"]) not in done and (tag, m, p["pair_id"]) not in elsewhere]
        if not todo:
            print(f"[skip] {tag}: all conversions present ({len(done)} here)", flush=True)
            continue
        sha = sha256_file(path)
        assert want_sha is None or sha == want_sha, f"{path}: sha256 {sha} != {want_sha}"
        model = load_model(cfg["model"], path, is_release, args.device)
        print(f"[ckpt] {tag}: {len(todo)} to convert ({len(done)} present)", flush=True)
        t_ck = time.time()
        for j, (mode, p) in enumerate(todo):
            if args.deadline_unix and time.time() > args.deadline_unix:
                state = "paused"
                break
            per = n_bytes / n_done if n_done else 2e6          # bytes of the next file (2 MB before any)
            if args.max_gb and start_bytes + n_bytes + 3 * per > args.max_gb * 1e9:
                state = "full"
                break
            f = feats[p["src_path"]]
            key = int(p[f"key_{mode}"])
            seed = pair_seed(p["pair_id"])
            rel = Path("wavs") / tag / mode / p["split"] / f"{p['pair_id'].rsplit('/', 1)[1]}.{args.format}"
            with torch.no_grad():
                x = torch.from_numpy(f["vq"]).unsqueeze(0).to(args.device)
                f0 = torch.from_numpy(f["f0"]).unsqueeze(0).to(args.device) * 2 ** (key / 12)
                vol = torch.from_numpy(f["vol"]).unsqueeze(0).to(args.device)
                spk = targets[(mode, p["tgt_singer"])].to(args.device)
                torch.manual_seed(seed)
                mel = model(x, f0, vol, spk, gt_spec=None, infer=True, use_tqdm=False, vocoder=vocoder, **INFER)
                wav = vocoder.infer(mel, f0).squeeze().float().cpu().numpy()
            assert np.isfinite(wav).all(), f"{tag} {mode} {p['pair_id']}: non-finite output"
            peak = float(np.abs(wav).max())
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
            sf.write(tmp, np.clip(wav, -1.0, 1.0), SR, subtype="PCM_16", format=args.format.upper())
            os.replace(tmp, dst)
            row = dict(checkpoint=tag, ref_mode=mode, pair_id=p["pair_id"], split=p["split"],
                       src_input=p["src_eval"], src_audio=p["src_path"], wav=rel.as_posix(), sha256=sha256_file(dst), samples=int(len(wav)), sr=SR,
                       src_frames=int(len(f["f0"])), key=key, seed=seed, peak=round(peak, 4),
                       clipped=float(np.mean(np.abs(wav) > 1.0)), checkpoint_sha256=sha)
            with open(rows_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            n_done += 1
            n_bytes += dst.stat().st_size
            if (j + 1) % 100 == 0:
                rate = (j + 1) / (time.time() - t_ck)
                print(f"  {tag}: {j + 1}/{len(todo)} ({rate:.2f}/s, {n_bytes / 1e9:.2f} GB written)", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if state in ("paused", "full"):
            break
    session.update(end_unix=time.time(), done=n_done, state=state, bytes=n_bytes)
    m = read_json(meta_path)
    m["sessions"] = m.get("sessions", []) + [session]
    write_json_atomic(meta_path, m)
    write_json_atomic(out / "STATUS.json", dict(state=state, unix=time.time(), converted_this_session=n_done))
    print(f"{state}: {n_done} conversions in {time.time() - t_run:.0f} s, {n_bytes / 1e9:.2f} GB", flush=True)
    if state == "full":
        print("output budget reached: save this version, then run again with this output in --skip_from "
              "(and RESUME_FROM unset)", flush=True)


if __name__ == "__main__":
    main()
