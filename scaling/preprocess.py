"""Extract HQ-SVC features for one shard of clips (Kaggle GPU, resumable).

Features are computed by ``utils.data_preprocessing.get_processed_file``, the function
the released inference app uses, with the settings of ``configs/hq_svc_infer.yaml``
(RMVPE F0, FACodec content/timbre, NSF-HiFiGAN mel, 44.1 kHz, hop 512). Training and
inference therefore see identical features.

Output: ``<out>/<shard>/part_00000.npz`` ... plus one ``.json`` per part and ``shard.json``.
A part holds ``part_size`` consecutive clips of the shard (clips.tsv order), so the
layout is deterministic and a re-run skips finished parts.

Speed: ``--procs`` extractor processes share the GPU(s), each takes whole parts and has its own
``--load_workers`` processes that decode and resample the audio ahead. Clips still go through
``get_processed_file`` one by one, and two of its Python loops over frames are replaced by
array versions with the same result (``expand_left``, ``volume``), so the features do not change.

    python -m scaling.preprocess --shard ms1 --out /kaggle/working/features \
        --pretrain_dir /kaggle/input/.../pretrain \
        --root ms=... --root gt=... --root pb=...
"""
import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scaling.common import (SPLITS_DIR, env_info, git_info, link_pretrain, read_json, read_tsv,
                            setup_repo_imports, sha256_bytes, sha256_file, stub_unused_modules,
                            write_json_atomic)

# configs/hq_svc_infer.yaml
SR, ENCODER_SR, HOP = 44100, 16000, 512
F0_CFG = dict(f0_extractor="rmvpe", sr=SR, block_size=HOP, f0_min=60, f0_max=1200)
F0_INTERPOLATE = "full"
# float32 = exactly what get_processed_file returns (no rounding; GUIDELINES 8, V6)
STORE = {"mel": np.float32, "vq": np.float32, "f0": np.float32, "vol": np.float32}
MAX_LENGTH_DIFF_S = 0.05
STORE_NAMES = {k: np.dtype(v).name for k, v in STORE.items()}


PREFETCHED = {}          # (path, sr) -> audio decoded by a worker, consumed by load_audio below


def _worker_init():
    stub_unused_modules()
    setup_repo_imports()
    import torch
    torch.set_num_threads(1)


def _load_pair(path):
    """``load_audio`` at both rates, reading the file once (librosa.load = read, mix down, resample)."""
    import librosa
    y, sr = librosa.load(path, sr=None)
    return tuple(y if sr == q else librosa.resample(y, orig_sr=sr, target_sr=q) for q in (SR, ENCODER_SR))


def expand_left(content, target_len):
    """``repeat_expand_2d_left`` without a tensor copy per frame: same source column for every frame."""
    import torch
    src_len = content.shape[-1]
    edges = (torch.arange(src_len + 1) * target_len / src_len).tolist()
    index, pos = [], 0
    for i in range(target_len):
        if not i < edges[pos + 1]:
            pos += 1
        index.append(pos)
    return content[:, torch.tensor(index, device=content.device)].float()


def volume(audio, hop):
    """``Volume_Extractor.extract``: RMS of every hop."""
    n = len(audio) // hop + 1
    x = np.pad(audio ** 2, (hop // 2, (hop + 1) // 2), mode="reflect")
    return np.sqrt(x[:n * hop].reshape(n, hop).mean(axis=1))


class AudioPrefetcher:
    """Decode the audio of ``paths`` in order, ``window`` clips ahead, in worker processes."""

    def __init__(self, paths, workers):
        self.paths, self.next, self.futs = list(paths), 0, {}
        self.window = 4 * workers
        # refer to the workers through the importable module (not __main__) so spawn can pickle them
        from scaling import preprocess as mod
        self.load = mod._load_pair
        self.ex = (ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=mod._worker_init) if workers > 0 else None)

    def _fill(self):
        while self.ex and self.next < len(self.paths) and len(self.futs) < self.window:
            self.futs[self.next] = self.ex.submit(self.load, self.paths[self.next])
            self.next += 1

    def get(self, i):
        """Audio pair of clip i (calls must follow the order of ``paths``); None -> load in-process."""
        self._fill()
        fut = self.futs.pop(i, None)
        self._fill()
        if fut is None:
            return None
        try:
            return fut.result()
        except Exception:                     # the in-process load reproduces and reports the error
            return None

    def close(self):
        if self.ex:
            self.ex.shutdown(wait=False, cancel_futures=True)


def load_extractors(pretrain_dir, device):
    stubbed = stub_unused_modules()
    setup_repo_imports()
    link_pretrain(pretrain_dir)
    from logger.utils import DotDict
    from utils.data_preprocessing import (get_processed_file, load_f0_extractor, load_facodec,
                                          load_volume_extractor)
    from utils.vocoder import Vocoder
    import utils.data_preprocessing as dp
    original = dp.load_audio

    def load_audio(path, sr):                 # get_processed_file looks this name up at call time
        hit = PREFETCHED.pop((path, sr), None)
        return hit if hit is not None else original(path, sr)

    dp.load_audio = load_audio
    dp.repeat_expand_2d = lambda content, target_len, mode="left": expand_left(content, target_len)
    cfg = DotDict(F0_CFG)
    ex = dict(vocoder=Vocoder(vocoder_type="nsf-hifigan", vocoder_ckpt="utils/pretrain/nsf_hifigan/model",
                              device=device),
              f0=load_f0_extractor(cfg), vol=load_volume_extractor(cfg), fn=get_processed_file,
              device=device)
    ex["vol"].extract = lambda audio: volume(audio, HOP)
    ex["fa_encoder"], ex["fa_decoder"] = load_facodec(device)
    return ex, stubbed


def extract(ex, path):
    import torch
    with torch.no_grad():
        out = ex["fn"](path, SR, ENCODER_SR, ex["vocoder"], ex["vol"], ex["f0"], ex["fa_encoder"],
                       ex["fa_decoder"], None, None, device=ex["device"], f0_interpolate_mode=F0_INTERPOLATE)
    if out is None:
        return None
    mel = out["mel"].float().cpu().numpy()
    vq = out["vq_post"].float().cpu().numpy()
    f0 = out["f0"].float().cpu().numpy()
    vol = out["vol"].float().cpu().numpy()
    spk = out["spk"].float().cpu().numpy().reshape(-1)
    t = mel.shape[0]
    assert mel.shape == (t, 128) and vq.shape == (t, 256) and f0.shape == (t,) and vol.shape == (t,), \
        (mel.shape, vq.shape, f0.shape, vol.shape)
    assert spk.shape == (256,), spk.shape
    voiced = float(np.mean(np.asarray(out["f0_origin"]) > 0))
    return dict(mel=mel, vq=vq, f0=f0, vol=vol, spk=spk, voiced=voiced)


def write_part(path, ids, feats):
    arrays = {k: np.concatenate([f[k] for f in feats]).astype(dt) for k, dt in STORE.items()}
    finite = {k: bool(np.isfinite(v).all()) for k, v in arrays.items()}
    assert all(finite.values()), f"non-finite features in {path.name}: {finite}"
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, clip_ids=np.array(ids), lengths=np.array([f["mel"].shape[0] for f in feats], np.int32),
             spk=np.stack([f["spk"] for f in feats]).astype(np.float32),
             voiced=np.array([f["voiced"] for f in feats], np.float32), **arrays)
    os.replace(tmp, path)


def default_procs(device):
    """Extractor processes: one clip keeps neither the GPU nor its process busy, so several share a GPU."""
    import torch
    if not device.startswith("cuda"):
        return 1
    gpus = max(1, torch.cuda.device_count())
    return max(gpus, min(8 * gpus, (os.cpu_count() or 1) // 2))


def extract_parts(ks, parts, roots, out_dir, pretrain_dir, device, gpu, loaders, deadline, threads, n_parts):
    """Extract the parts ``ks`` one clip at a time; which process does a part does not change its features."""
    if gpu is not None:                                  # own process, CUDA not started yet: it sees one GPU only
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch
    torch.set_num_threads(threads)
    clip_path = lambda r: os.path.join(roots[r["root"]], r["relpath"])
    prefetch = AudioPrefetcher([clip_path(r) for k in ks for r in parts[k]], loaders)
    ex, _ = load_extractors(pretrain_dir, device)
    j = 0
    for k in ks:
        chunk = parts[k]
        ids = [r["clip_id"] for r in chunk]
        npz, js = out_dir / f"part_{k:05d}.npz", out_dir / f"part_{k:05d}.json"
        if deadline and time.time() > deadline - 600:
            print("[deadline] stopping before part", k, flush=True)
            break
        t0 = time.time()
        feats, kept, bad, off = [], [], [], []
        for r in chunk:
            path = clip_path(r)
            pair = prefetch.get(j)
            j += 1
            if pair is not None:
                PREFETCHED[(path, SR)], PREFETCHED[(path, ENCODER_SR)] = pair
            try:
                f = extract(ex, path)
            except torch.cuda.OutOfMemoryError:          # not the clip's fault: stop, use fewer --procs
                raise
            except Exception as e:  # record and continue; failures are listed in shard.json
                print(f"[fail] {r['clip_id']}: {e!r}", flush=True)
                f = None
            finally:
                PREFETCHED.clear()
            if f is None:
                bad.append(r["clip_id"])
            else:
                feats.append(f)
                kept.append(r["clip_id"])
                dt = f["mel"].shape[0] * HOP / SR - float(r["duration"])
                if abs(dt) > MAX_LENGTH_DIFF_S:         # not the audio clips.tsv describes
                    off.append([r["clip_id"], round(dt, 3)])
        if feats:
            write_part(npz, kept, feats)
        meta = dict(part=k, file=npz.name, requested_sha256=sha256_bytes("\n".join(ids).encode()),
                    n=len(kept), failed=bad, length_mismatch=off, sha256=sha256_file(npz) if feats else None,
                    store=STORE_NAMES, seconds=round(time.time() - t0, 1))
        write_json_atomic(js, meta)
        print(f"part {k + 1}/{n_parts}: {len(kept)} ok, {len(bad)} failed, {meta['seconds']:.0f} s", flush=True)
    prefetch.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrain_dir", required=True)
    ap.add_argument("--root", action="append", required=True, help="key=/path (ms, gt, pb)")
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    ap.add_argument("--part_size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deadline_unix", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N clips only")
    ap.add_argument("--procs", type=int, default=None, help="extractor processes (default: by CPUs and GPUs)")
    ap.add_argument("--load_workers", type=int, default=None,
                    help="audio processes per extractor process (default: the remaining CPUs; 0 = in-process)")
    args = ap.parse_args()

    roots = dict(s.split("=", 1) for s in args.root)
    rows = [r for r in read_tsv(Path(args.splits_dir) / "clips.tsv")
            if r["shard"] == args.shard and r["usable"] == "1"]
    assert rows, f"no clips in shard {args.shard}"
    if args.limit:
        rows = rows[:args.limit]
    out_dir = (Path(args.out) / args.shard).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"shard {args.shard}: {len(rows)} clips -> {out_dir}", flush=True)

    parts = [rows[i:i + args.part_size] for i in range(0, len(rows), args.part_size)]
    finished = {}                                       # parts already written by an earlier session
    for k, chunk in enumerate(parts):
        npz, js = out_dir / f"part_{k:05d}.npz", out_dir / f"part_{k:05d}.json"
        if npz.exists() and js.exists():
            meta = read_json(js)
            if (meta["requested_sha256"] == sha256_bytes("\n".join(r["clip_id"] for r in chunk).encode())
                    and meta.get("store") == STORE_NAMES):
                finished[k] = meta
    clip_path = lambda r: os.path.join(roots[r["root"]], r["relpath"])
    no_audio = [clip_path(r) for r in rows if not os.path.isfile(clip_path(r))]
    if no_audio:                                        # wrong or incomplete input: stop before the GPU work
        raise SystemExit(f"{len(no_audio)}/{len(rows)} audio files not found, e.g. {no_audio[:3]}")
    todo = [k for k in range(len(parts)) if k not in finished]
    procs = max(1, min(args.procs or default_procs(args.device), len(todo) or 1))
    cpu = os.cpu_count() or 1
    loaders = args.load_workers if args.load_workers is not None else max(1, min(32, cpu - procs) // procs)
    print(f"{len(finished)}/{len(parts)} parts already done; {sum(len(parts[k]) for k in todo)} clips to extract, "
          f"{procs} extractor processes x {loaders} audio workers, {cpu} CPUs", flush=True)
    link_pretrain(args.pretrain_dir)                     # once, before several processes look for it
    import torch
    gpus = torch.cuda.device_count() if args.device == "cuda" and procs > 1 else 0
    jobs = [dict(ks=todo[i::procs], parts=parts, roots=roots, out_dir=out_dir, pretrain_dir=args.pretrain_dir,
                 device=args.device, gpu=i % gpus if gpus > 1 else None, loaders=loaders, deadline=args.deadline_unix,
                 threads=max(1, cpu // procs), n_parts=len(parts)) for i in range(procs) if todo]
    t0 = time.time()
    if len(jobs) == 1:
        extract_parts(**jobs[0])
    elif jobs:
        from scaling import preprocess as mod            # importable name, so that spawn can pickle it
        ctx = multiprocessing.get_context("spawn")
        running = [ctx.Process(target=mod.extract_parts, kwargs=j) for j in jobs]
        for p in running:
            p.start()
        for p in running:
            p.join()
        bad = [p.exitcode for p in running if p.exitcode]
        if bad:                                          # finished parts stay; a re-run does the rest
            raise SystemExit(f"{len(bad)} extractor process(es) failed (exit codes {bad}); see the traceback above")

    metas = {k: read_json(out_dir / f"part_{k:05d}.json") for k in range(len(parts))
             if k in finished or (out_dir / f"part_{k:05d}.json").exists()}
    part_meta = [metas[k] for k in sorted(metas)]
    complete = len(part_meta) == len(parts)
    failed = [x for m in part_meta for x in m["failed"]]
    write_json_atomic(out_dir / "shard.json", dict(
        shard=args.shard, complete=complete,
        n_requested=len(rows), n_ok=sum(m["n"] for m in part_meta), failed=failed,
        length_mismatch=[x for m in part_meta for x in m.get("length_mismatch", [])],
        parts=[{k: m[k] for k in ("file", "n", "sha256")} for m in part_meta],
        clips_tsv_sha256=sha256_file(Path(args.splits_dir) / "clips.tsv"),
        extractor=dict(sr=SR, encoder_sr=ENCODER_SR, hop=HOP, f0=F0_CFG, f0_interpolate=F0_INTERPOLATE,
                       store=STORE_NAMES, stubbed_modules=stub_unused_modules()),
        processes=dict(extractors=procs, audio_workers=loaders),
        git=git_info(), env=env_info(), argv=sys.argv))
    print(f"done: {sum(m['n'] for m in part_meta)} clips, {len(failed)} failed, complete={complete}; "
          f"{time.time() - t0:.0f} s for {sum(metas[k]['n'] for k in todo if k in metas)} clips")


if __name__ == "__main__":
    main()
