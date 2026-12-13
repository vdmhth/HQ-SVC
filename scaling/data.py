"""In-memory feature bank and the deterministic weighted P x K batch stream.

Batch t is a pure function of (seed, t): resuming at step t reproduces exactly the
batches an uninterrupted run would have seen, without saving sampler state.

Sampling (GUIDELINES 6.3): each of P = 16 slots draws a singer with probability
proportional to its number of clips (with replacement), then K = 4 distinct clips of
that singer, then a crop start uniformly over the whole clip. The expected number of
times a clip is used is 64 / N for every clip (as with uniform clip sampling), and every
anchor has >= 3 positives for the InfoNCE loss.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scaling.common import read_json


FRAME_KEYS = {"mel": 128, "vq": 256, "f0": None, "vol": None}


class FeatureBank:
    """Concatenated float32 features of the requested clips, held on ``device``.

    Two passes over the part files: the first reads only ``clip_ids``/``lengths`` and fixes
    the layout (clip order = order of ``clip_ids``), the second copies each part straight
    into preallocated tensors. Peak host memory is therefore one part, and with
    ``device="cuda"`` the whole bank (about 31 GB for the largest run) lives in GPU memory.
    """

    def __init__(self, feature_dirs, clip_ids, spk_id_of_clip, device="cpu"):
        wanted = set(clip_ids)
        where = {}                                           # clip -> (npz, index in part)
        part_lengths = {}
        for d in feature_dirs:
            for npz in sorted(Path(d).rglob("part_*.npz")):
                if npz.name.endswith(".tmp.npz"):
                    continue
                with np.load(npz) as z:
                    ids = [str(x) for x in z["clip_ids"]]
                    lengths = z["lengths"].astype(np.int64)
                for i, c in enumerate(ids):
                    if c in wanted:
                        assert c not in where, f"clip {c} in two parts ({where[c][0]}, {npz})"
                        where[c] = (npz, i)
                part_lengths[npz] = lengths
        self.missing = sorted(wanted - set(where))
        self.clip_ids = [c for c in clip_ids if c in where]
        self.n = len(self.clip_ids)
        lengths = np.array([part_lengths[where[c][0]][where[c][1]] for c in self.clip_ids], np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        total = int(lengths.sum())
        self.device = torch.device(device)
        self.lengths = torch.from_numpy(lengths)
        self.offsets = torch.from_numpy(offsets)
        self.offsets_dev = self.offsets.to(self.device)
        alloc = lambda *shape: torch.empty(*shape, dtype=torch.float32, device=self.device)
        self.feats = {k: alloc(total, dim) if dim else alloc(total) for k, dim in FRAME_KEYS.items()}
        self.spk = alloc(self.n, 256)
        self.spk_id = torch.tensor([spk_id_of_clip[c] for c in self.clip_ids], dtype=torch.long,
                                   device=self.device)

        row_of = {c: j for j, c in enumerate(self.clip_ids)}
        by_part = defaultdict(list)
        for c in self.clip_ids:
            by_part[where[c][0]].append(c)
        for npz in sorted(by_part):
            with np.load(npz) as z:
                part_offs = np.concatenate([[0], np.cumsum(part_lengths[npz])])
                arrays = {k: z[k] for k in FRAME_KEYS}
                assert all(a.dtype == np.float32 for a in arrays.values()), f"{npz}: expected float32"
                spk = z["spk"]
            for c in by_part[npz]:
                i, j = where[c][1], row_of[c]
                a, b = part_offs[i], part_offs[i + 1]
                o = offsets[j]
                for k, arr in arrays.items():
                    self.feats[k][o:o + (b - a)].copy_(torch.from_numpy(arr[a:b]))
                self.spk[j].copy_(torch.from_numpy(spk[i]))
            del arrays, spk
        self.mel, self.vq, self.f0, self.vol = (self.feats[k] for k in FRAME_KEYS)

    def gather(self, clip_idx, starts, crop, device):
        """Batch of crops -> float32 model inputs on ``device``."""
        clip_idx = torch.as_tensor(clip_idx, dtype=torch.long, device=self.device)
        starts = torch.as_tensor(starts, dtype=torch.long, device=self.device)
        frames = (self.offsets_dev[clip_idx] + starts).unsqueeze(1) + torch.arange(crop, device=self.device)
        flat = frames.reshape(-1)
        b = clip_idx.shape[0]
        to = lambda x: x.to(device, non_blocking=True)
        return dict(mel=to(self.mel[flat].view(b, crop, -1)),
                    vq=to(self.vq[flat].view(b, crop, -1)),
                    f0=to(self.f0[flat].view(b, crop)),
                    vol=to(self.vol[flat].view(b, crop)),
                    spk=to(self.spk[clip_idx]),
                    spk_id=to(self.spk_id[clip_idx]))

    def nbytes(self):
        return sum(t.element_size() * t.nelement() for t in (*self.feats.values(), self.spk))


class WeightedPKStream:
    def __init__(self, bank, seed, P=16, K=4, crop=62):
        self.seed, self.P, self.K, self.crop = int(seed), P, K, crop
        by_singer = defaultdict(list)
        for i, s in enumerate(bank.spk_id.tolist()):
            by_singer[s].append(i)
        self.singers = sorted(by_singer)
        self.members = [np.array(by_singer[s], np.int64) for s in self.singers]
        counts = np.array([len(m) for m in self.members], np.float64)
        assert counts.min() >= K, f"a singer has fewer than K={K} clips"
        self.prob = counts / counts.sum()
        self.lengths = bank.lengths.numpy()
        assert self.lengths.min() >= crop, f"a clip is shorter than the crop ({crop} frames)"

    def batch(self, step):
        rng = np.random.default_rng([self.seed, int(step)])
        slots = rng.choice(len(self.singers), size=self.P, replace=True, p=self.prob)
        clip_idx = np.concatenate([rng.choice(self.members[s], size=self.K, replace=False) for s in slots])
        starts = rng.integers(0, self.lengths[clip_idx] - self.crop + 1)
        return clip_idx, starts


def fixed_windows(bank, crop, max_per_clip=8):
    """Deterministic evaluation windows: non-overlapping crops from the start of each clip."""
    idx, starts = [], []
    for i, n in enumerate(bank.lengths.tolist()):
        for w in range(min(max_per_clip, n // crop)):
            idx.append(i)
            starts.append(w * crop)
    return np.array(idx), np.array(starts)


def load_run(splits_dir, run_name):
    meta = read_json(Path(splits_dir) / "runs.json")
    run = meta["runs"][run_name]
    # one clip id per line; ids may contain spaces ("all is found/0000"), and the file may
    # have CRLF line ends when the splits were built on Windows
    ids = [l for l in (Path(splits_dir) / run["clips_file"]).read_text(encoding="utf-8").splitlines() if l]
    return meta, run, ids
