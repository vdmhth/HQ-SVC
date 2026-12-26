"""Shared helpers: repository imports, hashing, provenance, atomic writes, session clock."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import types
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
SPLITS_DIR = PKG_DIR / "splits"
CONFIG_DIR = PKG_DIR / "config"

SALT = "hqsvc-scaling/v1"          # salt for every hash-based ordering in the study


# ----------------------------------------------------------------------------- imports
def setup_repo_imports():
    """Put the repository on sys.path the same way ``gradio_app.py`` does.

    Order matters: REPO first so ``import utils`` is the package, then REPO/utils so
    that ``ddsp``, ``rmvpe``, ``Amphion`` and ``slicer`` resolve as in inference.
    """
    for p in (str(REPO_DIR), str(REPO_DIR / "utils")):
        if p not in sys.path:
            sys.path.append(p)


def stub_unused_modules():
    """Register empty modules for imports HQ-SVC never uses.

    * ``fairseq``, ``transformers``: imported at module level by ``utils/ddsp/vocoder.py``
      (needed for ``F0_Extractor``/``Volume_Extractor``) and ``utils/data_preprocessing.py``
      for HuBERT/ContentVec/BERT encoders. HQ-SVC uses FACodec; neither is called.
      ``fairseq`` cannot be installed on current Kaggle images.
    * ``pyworld``: imported by ``utils/Amphion/models/codec/ns3_codec/melspec.py``, which
      never calls it.

    A real installation is always preferred; a module is stubbed only if its import fails.
    Returns the list of stubbed names (recorded in shard.json / run logs).
    """
    unused = {"fairseq": ("checkpoint_utils",),
              "transformers": ("AutoTokenizer", "AutoModel", "HubertModel", "Wav2Vec2FeatureExtractor"),
              "pyworld": ()}
    stubbed = []
    for name, attrs in unused.items():
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except Exception:
            m = types.ModuleType(name)
            for a in attrs:
                setattr(m, a, None)
            sys.modules[name] = m
            stubbed.append(name)
    return stubbed


def link_pretrain(pretrain_dir):
    """Make ``REPO/utils/pretrain`` point at the downloaded assets.

    The repository code loads FACodec, RMVPE and the vocoder from paths relative to the
    repository root (``utils/pretrain/...``), so we link the directory and chdir there.
    """
    pretrain_dir = Path(pretrain_dir).resolve()
    link = REPO_DIR / "utils" / "pretrain"
    if link.is_symlink() or link.exists():
        if link.resolve() != pretrain_dir:
            raise RuntimeError(f"{link} exists and points to {link.resolve()}, not {pretrain_dir}")
    else:
        link.symlink_to(pretrain_dir, target_is_directory=True)
    os.chdir(REPO_DIR)
    return link


# ----------------------------------------------------------------------------- hashing
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_hash(obj, n=16):
    return sha256_bytes(canonical_json(obj).encode("utf-8"))[:n]


def order_key(clip_id):
    """Deterministic pseudo-random rank of a clip (used for clip-fraction subsets)."""
    return sha256_bytes(f"{SALT}:{clip_id}".encode("utf-8"))


# ----------------------------------------------------------------------------- files
def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_tsv(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]


def write_tsv(path, rows, header):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = ["\t".join(header)]
    for r in rows:
        vals = [str(r[h]) for h in header]
        assert not any("\t" in v or "\n" in v for v in vals), vals
        out.append("\t".join(vals))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- provenance
def git_info(repo=REPO_DIR):
    def run(*args):
        try:
            return subprocess.check_output(["git", "-C", str(repo), *args],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    stamp = Path(repo) / "COMMIT"              # the assets hold no .git: 00_assets writes the commit here
    if stamp.is_file():
        return {"commit": stamp.read_text().strip(), "branch": None, "dirty": None}
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status)}


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "hostname": platform.node()}
    for mod in ("torch", "torchaudio", "numpy", "librosa", "soundfile", "einops",
                "local_attention", "transformers", "scipy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    try:
        import torch
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
    except Exception:
        pass
    return info


# ----------------------------------------------------------------------------- session clock
def session_start_time(max_age_h=12.0):
    """Start of the current Kaggle session (container start), else now.

    PID 1 starts with the container and survives kernel restarts, so a restarted kernel
    still sees the true session start.
    """
    try:
        import psutil
        t0 = psutil.Process(1).create_time()
        if 0 <= time.time() - t0 < max_age_h * 3600:
            return t0
    except Exception:
        pass
    return time.time()


def deadline_from_session(cap_h=12.0, safety_min=30.0):
    """Unix time at which work must stop so the notebook still finishes and saves."""
    return session_start_time(cap_h) + cap_h * 3600 - safety_min * 60
