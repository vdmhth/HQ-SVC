"""List the raw audio of the study with durations (run once on Kaggle).

The listing is the only input of ``build_splits.py`` that has to come from the Kaggle
datasets; it is small and is committed to ``scaling/splits/listings/``.

    python -m scaling.list_audio \
        --root ms=/kaggle/input/.../datasetv2/tcsinger_work \
        --root gt=/kaggle/input/.../gtsinger-en/English \
        --root pb=/kaggle/input/.../popbutfy/data \
        --root nus=/kaggle/input/.../nus-smc-corpus_48 \
        --out audio_listing.tsv
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scaling.common import write_tsv

EXTS = (".wav", ".mp3", ".flac")
HEADER = ["root", "relpath", "duration", "samplerate", "channels", "bytes"]


def probe(path):
    import soundfile as sf
    try:
        info = sf.info(path)
        return round(info.frames / info.samplerate, 4), info.samplerate, info.channels
    except Exception:
        import librosa
        dur = librosa.get_duration(path=path)
        return round(dur, 4), 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", required=True, help="key=/path (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    jobs = []
    for spec in args.root:
        key, root = spec.split("=", 1)
        root = Path(root)
        assert root.is_dir(), root
        for dirpath, _, files in os.walk(root):
            for name in files:
                if name.lower().endswith(EXTS):
                    p = Path(dirpath) / name
                    jobs.append((key, p.relative_to(root).as_posix(), p))
    jobs.sort(key=lambda j: (j[0], j[1]))

    with ThreadPoolExecutor(args.workers) as ex:
        probes = list(ex.map(lambda j: probe(str(j[2])), jobs))
    rows = [dict(root=k, relpath=r, duration=d, samplerate=sr, channels=ch, bytes=p.stat().st_size)
            for (k, r, p), (d, sr, ch) in zip(jobs, probes)]
    write_tsv(args.out, rows, HEADER)
    for key in sorted({r["root"] for r in rows}):
        sel = [r for r in rows if r["root"] == key]
        print(f"{key}: {len(sel)} files, {sum(r['duration'] for r in sel) / 3600:.2f} h")


if __name__ == "__main__":
    main()
