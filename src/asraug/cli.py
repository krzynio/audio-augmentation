"""Command line: augment a JSONL manifest in parallel, process one file, list codecs.

  asraug manifest in.jsonl out/ --pipeline v6 --noise /data/musan/noise --rir /data/RIRS_NOISES/simulated_rirs
  asraug file clean.wav noisy.wav --pipeline v6 --seed 3
  asraug codecs
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

from . import PIPELINES, Resources, available_codecs, get_pipeline, load_audio
from .codecs import CODECS, Scratch
from .core import Context
from .telephony import TelephonyChannel, sample_profile

_STATE: dict = {}


def _resources(a) -> Resources:
    babble = list(a.babble or [])
    if a.babble_from_manifest:
        babble += [r[a.audio_key] for r in _read_manifest(a.babble_from_manifest)]
    return Resources.from_paths(noise=a.noise or [], rir=a.rir or [], babble=babble, split=a.split)


def _read_manifest(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a writer may still be appending the last line
                pass
    return rows


def _init(args):
    a = argparse.Namespace(**args)
    _STATE["args"] = a
    _STATE["res"] = _resources(a)
    _STATE["pipe"] = get_pipeline(a.pipeline, _STATE["res"])


def _work(job):
    uid, src, dst, group = job
    a, pipe = _STATE["args"], _STATE["pipe"]
    try:
        x = load_audio(src, a.sr)
    except Exception as e:
        return uid, None, f"read: {e}"
    if group and isinstance(pipe, TelephonyChannel):
        # one network profile per group (e.g. per side of a dialogue): a caller does not change phones mid-call
        pipe = TelephonyChannel(pipe.cfg, pipe.res, sample_profile(np.random.default_rng(zlib.crc32(group.encode())),
                                                                   pipe.cfg.profiles))
    err = ""
    for attempt in range(3):
        ctx = Context(a.sr, np.random.default_rng([a.seed, zlib.crc32(uid.encode()), attempt]))
        try:
            y = pipe.apply(x, ctx)
            break
        except Exception as e:  # a codec can fail on odd input; retry with other random choices
            err = f"{type(e).__name__}: {str(e)[:200]}"
    else:
        return uid, None, err
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y, a.sr, format=a.format.upper(), subtype=None if a.format == "flac" else "PCM_16")
    return uid, {"duration": round(len(y) / a.sr, 3), "aug": ctx.meta}, ""


def cmd_manifest(a):
    rows = _read_manifest(a.manifest)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_man = Path(a.out_manifest) if a.out_manifest else out_dir / "manifest.jsonl"
    done = {r.get(a.id_key) for r in _read_manifest(out_man)} if out_man.exists() else set()
    base = Path(a.manifest).parent
    jobs, by_uid, dst_of = [], {}, {}
    for r in rows:
        src = r[a.audio_key]
        uid = str(r.get(a.id_key) or Path(src).stem)
        if uid in done or uid in by_uid:
            continue
        if not os.path.isabs(src):
            src = str(base / src)
        dst = out_dir / "audio" / f"{zlib.crc32(uid.encode()) % 256:02x}" / f"{uid}.{a.format}"
        group = ":".join(str(r[k]) for k in a.group_by if k in r) if a.group_by else None
        jobs.append((uid, src, str(dst), group))
        by_uid[uid], dst_of[uid] = r, str(dst)
    print(f"{len(rows)} rows, {len(done)} already done, {len(jobs)} to augment with '{a.pipeline}'", file=sys.stderr)
    if not jobs:
        return
    scratch = tempfile.mkdtemp(prefix="asraug_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    os.environ["ASRAUG_TMPDIR"] = scratch  # one scratch dir for all workers, removed at the end
    try:
        _run_pool(a, jobs, by_uid, dst_of, out_man)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run_pool(a, jobs, by_uid, dst_of, out_man):
    n_ok = n_err = 0
    with open(out_man, "a") as f, Pool(a.workers, initializer=_init, initargs=(vars(a),)) as pool:
        for k, (uid, info, err) in enumerate(pool.imap_unordered(_work, jobs, chunksize=8), 1):
            if info is None:
                n_err += 1
                print(f"[skip] {uid}: {err}", file=sys.stderr)
                continue
            r = dict(by_uid[uid])
            dst = dst_of[uid]
            r[a.id_key] = uid
            r[a.clean_key] = r[a.audio_key]
            r[a.audio_key] = os.path.relpath(dst, out_man.parent) if a.relative else dst
            if "duration" in r or a.audio_key == "audio_filepath":
                r["duration"] = info["duration"]
            r[a.meta_key] = info["aug"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n_ok += 1
            if k % 500 == 0:
                f.flush()
                print(f"{k}/{len(jobs)}", file=sys.stderr)
    print(f"augmented {n_ok}, failed {n_err} -> {out_man}", file=sys.stderr)


def cmd_file(a):
    _init(vars(a))
    x = load_audio(a.input, a.sr)
    ctx = Context(a.sr, np.random.default_rng(a.seed))
    y = _STATE["pipe"].apply(x, ctx)
    sf.write(a.output, y, a.sr)
    print(json.dumps(ctx.meta, ensure_ascii=False, indent=2))
    Scratch.cleanup()


def cmd_codecs(a):
    av = available_codecs()
    for name, spec in CODECS.items():
        print(f"{'ok ' if av[name] else '-- '} {name:8s} {spec.backend:6s} {spec.description}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="asraug", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--pipeline", default="v6", choices=PIPELINES)
        p.add_argument("--noise", nargs="*", help="noise files / dirs / globs / .txt lists")
        p.add_argument("--rir", nargs="*", help="room impulse responses")
        p.add_argument("--babble", nargs="*", help="speech for babble and crosstalk (speakers not in your test set)")
        p.add_argument("--babble-from-manifest", help="take babble speech from another manifest")
        p.add_argument("--split", choices=["train", "test"], help="use only this hash split of noise / RIR / babble")
        p.add_argument("--sr", type=int, default=16000)
        p.add_argument("--audio-key", default="audio_filepath")

    p = sub.add_parser("manifest", help="augment every row of a JSONL manifest")
    p.add_argument("manifest")
    p.add_argument("out_dir")
    common(p)
    p.add_argument("--out-manifest", help="default: OUT_DIR/manifest.jsonl (appended to; finished ids are skipped)")
    p.add_argument("--id-key", default="uid", help="row id field; falls back to the audio file stem")
    p.add_argument("--clean-key", default="audio_clean", help="where the original path is kept")
    p.add_argument("--meta-key", default="aug", help="where the augmentation record goes")
    p.add_argument("--group-by", nargs="*", help="fields whose values pin one network profile, e.g. dialogue role")
    p.add_argument("--format", choices=["flac", "wav"], default="flac")
    p.add_argument("--relative", action="store_true", help="write audio paths relative to the output manifest")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_manifest)

    p = sub.add_parser("file", help="augment one file and print what was done")
    p.add_argument("input")
    p.add_argument("output")
    common(p)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_file)

    p = sub.add_parser("codecs", help="list codecs and whether this machine can run them")
    p.set_defaults(fn=cmd_codecs)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
