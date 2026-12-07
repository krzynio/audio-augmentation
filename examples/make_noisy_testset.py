"""Build a noisy telephone version of a test set: channel only (no speed / padding), test half of the noise banks.

  python examples/make_noisy_testset.py test.jsonl out/ /data/openslr
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import asraug

src, out, openslr = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
res = asraug.Resources.from_openslr(openslr, split="test")  # never the files used for training augmentation
aug = asraug.get_pipeline("channel", res)
(out / "audio").mkdir(parents=True, exist_ok=True)
with open(src) as fin, open(out / "manifest.jsonl", "w") as fout:
    for i, line in enumerate(fin):
        row = json.loads(line)
        x = asraug.load_audio(row["audio_filepath"], 16000)
        y, meta = aug(x, sr=16000, rng=np.random.default_rng([1234, i]), return_meta=True)
        path = out / "audio" / f"{i:06d}.flac"
        sf.write(path, y, 16000)
        fout.write(json.dumps({**row, "audio_filepath": str(path), "aug": meta}, ensure_ascii=False) + "\n")
