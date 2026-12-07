import json
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

import asraug as A
from asraug.codecs import alaw_decode, alaw_encode, available_codecs, codec_roundtrip, ulaw_decode, ulaw_encode
from asraug.core import Context
from asraug.dsp import active_rms
from asraug.network import gilbert_elliott_mask

SR = 16000


def speechlike(seconds=3.0, seed=0, sr=SR):
    """Syllable-rate modulated harmonic signal with pauses: enough structure for level / loss logic."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase) / k for k in range(1, 15))
    env = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) * (np.sin(2 * np.pi * 0.4 * t) > -0.6)
    return (0.1 * x * env + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def has_tools():
    av = available_codecs()
    return all(av.values())


needs_codecs = pytest.mark.skipif(not has_tools(), reason="ffmpeg / sox with all codecs not installed")


# --------------------------------------------------------------------------------------------- core

def test_draw_specs():
    rng = np.random.default_rng(0)
    assert A.draw(3, rng) == 3
    assert 1 <= A.draw((1.0, 2.0), rng) <= 2
    assert A.draw(["a", "b"], rng) in ("a", "b")
    v = A.draw(A.LogNormal(1.2, 0.1, 1.0, 1.4), rng)
    assert 1.0 <= v <= 1.4


def test_probability_zero_is_identity():
    x = speechlike(1)
    y = A.Gain(db=6, p=0.0)(x, seed=1)
    assert np.array_equal(x, y)


def test_compose_oneof_someof_meta():
    aug = A.Compose([A.Gain(db=(-3, 3)), A.OneOf([A.HandsetEQ(), A.BandLimit("nb")]),
                     A.SomeOf([A.AddNoise(snr_db=20), A.Crackle()], k=1)])
    y, meta = aug(speechlike(), seed=3, return_meta=True)
    assert y.dtype == np.float32 and len(y) == 3 * SR
    assert "gain_db" in meta
    json.dumps(meta)  # meta must be serialisable for manifests


def test_repeated_meta_keys_are_kept():
    ctx = Context(SR, np.random.default_rng(0))
    ctx.log("codec", "a")
    ctx.log("codec", "b")
    assert ctx.meta == {"codec": "a", "codec_2": "b"}


# ---------------------------------------------------------------------------------------------- dsp

@pytest.mark.parametrize("snr", [0.0, 10.0, 25.0])
def test_add_noise_hits_snr(snr):
    x = speechlike(4)
    y = A.AddNoise(snr_db=snr, p_synthetic=1.0, colors="white")(x, seed=1)
    n = y - x
    got = 20 * np.log10(active_rms(x) / np.sqrt(np.mean(n ** 2)))
    assert abs(got - snr) < 0.2


def test_normalize_level_and_peak():
    x = speechlike(2) * 0.01
    y = A.Normalize(target_dbfs=-20.0)(x)
    assert abs(20 * np.log10(active_rms(y)) + 20) < 0.5 or np.max(np.abs(y)) <= 0.99 + 1e-6
    assert np.max(np.abs(y)) <= 0.99 + 1e-6


def test_compand_reduces_dynamic_range():
    x = np.concatenate([speechlike(1) * 0.1, speechlike(1) * 3.0])  # peaks around -35 and -6 dBFS
    y = A.Compand()(x, seed=0)
    ratio_in = active_rms(x[SR:]) / active_rms(x[:SR])
    ratio_out = active_rms(y[SR:]) / active_rms(y[:SR])
    assert ratio_out < ratio_in


def test_speed_changes_length():
    x = speechlike(2)
    y = A.Speed(factor=1.1)(x)
    assert abs(len(y) - len(x) / 1.1) < 5


def test_pad_keeps_content():
    x = speechlike(1)
    y = A.Pad(lead=0.5, trail=0.25)(x)
    assert len(y) == len(x) + int(0.5 * SR) + int(0.25 * SR)
    assert np.array_equal(y[int(0.5 * SR):int(0.5 * SR) + len(x)], x)


def test_reverb_synthetic_keeps_length_and_level():
    x = speechlike(2)
    y = A.Reverb(rt60=0.4)(x, seed=2)
    assert len(y) == len(x)
    assert abs(20 * np.log10(active_rms(y) / active_rms(x))) < 0.5


def test_bandlimit_removes_out_of_band():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR * 2).astype(np.float32)
    y = A.BandLimit("nb")(x, seed=0)
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    assert spec[f > 5000].mean() < spec[(f > 500) & (f < 3000)].mean() * 1e-3


# ------------------------------------------------------------------------------------------- codecs

def test_g711_roundtrip_is_close():
    x = np.linspace(-0.9, 0.9, 4001).astype(np.float32)
    for enc, dec in ((alaw_encode, alaw_decode), (ulaw_encode, ulaw_decode)):
        y = dec(enc(x))
        rel = np.abs(y - x) / np.maximum(np.abs(x), 1e-2)
        assert rel.max() < 0.07  # 8-bit logarithmic quantisation: a few percent at most


def test_g711_matches_ffmpeg_decoder():
    pytest.importorskip("subprocess")
    try:
        codes = np.arange(256, dtype=np.uint8)
        for fmt, dec in (("alaw", alaw_decode), ("mulaw", ulaw_decode)):
            out = subprocess.run(["ffmpeg", "-v", "error", "-f", fmt, "-ar", "8000", "-ac", "1", "-i", "pipe:0",
                                  "-f", "s16le", "pipe:1"], input=codes.tobytes(), capture_output=True, check=True)
            ref = np.frombuffer(out.stdout, np.int16) / 32768.0
            assert np.array_equal(ref.astype(np.float32), dec(codes))
    except FileNotFoundError:
        pytest.skip("ffmpeg not installed")


@needs_codecs
@pytest.mark.parametrize("codec,opt", [("amr_nb", 7), ("amr_nb", 0), ("gsm_fr", None), ("gsm_ms", None),
                                       ("g726", 32), ("g722", None), ("g723_1", None), ("opus", (8000, 12)),
                                       ("opus", (16000, 16)), ("speex", 5), ("mp3", 16)])
def test_codec_roundtrip_keeps_length_and_alignment(codec, opt):
    x = speechlike(2)
    y = codec_roundtrip(x, SR, codec, opt)
    assert len(y) == len(x) and y.dtype == np.float32
    # codecs may add a short delay; the decoded signal must still be correlated with the input within 40 ms
    lags = range(0, int(0.04 * SR), 8)
    best = max(np.corrcoef(x[:len(x) - lag], y[lag:])[0, 1] for lag in lags)
    assert best > 0.3, best


# ------------------------------------------------------------------------------------------ network

def test_gilbert_elliott_rate_and_burst_cap():
    rng = np.random.default_rng(0)
    m = gilbert_elliott_mask(rng, 200000, 0.05, 2.5, 8)
    assert 0.03 < m.mean() < 0.07
    runs, run = [], 0
    for v in m:
        if v:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    assert max(runs) <= 9  # capped burst + the frame that ends it


def test_packet_loss_keeps_length():
    x = speechlike(3)
    y = A.PacketLoss(loss_rate=0.1)(x, seed=1)
    assert len(y) == len(x)


# ---------------------------------------------------------------------------------------- pipelines

@needs_codecs
@pytest.mark.parametrize("name", ["channel", "v1", "v6", "diabiz", "shaped_nb", "shaped_nb_mixed", "gsm"])
def test_pipelines_run_and_are_deterministic(name):
    x = speechlike(3)
    pipe = A.get_pipeline(name)
    y1, m1 = pipe(x, seed=7, return_meta=True)
    y2, m2 = pipe(x, seed=7, return_meta=True)
    assert np.isfinite(y1).all() and np.max(np.abs(y1)) <= 1.0
    assert m1 == m2 and np.array_equal(y1, y2)
    json.dumps(m1)


@needs_codecs
def test_channel_preset_keeps_length_and_sample_rate():
    x = speechlike(3, sr=8000)
    y = A.get_pipeline("channel")(x, sr=8000, seed=1)
    assert len(y) == len(x)


@needs_codecs
def test_channel_covers_all_profiles():
    x = speechlike(2)
    for prof in A.PROFILES:
        y, meta = A.TelephonyChannel("channel", profile=prof)(x, seed=0, return_meta=True)
        assert meta["profile"] == prof and len(y) == len(x)


@needs_codecs
def test_gsm_directions():
    x = speechlike(3)
    for d in ("gsm_p2m", "gsm_m2p"):
        y, meta = A.get_pipeline(d)(x, seed=0, return_meta=True)
        assert len(y) == len(x) and meta["gsm"]["direction"] == d[4:]


def test_resources_from_paths(tmp_path):
    noise_dir = tmp_path / "noise"
    noise_dir.mkdir()
    for i in range(20):
        sf.write(noise_dir / f"n{i}.wav", np.random.default_rng(i).standard_normal(SR).astype(np.float32) * 0.1, SR)
    res = A.Resources.from_paths(noise=[noise_dir])
    assert len(res.noise) == 20
    tr, te = A.Resources.from_paths(noise=[noise_dir], split="train"), A.Resources.from_paths(noise=[noise_dir],
                                                                                              split="test")
    assert len(tr.noise) + len(te.noise) == 20 and not set(tr.noise.files) & set(te.noise.files)
    y, meta = A.AddNoise(res.noise, snr_db=10, p_synthetic=0)(speechlike(2), seed=0, return_meta=True)
    assert meta["noise"]["src"].startswith("n")


# ---------------------------------------------------------------------------------------------- cli

@needs_codecs
def test_cli_manifest_incremental(tmp_path):
    rows = []
    for i in range(4):
        p = tmp_path / f"utt{i}.wav"
        sf.write(p, speechlike(2, seed=i), SR)
        rows.append({"audio_filepath": str(p), "text": f"zdanie {i}", "duration": 2.0})
    man = tmp_path / "in.jsonl"
    man.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "asraug.cli", "manifest", str(man), str(out), "--pipeline", "v6", "--workers", "2"]
    subprocess.run(cmd, check=True, capture_output=True)
    res = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert len(res) == 4
    for r in res:
        assert r["text"].startswith("zdanie") and "aug" in r and "audio_clean" in r
        y, sr = sf.read(r["audio_filepath"])
        assert sr == SR and abs(len(y) / sr - r["duration"]) < 1e-3
    subprocess.run(cmd, check=True, capture_output=True)  # second run: nothing left to do
    assert len((out / "manifest.jsonl").read_text().splitlines()) == 4


def test_musan_music_instrumental_filter(tmp_path):
    d = tmp_path / "musan" / "music" / "fma"
    d.mkdir(parents=True)
    for i in range(3):
        sf.write(d / f"music-fma-000{i}.wav", np.zeros(1600, np.float32), SR)
    (d / "ANNOTATIONS").write_text("music-fma-0000 classical N Bach\nmusic-fma-0001 pop Y Someone\n"
                                   "music-fma-0002 jazz N Trio\n")
    got = sorted(p.split("/")[-1] for p in A.musan(tmp_path, "music", vocals=False))
    assert got == ["music-fma-0000.wav", "music-fma-0002.wav"]
    assert len(A.musan(tmp_path, "music")) == 3


def test_nam_channel():
    pytest.importorskip("nam")
    pytest.importorskip("torch")
    x = speechlike(2)
    for name in ("nam_gsm_p2m", "nam_gsm_m2p"):
        y, meta = A.get_pipeline(name)(x, seed=0, return_meta=True)
        assert len(y) == len(x) and np.isfinite(y).all() and meta["nam"]["model"] == name[4:]
        # the channel is not phase-linear: compare 20 ms energy envelopes instead of waveforms
        ex, ey = (np.sqrt((v[: len(v) // 320 * 320].reshape(-1, 320) ** 2).mean(1)) for v in (x, y))
        assert np.corrcoef(ex, ey)[0, 1] > 0.5
