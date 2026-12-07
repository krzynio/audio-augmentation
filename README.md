# asraug

Audio augmentation for training speech recognition models, built around a realistic telephone-channel simulator.

Most augmentation libraries stop at "add noise, add reverb, maybe a G.711 round-trip". Real call audio is messier:
a mobile radio leg in AMR-NB transcoded to A-law in the core and sometimes to Opus after that, packet loss hidden by
concealment, a handset AGC pumping the background, a noise suppressor eating word endings, a jitter buffer
stretching syllables, and a call recorder that stores the result as 16 kbit/s MP3. `asraug` simulates that chain
with real codecs, writes down every random decision it made, and never changes what was said.

```python
import asraug

aug = asraug.get_pipeline("v6", asraug.Resources.from_openslr("/data/openslr"))
y, meta = aug(x, sr=16000, seed=42, return_meta=True)
# meta == {'ringback_s': 2.84, 'pad_s': [3.18, 0.21],
#          'reverb': {'rir': 'Room039-00023.wav', 'late_atten_db': 11.99}, 'noise': {'src': 'pink', 'snr_db': 15.87},
#          'noise_suppression': {'over': 3.54, 'floor': 0.04}, 'gain_db': 7.77, 'agc': {...},
#          'profile': 'mobile_amr', 'band': {'band': 'nb', 'hz': [250, 3417]}, 'codecs': ['amr_nb@7', 'g711a'],
#          'loss': {'rate': 0.1, 'plc': 'zero'}, 'jitter_warp': [[1.61, 0.13, 0.93], ...],
#          'line': {'kind': 'hiss', 'dbfs': -56.31}, 'recording': 'g711a', 'level_dbfs': -28.32}
```

## Contents

- [Install](#install)
- [Ready-made pipelines](#ready-made-pipelines)
- [The telephone channel](#the-telephone-channel)
- [The measured GSM path](#the-measured-gsm-path)
- [Neural Amp Modeler](#neural-amp-modeler)
- [Building your own pipeline](#building-your-own-pipeline)
- [Noise datasets: MUSAN and RIRS_NOISES](#noise-datasets-musan-and-rirs_noises)
- [Noise, RIR and babble banks](#noise-rir-and-babble-banks)
- [Augmenting a manifest from the command line](#augmenting-a-manifest-from-the-command-line)
- [On-the-fly augmentation in a data loader](#on-the-fly-augmentation-in-a-data-loader)
- [Codecs](#codecs)
- [Results](#results)
- [Lessons from using it](#lessons-from-using-it)
- [Development](#development)

## Install

```bash
pip install git+ssh://git@github.com/krzynio/audio-augmentation.git
```

Python 3.9+, numpy, scipy and soundfile. The codecs need external tools:

```bash
sudo apt install ffmpeg sox libsox-fmt-all    # Debian / Ubuntu
asraug codecs                                  # shows what this machine can run
```

G.711 runs in numpy and needs nothing. AMR-NB needs sox built with opencore-amr (`libsox-fmt-all` on Debian and
Ubuntu). Everything else needs ffmpeg with libgsm, libopus, libspeex and libmp3lame, which the stock Debian and
Ubuntu packages have. A pipeline that hits a missing codec raises `CodecUnavailable`.

## Ready-made pipelines

`asraug.get_pipeline(name, resources=None, **overrides)`:

| name | what it is | output length |
|---|---|---|
| `channel` | the telephone channel only, no speed or padding changes; for building noisy **test** sets | same |
| `v1` | channel + generic ASR perturbation (Kaldi speed, tempo, pitch, padding) | changes |
| `diabiz` | `v1` calibrated on measurements of real Polish call-centre recordings: speech sped up x1.28 on average (read and TTS speech is slower than callers), more low end, less noise, louder | changes |
| `v5` | `v1` + crosstalk / echo + ringback lead-ins. Kept for reproducibility, see [lessons](#lessons-from-using-it) | changes |
| **`v6`** | **recommended for training**: ringback lead-ins, speed changes only upwards, jitter-buffer warping, over-aggressive noise suppression, no crosstalk | changes |
| `shaped_nb` | a dull narrowband line (FIR-shaped, 0.8-3.4 kHz pressed down) + G.711 | same |
| `shaped_nb_mixed` | `shaped_nb` + a mix of AMR-NB / GSM / G.726 / Speex / Opus and occasional frame loss | same |
| `gsm`, `gsm_p2m`, `gsm_m2p` | the measured GSM path, see [below](#the-measured-gsm-path) | same |
| `nam_gsm`, `nam_gsm_p2m`, `nam_gsm_m2p` | Neural Amp Modeler models of the same GSM path (optional extra), see [below](#neural-amp-modeler) | same |

Every telephony preset takes `TelephonyConfig` field overrides:

```python
aug = asraug.get_pipeline("v6", res, p_noise=0.8, snr_db=(0.0, 20.0), p_recording_codec=0.0)
```

## The telephone channel

`TelephonyChannel` runs these stages. Each one is randomised and logged in `meta`.

```
speech (any rate; processed at 16 kHz, returned at the input rate)
 -> generic ASR       speed / tempo / pitch, 50-600 ms lead and trail padding, ringback-tone lead-in
 -> acoustic scene    room reverb (speakerphone, 12%), background noise or babble at 5-30 dB SNR (65%),
                      handset microphone EQ (80%), over-aggressive noise suppression
 -> talker / device   +-8 dB gain, AGC compander (40%), clipping (4%)
 -> network           band limit: NB 250-350 / 3200-3500 Hz or WB 50-120 / 6500-7200 Hz
                      1-3 codec hops from a weighted call profile (table below)
                      Gilbert-Elliott frame loss + concealment (45%), bursts capped at 160 ms
                      quality dips (30%): 0.3-1.5 s of burst loss, a low-bitrate codec, a fade or crackle
                      jitter-buffer warping: short stretches played x0.75-1.30
 -> line              hiss, 50 Hz mains hum, GSM 217 Hz buzz (35%)
 -> recording         call-recorder storage codec: MP3 8 kHz 16-32 kbit/s, GSM 6.10 WAV, A-law (45%)
 -> output            speech-active level -32 to -18 dBFS, peak limited to 0.99
```

Call profiles (weights describe a European call-centre mix; set `profiles=` to change them):

| profile | weight | codec chain |
|---|---|---|
| `mobile_amr` | 0.30 | AMR-NB (mode 0-7, mostly 12.2 kbit/s) -> G.711 |
| `landline_pstn` | 0.14 | G.711 |
| `voip_opus` | 0.12 | Opus NB 6-16 or WB 8-24 kbit/s |
| `voip_g711` | 0.10 | G.711 (paired with packet loss) |
| `mobile_to_voip` | 0.10 | AMR-NB -> G.711 -> Opus 8 kHz |
| `hd_voice_g722` | 0.08 | G.722 wideband |
| `mobile_gsm_fr` | 0.07 | GSM-FR -> G.711 |
| `dect_g726` | 0.05 | G.726 24-40 kbit/s -> G.711 |
| `voip_lowrate` | 0.04 | Speex NB q3-7 or G.723.1 |

G.711 is A-law 85% of the time and mu-law otherwise (`p_alaw` in `codec_chain`).

To keep one network profile for a whole conversation side, pin it: `TelephonyChannel("v6", res, profile="mobile_amr")`.
The CLI does this per group with `--group-by`.

### Label safety

The transcript stays correct after augmentation; only the acoustics change. Concretely:

- frame-loss bursts are capped at `max_burst_frames` (8 x 20 ms), so every word stays at least partly audible;
- padding is added at the ends instead of circularly shifting the audio, which would split a word;
- babble is never louder than 10 dB below the talker, so no competing words become intelligible;
- speed, tempo and pitch changes are limited to ranges where speech stays natural.

A transcript that no longer matches its audio teaches a model to hallucinate (text without audio) or to delete
(audio without text). Both are much harder to unlearn than they are to cause.

## The measured GSM path

`GSMChannel` / `gsm_sim()` reproduce one real voice path: a mobile phone talking to a GSM modem through a live
network. Test signals were played through the loop in both directions to measure:

- the frequency response;
- the input-to-output level curve of the network's expander, which turns quiet frames down by 11-24 dB;
- the opening time of the noise gate, which clips onsets after silence;
- the idle-noise spectrum.

The simulation was then tuned until ASR error rates on simulated audio matched those on real loop recordings.
Only the measured curves ship with the package (`asraug/data/gsm_*.json`), no audio.

- `p2m`: phone to modem, the caller's voice as a modem-based recorder or voice bot hears it. Ends with digital
  zeros in the pauses, as the modem delivers them.
- `m2p`: modem to phone, what the mobile user hears. Two AMR legs and analogue noise around -54 dB.

```python
y, meta = asraug.gsm_sim(x16k, "p2m", rng, amr_mode=7, legs=1)   # keyword overrides pin any random choice
```

Lost frames are passed to the AMR decoder with the frame-quality bit cleared. That way the decoder's own
concealment handles them, as it does on a real radio link.

## Neural Amp Modeler

[Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) (NAM) learns an audio device as a black box
from input / output recordings. It was built for guitar amps, but it learns a phone line just as well. Two models
ship with the package (about 300 kB each), trained on the same real GSM loop as above: clean SpokesBiz utterances
in, the recordings after the network out, 16 kHz, a WaveNet per direction.

```bash
pip install "asraug[nam] @ git+ssh://git@github.com/krzynio/audio-augmentation.git"   # adds torch + neural-amp-modeler
```

```python
aug = asraug.get_pipeline("nam_gsm_p2m")             # or nam_gsm_m2p, or nam_gsm (random direction)
aug = asraug.NAMChannel("my_capture.nam")             # any .nam file, any sample rate
aug = asraug.NAMChannel(input_dbfs=(-32, -20))        # NAM is level dependent: optionally set the input level first
```

How close the channel models come to the real network, measured by the WER of one fine-tuned Parakeet model on 437
utterances (lower than real = the simulation is too easy):

| | real GSM loop | `gsm_sim` | NAM |
|---|---|---|---|
| phone -> modem (`p2m`) | 18.3% | 17.5% | 14.8% |
| modem -> phone (`m2p`) | 20.1% | 18.1% | 14.8% |

NAM reproduces the average colouration and dynamics of the line but not the AMR coding errors, frame loss and
noise gating that cost the most words. So `gsm_sim` stays the main GSM simulator. NAM is useful as additional channel
variety, for example inside a `OneOf` together with `GSMChannel` and `TelephonyChannel`.

## Noise datasets: MUSAN and RIRS_NOISES

The noise banks in our training runs came from two public OpenSLR corpora:

| corpus | what we used | size | download |
|---|---|---|---|
| [MUSAN](https://www.openslr.org/17/) | `musan/noise`: 932 recordings, about 6 h | 11 GB whole corpus | `https://www.openslr.org/resources/17/musan.tar.gz` |
| [RIRS_NOISES](https://www.openslr.org/28/) | `simulated_rirs/{smallroom,mediumroom}` and `pointsource_noises` | 1.3 GB zipped | `https://www.openslr.org/resources/28/rirs_noises.zip` |

MUSAN has three parts:

- **noise** (6 h): technical and everyday sounds without intelligible speech or music. That includes DTMF tones,
  dial tones, mobile-phone button presses and vibration, car horns, thunder, clapping, animals, and city or
  office ambience. This is the part `AddNoise` uses by default, and it covers most of the "beeps and phone sounds"
  you hear on real calls.
- **music** (about 42 h): Western art music, popular genres and royalty-free pieces, annotated with genre and whether
  there are vocals. Good material for hold music or a radio in the background, but **use only instrumental pieces**.
  Sung words are speech that is not in the transcript and would teach the model to drop or invent words.
- **speech** (about 60 h): read English (LibriVox) and US government hearings. Usable as babble for non-English
  ASR; for English ASR it would be intelligible competing speech.

RIRS_NOISES adds 60,000 simulated room impulse responses (small, medium and large rooms), a few hundred real RIRs
and point-source noises. We use the small and medium simulated rooms only, because a phone call is a near-field
recording.

Connecting them:

```bash
mkdir -p /data/openslr && cd /data/openslr
wget https://www.openslr.org/resources/17/musan.tar.gz && tar xzf musan.tar.gz
wget https://www.openslr.org/resources/28/rirs_noises.zip && unzip -q rirs_noises.zip
```

```python
res = asraug.Resources.from_openslr("/data/openslr", split="train")              # MUSAN noise + RIRS_NOISES
res = asraug.Resources.from_openslr("/data/openslr", split="train", music=True)  # + instrumental MUSAN music

music = asraug.musan("/data/openslr", "music", vocals=False)   # file lists for your own banks
speech = asraug.musan("/data/openslr", "speech")
aug = asraug.Compose([asraug.AddNoise(asraug.AudioBank(music, split="train"), snr_db=(10, 25), p_synthetic=0),
                      asraug.get_pipeline("channel")])
```

```bash
asraug manifest train.jsonl out/ --pipeline v6 --split train \
    --noise /data/openslr/musan/noise /data/openslr/RIRS_NOISES/pointsource_noises \
    --rir /data/openslr/RIRS_NOISES/simulated_rirs/smallroom /data/openslr/RIRS_NOISES/simulated_rirs/mediumroom
```

Use `split="train"` for training data and `split="test"` for noisy benchmarks: the two halves never share a file.
Check the licences of the parts you use. MUSAN collects material under several licences (see its `LICENSE` files);
RIRS_NOISES is Apache 2.0.

## Building your own pipeline

Every transform has a probability `p` and takes parameters as a fixed value, a `(lo, hi)` range (uniform), a list
(uniform choice) or a distribution (`Uniform`, `LogUniform`, `LogNormal`, `Choice`):

```python
from asraug import *

aug = Compose([
    Speed(factor=[0.9, 1.0, 1.1], p=0.3),
    Tempo(factor=LogNormal(1.15, 0.1, 1.0, 1.4), algorithm="mixed", p=0.5),
    Pad(lead=(0.1, 0.5), trail=(0.1, 0.5)),
    Reverb(res.rir, p=0.1),
    OneOf([AddNoise(res.noise, snr_db=(5, 25)), AddBabble(res.babble, snr_db=(12, 25))], weights=[3, 1], p=0.6),
    HandsetEQ(p=0.8),
    Compand(p=0.3),
    BandLimit("nb"),
    CodecChain([("amr_nb", list(range(8))), ("g711a", None)]),
    PacketLoss(p=0.4),
    Codec("mp3", [16, 24, 32], p=0.3),
    Normalize(target_dbfs=(-30, -18)),
])
y, meta = aug(x, sr=16000, seed=1, return_meta=True)
```

| group | transforms |
|---|---|
| composition | `Compose` (optional `shuffle`), `OneOf`, `SomeOf`, `Lambda`, `Identity` |
| time | `Speed` (numpy, Kaldi-style), `Tempo` (ffmpeg atempo / rubberband), `PitchShift`, `Pad`, `JitterWarp` |
| level | `Gain`, `Normalize` (speech-active level), `PeakLimit`, `Compand` (AGC), `HardClip` |
| noise & room | `AddNoise` (bank or coloured), `AddBabble`, `Reverb` (RIR bank or synthetic), `LineNoise`, `Crackle`, `RingbackLeadIn`, `Crosstalk` |
| spectrum | `BandLimit`, `HandsetEQ`, `ShapedNarrowband`, `NoiseSuppression` |
| network | `Codec`, `CodecChain`, `PacketLoss`, `QualityDips` |
| channels | `TelephonyChannel`, `GSMChannel`, `NAMChannel` |

Writing a transform takes a few lines. All randomness must come from `ctx.rng`, so that seeds reproduce outputs:

```python
class Telephone8k(Transform):
    """Downsample to 8 kHz and back."""
    def process(self, x, ctx):
        ctx.log("telephone8k", True)
        return asraug.dsp.resample(asraug.dsp.resample(x, ctx.sr, 8000), 8000, ctx.sr)
```

SNR is always measured against the **speech-active** level (RMS of the loudest half of 20 ms frames), not plain
RMS. Otherwise the same nominal SNR would mean different things for a clip with long pauses and one without.

## Noise, RIR and babble banks

```python
res = asraug.Resources.from_paths(
    noise=["/data/musan/noise", "/data/RIRS_NOISES/pointsource_noises"],
    rir=["/data/RIRS_NOISES/simulated_rirs/smallroom", "/data/RIRS_NOISES/simulated_rirs/mediumroom"],
    babble=["/data/cv/train_speakers.txt"],     # files, directories, globs or .txt lists
    split="train",
)
res = asraug.Resources.from_openslr("/data/openslr", split="train")   # MUSAN + RIRS_NOISES layout
```

`split="train"` / `"test"` keeps the files whose *name* hashes into that split (80/20 by default). The same
directories can then feed training augmentation and a noisy benchmark, and no noise file is ever used by both.

Large-room RIRs are left out on purpose. A phone call is a near-field recording, and `Reverb` additionally
attenuates the late tail by 0-12 dB, because a handset held to the mouth has a much better direct-to-reverberant
ratio than the far-field positions simulated RIRs are made for.

Without any banks, everything still runs: noise falls back to white / pink / brown noise and reverb to a synthetic
RIR. Babble and crosstalk are skipped.

## Augmenting a manifest from the command line

```bash
asraug manifest train.jsonl out/ --pipeline v6 \
    --noise /data/musan/noise --rir /data/RIRS_NOISES/simulated_rirs/smallroom --split train \
    --workers 24 --seed 1 --group-by dialogue role
```

- Reads a JSONL manifest (NeMo style by default: `--audio-key audio_filepath`) and writes `out/audio/**.flac`
  and `out/manifest.jsonl`. Each output row is the input row with the new audio path, the original in
  `audio_clean`, an updated `duration` and the full augmentation record in `aug`.
- **Incremental**: rows whose id is already in the output manifest are skipped, so an interrupted run resumes and
  a growing input manifest can be re-run.
- **Deterministic**: each row's random stream is seeded from `--seed` and the row id. Re-running a row reproduces
  its audio exactly.
- A row whose codec fails is retried with different random choices, up to three attempts, then reported and
  skipped.

```bash
asraug file clean.wav phone.wav --pipeline gsm_p2m --seed 3    # one file; prints the meta
asraug codecs                                                   # what this machine can run
```

## On-the-fly augmentation in a data loader

Codec round-trips run ffmpeg / sox subprocesses, about 0.1-0.2 s per 5 s clip for the full `v6` chain. On-the-fly
use needs enough loader workers. Pre-computing with the CLI is usually the better trade for large corpora.

```python
import numpy as np, torch, asraug

class AugmentedDataset(torch.utils.data.Dataset):
    def __init__(self, rows, pipeline="v6", resources=None, seed=0):
        self.rows, self.aug, self.seed, self.epoch = rows, asraug.get_pipeline(pipeline, resources), seed, 0

    def __getitem__(self, i):
        x = asraug.load_audio(self.rows[i]["audio_filepath"], 16000)
        rng = np.random.default_rng([self.seed, self.epoch, i])   # new variant every epoch, reproducible
        y = self.aug(x, sr=16000, rng=rng)
        return torch.from_numpy(y), self.rows[i]["text"]
```

Seed per item (not per worker) so that the result doesn't depend on which worker loads which sample.

## Codecs

| codec | rate | backend | `opt` |
|---|---|---|---|
| `g711a`, `g711u` | 8 kHz | numpy | none |
| `amr_nb` | 8 kHz | sox (opencore) | mode 0-7 (4.75-12.2 kbit/s) |
| `gsm_fr`, `gsm_ms` | 8 kHz | ffmpeg libgsm | none (`gsm_ms` = GSM 6.10 in WAV, as call recorders store it) |
| `g726` | 8 kHz | ffmpeg | 16 / 24 / 32 / 40 kbit/s |
| `g722` | 16 kHz | ffmpeg | none |
| `g723_1` | 8 kHz | ffmpeg | none (6.3 kbit/s) |
| `opus` | 8 / 16 kHz | ffmpeg libopus | `(rate, kbit/s)`, VoIP mode, VBR |
| `speex` | 8 kHz | ffmpeg libspeex | CBR quality 0-10 |
| `mp3` | 8 kHz | ffmpeg libmp3lame | kbit/s |

`codec_roundtrip(x, sr, codec, opt)` resamples to the codec's rate, encodes, decodes and resamples back. It returns
exactly `len(x)` samples, aligned with the input.

The G.711 implementation uses the reference quantizer from the ITU / Sun `g711.c`. Its decoder is bit-exact with
ffmpeg's. ffmpeg's encoder rounds to the nearest level instead of truncating, so about 1% of samples differ by one
step.

AMR-NB is decoded with sox rather than ffmpeg on purpose. ffmpeg's native AMR decoder drops DTX / NO_DATA frames,
which silently shortens the decoded audio by up to a third: pauses vanish, sometimes speech onsets with them.

## Results

What this augmentation helped build: NVIDIA Parakeet TDT 0.6B v3 fine-tuned for Polish phone calls with the
channels above, then weight-averaged. Our model was measured as ONNX with an int8 encoder, **on CPU only**
(8 threads).

**Real call-centre recordings**: a held-out set of Polish customer-service calls, 12.1 h, 12,214 utterances.

| model | parameters | WER |
|---|---|---|
| **ours** (Parakeet TDT 0.6B, fine-tuned) | **0.6 B** | **8.3%** |
| OpenAI Whisper large-v3 | 1.55 B | 19.0% |
| shefowl/parakeet-tdt-0.6b-pl (public Polish fine-tune of the same base) | 0.6 B | 22.3% |

- **2.3x fewer errors than Whisper large-v3**, with a model 2.6x smaller.
- **63% fewer errors** than the public Polish Parakeet of the same size.
- **66x faster than real time on a CPU**: the 12.1 hours were transcribed in 11 minutes on 8 threads, no GPU.

**Real GSM network**: 437 utterances played through a mobile phone and a live GSM network into a GSM modem and
back (the loop the GSM models above were measured on).

| direction | ours | Whisper large-v3 |
|---|---|---|
| phone -> modem | 18.3% | 24.1% |
| modem -> phone | 20.1% | 27.5% |

**Public benchmarks** (SpokesBiz validation, Polish conversational speech, 2,714 utterances; the "telephone"
column is the same audio through a simulated telephone channel):

| | clean | telephone |
|---|---|---|
| **ours** | **15.6%** | **26.5%** |
| Whisper large-v3 | 18.9% | 35.1% |
| shefowl/parakeet-tdt-0.6b-pl | 19.9% | 33.7% |

WER on the call-centre set is after inverse text normalisation (numbers, dates and abbreviations written the way the
reference writes them); without it ours is 8.7%. On read, studio-quality speech (FLEURS) the public Polish
Parakeet is slightly better than ours (8.0% vs 9.1%), as you would expect from a model tuned for phone calls.

## Lessons from using it

These come from fine-tuning NVIDIA Parakeet TDT 0.6B on Polish call audio with the presets above.

- **Crosstalk hurts.** A quiet second voice that is not in the transcript (`v5`, 20% of clips) was meant to stop
  the model from transcribing echo after the caller hangs up. It taught the model to drop quiet *real* speech as
  well: 15% more deletions on call-centre audio, 87% more on 30 s windows. `v6` leaves it out. `Crosstalk` is
  still available, but keep `p` low and evaluate on long recordings.
- **Calibrating the channel to measured recordings did not help** (`diabiz` vs `v1`), even though the spectra
  matched better. `v5` and `v6` went back to the `v1` channel.
- **Speed up, don't slow down.** Read and TTS speech is clearly slower than people on the phone (about x1.28 in
  our measurement). That is why `v6` perturbs speed only upwards (`faster_only`, x1.0-1.15).
- **Ringback lead-ins** exist because outbound-call recordings often start while the line is still ringing, and
  the model must output nothing for that part.
- **Use the `channel` preset for test sets.** It doesn't change speed or padding, so error analysis stays aligned
  with the original timings.

## Development

```bash
pip install -e ".[dev]"
pytest            # codec tests are skipped when ffmpeg / sox are missing
ruff check src tests
```

Layout: `core.py` (transforms, composition, distributions), `codecs.py`, `level.py`, `timing.py`, `noise.py`,
`filters.py`, `network.py`, `telephony.py`, `gsm.py`, `nam_channel.py`, `banks.py`, `cli.py`.

## License

Apache License 2.0, see [LICENSE](LICENSE).
