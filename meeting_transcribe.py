#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.15"  # onnxruntime (via faster-whisper) has no cp315 wheels yet; lift once it does
# dependencies = [
#   "faster-whisper>=1.1",
#   "imageio-ffmpeg>=0.5",
#   "soundcard>=0.4.6",
#   "openvino-genai>=2025.1; sys_platform == 'win32'",
# ]
# ///
"""
Transcribe a two-track OBS meeting recording into an LLM-ready transcript,
or (with --record) record your mic and system audio directly and transcribe live.

  Track 1 = your microphone      -> labelled with your name (--me)
  Track 2 = desktop audio        -> other participants ("Remote", or
                                    "Speaker 1/2/..." with --diarize)

A recording with only one audio track is detected automatically and transcribed
in single-track mode: everyone, you included, is labelled "Speaker" (or
"Speaker 1/2/..." with --diarize).

Each track is transcribed separately (locally, no API), then the two are merged
on a shared timeline into:

  <recording>.transcript.md    timestamped, speaker-labelled; give this to the LLM
  <recording>.transcript.json  the same utterances as structured data

Engines (picked automatically; override with --engine):
  whisper.cpp     if whisper-cli is found. Built with Vulkan, it uses AMD/Intel GPUs.
  openvino        if an Intel GPU is found (installed automatically on Windows).
  faster-whisper  otherwise, on the CPU.

Usage
  uv run meeting_transcribe.py ~/Videos/2026-12-02_10-00-00.mkv
  uv run meeting_transcribe.py --watch ~/Videos            # process new recordings as they finish
  uv run meeting_transcribe.py --record                    # no OBS: record + transcribe live, Ctrl+C to stop
  uv run meeting_transcribe.py --diarize rec.mkv            # also split remote voices into Speaker 1/2/...

Uses ffmpeg from PATH if present, otherwise the copy bundled with imageio-ffmpeg
(so nothing needs installing system-wide, e.g. on a locked-down Windows laptop).
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".m4a", ".mka"}
SAMPLE_RATE = 16000
SINGLE_TRACK_LABEL = "Speaker"  # label for a one-track recording, where everyone is mixed together


# --------------------------------------------------------------------------- data


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Utterance:
    start: float
    end: float
    speaker: str
    text: str
    source: str = ""  # "mic", "desktop" or "single"
    words: list[Word] = field(default_factory=list, repr=False)


# --------------------------------------------------------------------------- audio


def run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{res.stderr.strip()[-2000:]}")
    return res.stdout


def ffmpeg_exe() -> str:
    """System ffmpeg if installed, else the static build shipped in the imageio-ffmpeg wheel."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path: Path) -> tuple[int, float]:
    """(number of audio tracks, duration in seconds), read with PyAV (installed with faster-whisper)."""
    import av

    with av.open(str(path)) as c:
        duration = c.duration / av.time_base if c.duration else 0.0
        return len(c.streams.audio), duration


def extract_track(src: Path, track_number: int, dest: Path) -> Path:
    """Extract audio track N (1-based, as OBS numbers them) to 16 kHz mono WAV."""
    run([ffmpeg_exe(), "-nostdin", "-y", "-v", "error", "-i", str(src),
         "-map", f"0:a:{track_number - 1}", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-c:a", "pcm_s16le", str(dest)])
    return dest


def load_wav(path: Path):
    """Read a 16 kHz mono 16-bit WAV (as written by extract_track) into float32 samples."""
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path: Path, audio) -> None:
    import numpy as np

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------- speech detection (shared)
#
# Each track is silent much of the time (you're quiet while others talk), and Whisper
# tends to invent text in silence. So for every engine we find the speech with Silero
# VAD, transcribe only the speech (glued together), then map times back to the recording.


@dataclass
class Piece:
    """A run of speech regions glued together, plus how to map its times back."""
    audio: object                      # np.ndarray of the concatenated speech
    regions: list[tuple[int, int]]     # (start_sample, end_sample) in the original track

    def to_original(self, t: float, is_end: bool = False) -> float:
        """Convert a time inside the glued audio to a time in the original track."""
        sample = t * SAMPLE_RATE
        consumed = 0
        for i, (s, e) in enumerate(self.regions):
            length = e - s
            last = i == len(self.regions) - 1
            if sample < consumed + length or (is_end and sample <= consumed + length) or last:
                return round((s + min(sample - consumed, length)) / SAMPLE_RATE, 2)
            consumed += length
        return 0.0


def speech_pieces(audio, max_piece_seconds: float) -> list[Piece]:
    import numpy as np
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    regions = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=400))
    pieces, current, length = [], [], 0
    limit = int(max_piece_seconds * SAMPLE_RATE)
    for r in regions:
        n = r["end"] - r["start"]
        if current and length + n > limit:
            pieces.append(current)
            current, length = [], 0
        current.append((r["start"], r["end"]))
        length += n
    if current:
        pieces.append(current)
    return [Piece(np.concatenate([audio[s:e] for s, e in p]), p) for p in pieces]


def remap(utts: list[Utterance], piece: Piece) -> list[Utterance]:
    for u in utts:
        u.start, u.end = piece.to_original(u.start), piece.to_original(u.end, is_end=True)
        for w in u.words:
            w.start, w.end = piece.to_original(w.start), piece.to_original(w.end, is_end=True)
    return utts


# --------------------------------------------------------------------------- engines
#
# Every engine turns a 16 kHz float32 array into utterances (times relative to that
# array). Engine-specific knobs live here; everything else is shared.


class Engine:
    name = "base"
    max_piece_seconds = 600.0  # how much glued speech to hand the engine at once

    def transcribe_array(self, audio) -> list[Utterance]:
        raise NotImplementedError

    def transcribe(self, wav: Path, speaker: str, source: str) -> list[Utterance]:
        return self.transcribe_audio(load_wav(wav), speaker, source)

    def transcribe_audio(self, audio, speaker: str, source: str, offset: float = 0.0,
                         quiet: bool = False) -> list[Utterance]:
        """Transcribe the speech in `audio`; `offset` (seconds) is where it starts in the recording."""
        pieces = speech_pieces(audio, self.max_piece_seconds)
        if not quiet:
            total = sum(len(p.audio) for p in pieces) / SAMPLE_RATE
            print(f"  {total / 60:.1f} min of speech found in {len(audio) / SAMPLE_RATE / 60:.1f} min of audio",
                  flush=True)
        out: list[Utterance] = []
        for piece in pieces:
            utts = remap(self.transcribe_array(piece.audio), piece)
            for u in utts:
                u.speaker, u.source = speaker, source
                u.start, u.end = u.start + offset, u.end + offset
                for w in u.words:
                    w.start, w.end = w.start + offset, w.end + offset
                print(f"  [{source}] {fmt_ts(u.start)} {u.text[:70]}", flush=True)
            out.extend(utts)
        return out


class FasterWhisperEngine(Engine):
    """CPU everywhere (NVIDIA GPU if present). No extra downloads besides the model."""
    name = "faster-whisper"
    default_model = "large-v3-turbo"

    def __init__(self, model, device, compute_type, language, prompt, hotwords):
        from faster_whisper import WhisperModel

        model = model or self.default_model
        device = device if device in ("cpu", "cuda") else "auto"
        print(f"Loading faster-whisper model '{model}' ...", flush=True)
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        if self.model.model.device == "cuda":
            # An NVIDIA GPU can be detected even when the CUDA libraries Whisper needs
            # (cuBLAS 12, cuDNN 9) are missing; that only fails once it runs. Test now.
            try:
                import numpy as np
                list(self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")[0])
            except Exception as e:
                if device == "cuda":
                    raise
                print(f"GPU found but unusable ({str(e).splitlines()[0]}); falling back to CPU.", flush=True)
                self.model = WhisperModel(model, device="cpu",
                                          compute_type="auto" if compute_type == "auto" else "int8")
        m = self.model.model
        print(f"Engine: faster-whisper on {m.device.upper()} ({m.compute_type})", flush=True)
        self.kw = dict(language=language, initial_prompt=prompt, hotwords=hotwords)

    def transcribe_array(self, audio):
        segments, _ = self.model.transcribe(
            audio, word_timestamps=True, vad_filter=False,  # VAD already done
            condition_on_previous_text=False, **self.kw)
        out = []
        for seg in segments:
            if seg.text.strip():
                words = [Word(w.start, w.end, w.word) for w in (seg.words or [])]
                out.append(Utterance(seg.start, seg.end, "", seg.text.strip(), "", words))
        return out


class WhisperCppEngine(Engine):
    """whisper.cpp's whisper-cli. Built with Vulkan, it runs on AMD (and Intel) GPUs."""
    name = "whisper.cpp"
    default_model = "large-v3-turbo"
    max_piece_seconds = 1800.0  # each piece is one process launch + model load

    def __init__(self, exe: str, model, device, language, prompt, hotwords, threads):
        self.exe = exe
        self.model_path = self._resolve_model(model or self.default_model)
        self.language = language or "auto"
        # whisper.cpp has no separate hotwords option; fold them into the prompt.
        self.prompt = " ".join(x for x in (prompt, hotwords) if x) or None
        self.no_gpu = device == "cpu"
        self.threads = threads or max(1, min(8, (os.cpu_count() or 4)))
        self._reported = False
        print(f"Engine: whisper.cpp ({exe}) with model {Path(self.model_path).name}", flush=True)

    @staticmethod
    def _resolve_model(model: str) -> str:
        p = Path(model).expanduser()
        if p.suffix == ".bin" and p.exists():
            return str(p)
        from huggingface_hub import hf_hub_download

        fname = model if model.startswith("ggml-") else f"ggml-{model}.bin"
        print(f"Fetching {fname} (first run only) ...", flush=True)
        return hf_hub_download("ggerganov/whisper.cpp", fname)

    def transcribe_array(self, audio):
        with tempfile.TemporaryDirectory(prefix="mtx_cpp_") as tmp:
            wav = Path(tmp) / "speech.wav"
            write_wav(wav, audio)
            cmd = [self.exe, "-m", self.model_path, "-f", str(wav), "-l", self.language,
                   "-ojf", "-of", str(Path(tmp) / "out"), "-mc", "0", "-t", str(self.threads)]
            if self.prompt:
                cmd += ["--prompt", self.prompt]
            if self.no_gpu:
                cmd += ["-ng"]
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            if res.returncode != 0:
                raise RuntimeError(f"whisper-cli failed:\n{res.stderr.strip()[-2000:]}")
            if not self._reported:
                gpus = list(dict.fromkeys(re.findall(r"using (\S+) backend", res.stderr)))
                if gpus:
                    print(f"  whisper.cpp is using the GPU ({', '.join(gpus)})", flush=True)
                else:
                    why = "disabled by --device cpu" if self.no_gpu else \
                        "none found; check this is a Vulkan build and that `vulkaninfo --summary` lists your GPU"
                    print(f"  whisper.cpp is using the CPU (GPU {why})", flush=True)
                self._reported = True
            data = json.loads((Path(tmp) / "out.json").read_text(encoding="utf-8", errors="replace"))
        return parse_whisper_cpp_json(data)


def parse_whisper_cpp_json(data: dict) -> list[Utterance]:
    out = []
    for seg in data.get("transcription", []):
        text = seg.get("text", "").strip()
        if not text:
            continue
        words: list[Word] = []
        for tok in seg.get("tokens", []):
            t = tok.get("text", "")
            off = tok.get("offsets")
            if (t.startswith("[_") and t.endswith("]")) or not off:  # special/timestamp tokens
                continue
            if not words or t.startswith(" "):
                words.append(Word(off["from"] / 1000, off["to"] / 1000, t))
            else:  # sub-word piece: extend the current word
                words[-1].text += t
                words[-1].end = off["to"] / 1000
        o = seg["offsets"]
        out.append(Utterance(o["from"] / 1000, o["to"] / 1000, "", text, "", words))
    return out


class OpenVinoEngine(Engine):
    """Intel's OpenVINO GenAI: runs on Intel iGPUs (and NPUs), installed as a pip package."""
    name = "openvino"
    MODELS = {  # short names -> Intel's pre-converted models on Hugging Face
        "distil-large-v3": "OpenVINO/distil-whisper-large-v3-int8-ov",  # English only, fast
        "large-v3": "OpenVINO/whisper-large-v3-int8-ov",               # multilingual, slower
        "tiny": "OpenVINO/whisper-tiny-int8-ov",
    }

    def __init__(self, model, device, language, prompt, hotwords):
        import openvino_genai as ov_genai

        if not model:
            model = "distil-large-v3" if (language or "en") == "en" else "large-v3"
        model_dir = self._resolve_model(model)
        dev = openvino_device(device)
        cache = Path.home() / ".cache" / "meeting_transcribe" / "ov_cache"
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Loading OpenVINO model '{model}' on {dev} (first load on GPU compiles; later loads are quicker) ...",
              flush=True)
        try:
            self.pipe = ov_genai.WhisperPipeline(str(model_dir), dev, word_timestamps=True, CACHE_DIR=str(cache))
            self.words = True
        except Exception as e:  # some models lack the data needed for word timings
            print(f"  word timestamps unavailable ({str(e).splitlines()[0]}); using segment times", flush=True)
            self.pipe = ov_genai.WhisperPipeline(str(model_dir), dev, CACHE_DIR=str(cache))
            self.words = False
        print(f"Engine: OpenVINO on {dev}", flush=True)
        self.kw = {"task": "transcribe", "return_timestamps": True}
        if language:
            self.kw["language"] = f"<|{language}|>"
        if prompt:
            self.kw["initial_prompt"] = prompt
        if hotwords:
            self.kw["hotwords"] = hotwords

    @classmethod
    def _resolve_model(cls, model: str) -> Path:
        p = Path(model).expanduser()
        if p.is_dir():
            return p
        from huggingface_hub import snapshot_download

        repo = cls.MODELS.get(model, model)
        if "/" not in repo:
            raise SystemExit(f"Unknown OpenVINO model '{model}'. Use one of {sorted(cls.MODELS)}, "
                             "a Hugging Face repo id, or a local folder of an exported model.")
        print(f"Fetching {repo} (first run only) ...", flush=True)
        return Path(snapshot_download(repo))

    def transcribe_array(self, audio):
        res = self.pipe.generate(audio, word_timestamps=self.words, **self.kw)
        words = [Word(w.start_ts, w.end_ts, " " + w.word.strip()) for w in (getattr(res, "words", None) or [])]
        out = []
        chunks = list(res.chunks or [])
        for i, ch in enumerate(chunks):
            text = ch.text.strip()
            if not text:
                continue
            end = ch.end_ts
            if not end or end <= ch.start_ts:  # open-ended last segment: run to next one / end of audio
                end = chunks[i + 1].start_ts if i + 1 < len(chunks) else len(audio) / SAMPLE_RATE
            mine = [w for w in words if ch.start_ts - 0.05 <= w.start < end + 0.05]
            out.append(Utterance(ch.start_ts, end, "", text, "", mine))
        return out


def openvino_device(requested: str) -> str:
    import openvino as ov

    available = ov.Core().available_devices
    if requested and requested not in ("auto", "cpu", "cuda"):
        return requested.upper()  # e.g. --device gpu / npu
    if requested == "cpu":
        return "CPU"
    return "GPU" if any(d.startswith("GPU") for d in available) else "CPU"


def find_whisper_cpp(explicit: str | None) -> str | None:
    candidates = [explicit, os.environ.get("WHISPER_CPP"), shutil.which("whisper-cli")]
    here = Path(__file__).resolve().parent
    for sub in ("whisper.cpp/build/bin", "whisper.cpp/build/bin/Release", "whisper-bin", "."):
        for name in ("whisper-cli", "whisper-cli.exe"):
            candidates.append(str(here / sub / name))
    for c in candidates:
        if c and Path(c).expanduser().is_file():
            return str(Path(c).expanduser())
    if explicit:
        raise SystemExit(f"whisper-cli not found at {explicit}")
    return None


def openvino_has_gpu() -> bool:
    try:
        import openvino as ov
        return any(d.startswith("GPU") for d in ov.Core().available_devices)
    except Exception:
        return False


def make_engine(args) -> Engine:
    language = None if args.language == "auto" else args.language
    engine = args.engine
    exe = find_whisper_cpp(args.whisper_cpp) if engine in ("auto", "whisper.cpp") else None
    if engine == "auto":
        if exe:
            engine = "whisper.cpp"
        elif openvino_has_gpu():
            engine = "openvino"
        else:
            engine = "faster-whisper"
    if engine == "whisper.cpp":
        if not exe:
            raise SystemExit("--engine whisper.cpp needs whisper-cli: pass --whisper-cpp PATH or set WHISPER_CPP.")
        return WhisperCppEngine(exe, args.model, args.device, language, args.prompt, args.hotwords, args.threads)
    if engine == "openvino":
        try:
            return OpenVinoEngine(args.model, args.device, language, args.prompt, args.hotwords)
        except ImportError:
            raise SystemExit("--engine openvino needs openvino-genai: `uv run --with openvino-genai ...`")
    return FasterWhisperEngine(args.model, args.device, args.compute_type, language, args.prompt, args.hotwords)


# --------------------------------------------------------------------------- diarization (optional)
# NVIDIA Nemotron 3 Diarization (up to 8 speakers), run on the CPU through a community ONNX
# export. The code below is a trimmed port of that export's diarize.py
# (Copyright 2026 Joost Helfers, OpenMDW-1.1, see LICENSE-OpenMDW-1.1); keep the two in step.

NEMOTRON_REPO = "wannaphong/Nemotron-3-Diarization-ONNX"
NEMOTRON_REVISION = "fd1c2b082a83ea1ae82779ca30d165bd383c0eb6"  # pinned: this port mirrors that export
NEMOTRON_FILES = ("preprocessor_core.onnx", "model.int8.onnx", "constants.npz")


def nemotron_files() -> dict[str, str]:
    """Download the diarization model once (~105 MB) and return local paths."""
    from huggingface_hub import hf_hub_download

    return {f: hf_hub_download(NEMOTRON_REPO, f, revision=NEMOTRON_REVISION) for f in NEMOTRON_FILES}


def _sigmoid(x):
    import numpy as np

    z = np.exp(-np.abs(x))  # never overflows
    return np.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def _topk(scores, k: int, axis: int):
    """Indices of the k largest entries, ties toward the lower index."""
    import numpy as np

    return np.take(np.argsort(-scores, axis=axis, kind="stable"), np.arange(k), axis=axis)


class _SpeakerCache:
    """Speaker memory carried between chunks: a FIFO of recent frames plus a compressed cache
    of the most telling frames per speaker (port of Nemotron3DiarizationSpeakerCache)."""

    def __init__(self, c: dict):
        import numpy as np

        self.num_speakers = int(c["num_speakers"])
        self.factor = int(c["subsampling_factor"])
        self.cache_len = int(c["speaker_cache_length"])
        self.num_silence = int(c["speaker_cache_silence_frames_per_speaker"])
        self.score_threshold = float(c["prediction_score_threshold"])
        self.latest_boost = float(c["latest_frames_score_boost"])
        self.silence_embeds = c["silence_embeds"].astype(np.float32)
        self.fifo_len = int(c["fifo_length"])
        self.update_period = int(c["speaker_cache_update_period"])
        budget = self.cache_len // self.num_speakers - self.num_silence
        self.min_positive = math.floor(budget * float(c["min_positive_scores_rate"]))
        self.num_strong = math.floor(budget * float(c["strong_boost_rate"]))
        self.num_weak = math.floor(budget * float(c["weak_boost_rate"]))
        hidden = int(c["hidden_size"])
        self.embeds = np.zeros((1, self.cache_len, hidden), np.float32)
        self.probs = np.zeros((1, self.cache_len, self.num_speakers), np.float32)
        self.fifo = np.zeros((1, self.fifo_len, hidden), np.float32)
        self.n_cache = self.n_fifo = 0
        self.compressed = False

    def get_embeds(self):
        import numpy as np

        return np.concatenate([self.embeds[:, :self.n_cache], self.fifo[:, :self.n_fifo]], axis=1)

    def update(self, chunk_embeds, chunk_logits, n_chunk: int):
        import numpy as np

        b, t, s = chunk_logits.shape
        probs = _sigmoid(chunk_logits).reshape(b, t // self.factor, self.factor, s).mean(axis=2).astype(np.float32)
        start = self.n_cache + self.n_fifo
        fifo = np.concatenate([self.fifo[:, :self.n_fifo], chunk_embeds[:, start:start + n_chunk]], axis=1)
        n = fifo.shape[1]
        popped = 0 if n <= self.fifo_len else min(max(self.update_period, n - self.fifo_len), n)
        if popped:
            fifo_probs = probs[:, self.n_cache:self.n_cache + n]
            stored = self.probs[:, :self.n_cache] if self.compressed else probs[:, :self.n_cache]
            embeds = np.concatenate([self.embeds[:, :self.n_cache], fifo[:, :popped]], axis=1)
            cprobs = np.concatenate([stored, fifo_probs[:, :popped]], axis=1)
            fifo = fifo[:, popped:]
            if embeds.shape[1] > self.cache_len:
                embeds, cprobs = self._compress(embeds, cprobs)
                self.compressed = True
            self.n_cache = embeds.shape[1]
            self.embeds[:, :self.n_cache] = embeds
            self.probs[:, :self.n_cache] = cprobs
        self.n_fifo = fifo.shape[1]
        self.fifo[:, :self.n_fifo] = fifo

    def _boost(self, scores, k: int, boost: float):
        import numpy as np

        if k <= 0:
            return scores
        idx = _topk(scores, k, axis=1)
        scores = scores.copy()
        np.put_along_axis(scores, idx, np.take_along_axis(scores, idx, axis=1) + boost, axis=1)
        return scores

    def _compress(self, embeds, probs):
        import numpy as np

        b, n, s = probs.shape
        th = self.score_threshold
        log_p = np.log(np.clip(probs, th, None))
        log_q = np.log(np.clip(1.0 - probs, th, None))
        scores = log_p - log_q + log_q.sum(axis=-1, keepdims=True) - math.log(0.5)
        speech = probs > 0.5
        scores = np.where(speech, scores, -np.inf)
        positive = scores > 0
        enough = positive.sum(axis=1, keepdims=True) >= self.min_positive
        scores = np.where(~positive & speech & enough, -np.inf, scores)
        scores[:, self.cache_len:] += self.latest_boost
        scores = self._boost(scores, self.num_strong, -2.0 * math.log(0.5))
        scores = self._boost(scores, self.num_weak, -math.log(0.5))
        scores = np.pad(scores, ((0, 0), (0, self.num_silence), (0, 0)), constant_values=np.inf)
        embeds = np.concatenate([embeds, np.broadcast_to(self.silence_embeds.reshape(1, 1, -1), (b, 1, embeds.shape[-1]))], axis=1)
        probs = np.pad(probs, ((0, 0), (0, 1), (0, 0)))
        n_scored = n + self.num_silence
        sentinel = n_scored * s
        flat = scores.transpose(0, 2, 1).reshape(b, -1)
        idx = _topk(flat, self.cache_len, axis=1)
        idx = np.where(np.take_along_axis(flat, idx, axis=1) == -np.inf, sentinel, idx)
        idx = np.sort(idx, axis=1)
        frames = np.where(idx == sentinel, n, np.minimum(idx % n_scored, n))
        rows = np.arange(b)[:, None]
        return embeds[rows, frames], probs[rows, frames]


def _log_mel(preprocessor, audio):
    """128-bin log-mel at 10 ms hops, in ~60 s windows so memory stays flat on long files."""
    import numpy as np

    hop, n_fft, window = 160, 512, 6000
    n = len(audio)
    total = 1 + n // hop
    mel = np.empty((1, total, 128), np.float32)
    start = 0
    while start < total:
        end = min(start + window, total)
        raw_start = start * hop - n_fft // 2
        raw_end = (end - 1) * hop - n_fft // 2 + n_fft
        real_start = max(0, raw_start - 1)  # one real sample of lookback for preemphasis
        real_end = max(real_start, min(n, raw_end))
        seg = audio[real_start:real_end]
        if raw_start - 1 >= 0:
            pre = seg[1:] - 0.97 * seg[:-1]
            content_start = raw_start
        else:  # recording start: first sample kept as-is
            pre = seg.copy()
            pre[1:] -= 0.97 * seg[:-1]
            content_start = 0
        pre = np.pad(pre, (content_start - raw_start, raw_end - real_end))
        (chunk,) = preprocessor.run(None, {"preemphasized": pre[None, :].astype(np.float32)})
        mel[:, start:end] = chunk[:, :end - start]
        start = end
    mel[:, -1, :] = 0.0  # the reference masks the trailing frame
    return mel


def diarize(wav: Path) -> list[tuple[float, float, str]]:
    """Return [(start, end, label)] speaker turns for the desktop (or only) track."""
    import numpy as np
    import onnxruntime as ort

    files = nemotron_files()
    print("Diarizing (identifying distinct voices) ...", flush=True)
    cpu = ["CPUExecutionProvider"]
    preprocessor = ort.InferenceSession(files["preprocessor_core.onnx"], providers=cpu)
    model = ort.InferenceSession(files["model.int8.onnx"], providers=cpu)
    c = dict(np.load(files["constants.npz"]))
    factor, chunk_len, right = int(c["subsampling_factor"]), int(c["chunk_length"]), int(c["chunk_right_context"])

    mel = _log_mel(preprocessor, load_wav(wav))
    n_mel = mel.shape[1]
    n_embeds = -(-n_mel // factor)
    cache = _SpeakerCache(c)
    logits = []
    for s in range(0, n_embeds, chunk_len):  # 30.4 s chunks; the cache carries speakers across them
        e = min(s + chunk_len, n_embeds)
        mel_s, mel_e = s * factor, min((e + right) * factor, n_mel)
        context = cache.get_embeds()
        out, embeds = model.run(None, {
            "chunk_mel": mel[:, mel_s:mel_e],
            "chunk_mel_length": np.array(max(min(mel_e, n_mel - 1) - mel_s, 0), np.int64),
            "context_embeds": context,
            "context_length": np.array(context.shape[1], np.int64),
        })
        cache.update(embeds, out, e - s)
        logits.append(out[:, context.shape[1] * factor:(context.shape[1] + e - s) * factor])
    if not logits:
        return []
    active = _sigmoid(np.concatenate(logits, axis=1)[0, :n_mel]) > 0.5  # (10 ms frames, speakers)

    # Speaker slots are already in order of first appearance; label the used ones Speaker 1, 2...
    edges = np.diff(np.pad(active.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    turns, names = [], {}
    for spk in range(active.shape[1]):
        for a, b in zip(np.nonzero(edges[:, spk] == 1)[0], np.nonzero(edges[:, spk] == -1)[0]):
            turns.append((a * 0.01, b * 0.01, spk))
    turns.sort()
    for _, _, spk in turns:
        names.setdefault(spk, f"Speaker {len(names) + 1}")
    return [(a, b, names[spk]) for a, b, spk in turns]


def speaker_at(start: float, end: float, turns: list[tuple[float, float, str]], default: str) -> str:
    best, best_overlap, best_dist = default, 0.0, float("inf")
    mid = (start + end) / 2
    for t0, t1, label in turns:
        overlap = min(end, t1) - max(start, t0)
        if overlap > best_overlap:
            best, best_overlap = label, overlap
        elif best_overlap == 0:
            dist = 0 if t0 <= mid <= t1 else min(abs(mid - t0), abs(mid - t1))
            if dist < best_dist:
                best, best_dist = label, dist
    return best


def split_by_speaker(utts: list[Utterance], turns, default: str) -> list[Utterance]:
    """Re-split Whisper segments at word level wherever the diarized speaker changes."""
    out: list[Utterance] = []
    for u in utts:
        if not u.words:
            u.speaker = speaker_at(u.start, u.end, turns, default)
            out.append(u)
            continue
        cur: Utterance | None = None
        for w in u.words:
            spk = speaker_at(w.start, w.end, turns, default)
            if cur is None or spk != cur.speaker:
                if cur:
                    out.append(cur)
                cur = Utterance(w.start, w.end, spk, "", u.source, [])
            cur.words.append(w)
            cur.end = w.end
        if cur:
            out.append(cur)
    for u in out:
        if u.words:
            u.text = "".join(w.text for w in u.words).strip()
    return [u for u in out if u.text]


# --------------------------------------------------------------------------- merging


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def drop_bleed(mic: list[Utterance], desktop: list[Utterance], threshold: float = 0.6,
               quiet: bool = False) -> list[Utterance]:
    """
    If you're on speakers instead of headphones, your mic also picks up the other
    people, so their words appear twice. Drop mic utterances that closely match
    what the desktop track says at the same moment.
    """
    kept, dropped = [], 0
    for m in mic:
        nearby = " ".join(d.text for d in desktop if d.start < m.end + 2 and d.end > m.start - 2)
        a, b = _norm(m.text), _norm(nearby)
        if a and b:
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            # share of the mic text found in the desktop text
            matched = sum(blk.size for blk in sm.get_matching_blocks())
            if matched / len(a) >= threshold:
                dropped += 1
                continue
        kept.append(m)
    if dropped and not quiet:
        print(f"Removed {dropped} mic segment(s) that were echoes of desktop audio.", flush=True)
    return kept


def build_turns(utts: list[Utterance], max_gap: float = 4.0, max_len: float = 60.0) -> list[Utterance]:
    """Merge consecutive same-speaker utterances into paragraphs (fewer tokens, easier reading)."""
    turns: list[Utterance] = []
    for u in sorted(utts, key=lambda x: (x.start, x.end)):
        last = turns[-1] if turns else None
        if (last and last.speaker == u.speaker and u.start - last.end <= max_gap
                and u.start - last.start <= max_len):
            last.text = f"{last.text} {u.text}"
            last.end = max(last.end, u.end)
        else:
            turns.append(Utterance(u.start, u.end, u.speaker, u.text, u.source))
    return turns


# --------------------------------------------------------------------------- output


def fmt_ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_markdown(recording: Path, turns: list[Utterance], me: str, remote_speakers: list[str],
                    diarized: bool, duration: float, single: bool = False,
                    recorded: dt.datetime | None = None) -> str:
    recorded = recorded or dt.datetime.fromtimestamp(recording.stat().st_mtime - duration)
    if single:
        who, source = ("participants, including the person who recorded this meeting",
                       "a single mixed audio track")
    else:
        who, source = "other participants", "desktop audio"
    if diarized:
        others = ", ".join(remote_speakers) or "none detected"
        remote_note = (f"{others}: {who}, from {source}. Labels come from "
                       "voice clustering; real names are unknown, so infer them from context "
                       "if needed. Labels can occasionally be wrong for short interjections.")
    else:
        label = remote_speakers[0] if remote_speakers else (SINGLE_TRACK_LABEL if single else "Remote")
        remote_note = (f"{label}: all {who} ({source}). Several different "
                       "people may share this label; use context to tell them apart.")
    speakers = [] if single else [f"  - {me}: the person who recorded this meeting (their microphone)."]

    lines = [
        f"# Meeting transcript: {recording.stem}",
        "",
        f"- Recorded: {recorded:%Y-%m-%d %H:%M}",
        f"- Duration: {fmt_ts(duration)}",
        f"- Speakers:",
        *speakers,
        f"  - {remote_note}",
        "- Format: `[HH:MM:SS] Speaker: text`, timestamps measured from the start of the recording.",
        "- Automatically transcribed: expect occasional misheard words, especially names and jargon.",
        "",
        "---",
        "",
    ]
    for t in turns:
        lines.append(f"[{fmt_ts(t.start)}] {t.speaker}: {t.text}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- pipeline


def process(recording: Path, args, transcriber: Engine) -> Path:
    recording = recording.expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else recording.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{recording.stem}.transcript.md"
    json_path = out_dir / f"{recording.stem}.transcript.json"

    n, duration = probe(recording)
    # One track: everyone (you included) is mixed together, so there's no mic/desktop split.
    single = n == 1
    needed = max(args.mic_track, args.desktop_track)
    if not single and n < needed:
        raise RuntimeError(
            f"{recording.name} has {n} audio track(s), need at least {needed}. In OBS: "
            "Settings > Output > Recording, set Output Mode to Advanced, tick Audio Tracks 1 and 2, "
            "and record to MKV or MP4 (not FLV).")

    print(f"\n=== {recording.name} ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="mtx_") as tmp:
        if single:
            print(f"Only 1 audio track: single-track mode. All speech is labelled '{SINGLE_TRACK_LABEL}' "
                  "(--me, --others, --mic-track and --desktop-track are not used).", flush=True)
            track, label, source = 1, SINGLE_TRACK_LABEL, "single"
            mic = []
        else:
            track, label, source = args.desktop_track, args.others, "desktop"
            mic_wav = extract_track(recording, args.mic_track, Path(tmp) / "mic.wav")
            print(f"Transcribing track {args.mic_track} (mic -> {args.me}) ...", flush=True)
            mic = transcriber.transcribe(mic_wav, args.me, "mic")

        desk_wav = extract_track(recording, track, Path(tmp) / f"{source}.wav")
        print(f"Transcribing track {track} ({source} -> {label}) ...", flush=True)
        desktop = transcriber.transcribe(desk_wav, label, source)

        if args.diarize:
            turns = diarize(desk_wav)
            desktop = split_by_speaker(desktop, turns, default=label)

    write_outputs(recording, md_path, json_path, mic, desktop, args, duration, single)
    print(f"Wrote {md_path}", flush=True)
    return md_path


def write_outputs(recording: Path, md_path: Path, json_path: Path, mic: list[Utterance],
                  desktop: list[Utterance], args, duration: float, single: bool,
                  recorded: dt.datetime | None = None, quiet: bool = False) -> None:
    if mic and not args.keep_echo:
        mic = drop_bleed(mic, desktop, quiet=quiet)

    remote_speakers = sorted({u.speaker for u in desktop},
                             key=lambda s: (len(s), s))  # Speaker 2 before Speaker 10
    turns = build_turns(mic + desktop)

    md_path.write_text(render_markdown(recording, turns, args.me, remote_speakers,
                                       args.diarize, duration, single, recorded), encoding="utf-8")
    json_path.write_text(json.dumps({
        "recording": str(recording),
        "duration_seconds": round(duration, 2),
        "mode": "single-track" if single else "two-track",
        "speakers": {"me": None if single else args.me, "remote": remote_speakers},
        "utterances": [{k: (round(v, 2) if isinstance(v, float) else v)
                        for k, v in asdict(u).items() if k != "words"} for u in turns],
    }, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- live recording (no OBS)
#
# Records your mic and the system audio (whatever your speakers/headset play) straight
# from the sound devices, and transcribes while the meeting is still going: whenever a
# track has enough new audio, it's cut at a pause, transcribed, and the transcript file
# is rewritten. On Ctrl+C the rest is transcribed and both tracks are saved as one
# two-track .mka (track 1 = mic, track 2 = desktop), so it can be re-run later.

LIVE_BLOCK = SAMPLE_RATE // 2       # capture in 0.5 s blocks
LIVE_MIN_CHUNK = 30 * SAMPLE_RATE   # wait for this much new audio before transcribing
LIVE_MAX_CHUNK = 120 * SAMPLE_RATE  # cut here even without a pause (someone talks nonstop)


def soundcard_module():
    try:
        import soundcard
    except Exception as e:  # on Linux this also fails when PulseAudio/PipeWire's libpulse is missing
        sys.exit(f"Recording needs the soundcard package and a working sound system: {e}")
    count_audio_glitches()
    return soundcard


GLITCH_WARNING = "SoundcardRuntimeWarning"  # soundcard's "data discontinuity in recording" (WASAPI dropped frames)
glitch_counts: dict[str, int] = {}          # recording thread name -> number of glitches


def count_audio_glitches() -> None:
    """Count soundcard's per-block discontinuity warnings instead of printing one for each (hundreds per meeting)."""
    previous = warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        if category.__name__ == GLITCH_WARNING:
            name = threading.current_thread().name
            glitch_counts[name] = glitch_counts.get(name, 0) + 1
        else:
            previous(message, category, filename, lineno, file, line)

    warnings.showwarning = show


def list_devices() -> None:
    sc = soundcard_module()
    print("Microphones (--mic NAME):")
    for m in sc.all_microphones():
        print(f"  {m.name}")
    print("Speakers (--speaker NAME; what they play is recorded as desktop audio):")
    for s in sc.all_speakers():
        print(f"  {s.name}")
    print(f"Defaults: mic '{sc.default_microphone().name}', speaker '{sc.default_speaker().name}'")


class LiveTrack:
    """One capture device, recorded on its own thread into a WAV file and a queue of blocks."""

    def __init__(self, device, wav: Path, name: str):
        import queue

        self.device, self.wav = device, wav
        self.blocks: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.error: Exception | None = None
        self.frames = 0
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)

    def _run(self) -> None:
        import numpy as np

        try:
            with wave.open(str(self.wav), "wb") as wf, \
                    self.device.recorder(samplerate=SAMPLE_RATE, channels=1) as rec:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(SAMPLE_RATE)
                while not self.stop.is_set():
                    block = rec.record(numframes=LIVE_BLOCK).reshape(-1).astype(np.float32)
                    # wave rewrites the header on every write, so the file stays readable after a crash
                    wf.writeframes((np.clip(block, -1.0, 1.0) * 32767).astype("<i2").tobytes())
                    self.frames += len(block)
                    self.blocks.put(block)
        except Exception as e:
            self.error = e


def find_cut(audio, final: bool = False) -> int:
    """How many samples of new audio to transcribe now, ending at a pause so no word is split (0 = wait)."""
    n = len(audio)
    if final:
        return n
    if n < LIVE_MIN_CHUNK:
        return 0
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    regions = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=400))
    if not regions:
        return n - SAMPLE_RATE  # only silence; keep the last second in case speech is starting
    if regions[-1]["end"] < n:
        return regions[-1]["end"]  # quiet right now: cut after the last speech
    pauses = [a["end"] for a, b in zip(regions, regions[1:]) if b["start"] > a["end"]]
    if pauses:
        return pauses[-1]
    return n if n >= LIVE_MAX_CHUNK else 0


def record_live(args, transcriber: Engine) -> Path:
    import numpy as np

    if args.diarize:
        nemotron_files()  # download now, not after the meeting
    sc = soundcard_module()
    mic_dev = sc.get_microphone(args.mic) if args.mic else sc.default_microphone()
    speaker = sc.get_speaker(args.speaker) if args.speaker else sc.default_speaker()
    desk_dev = sc.get_microphone(speaker.name, include_loopback=True)

    started = dt.datetime.now()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{started:%Y-%m-%d %H-%M-%S}"
    recording = out_dir / f"{stem}.mka"
    md_path = out_dir / f"{stem}.transcript.md"
    json_path = out_dir / f"{stem}.transcript.json"

    tracks = {"mic": LiveTrack(mic_dev, out_dir / f"{stem}.mic.wav", "mic"),
              "desktop": LiveTrack(desk_dev, out_dir / f"{stem}.desktop.wav", "desktop")}
    labels = {"mic": args.me, "desktop": args.others}
    pending = {k: np.zeros(0, dtype=np.float32) for k in tracks}  # captured, not yet transcribed
    done = {k: 0 for k in tracks}                                  # samples already transcribed
    utts: dict[str, list[Utterance]] = {k: [] for k in tracks}

    def step(final: bool = False) -> bool:
        changed = False
        for k, t in tracks.items():
            blocks = []
            while not t.blocks.empty():
                blocks.append(t.blocks.get())
            if blocks:
                pending[k] = np.concatenate([pending[k], *blocks])
            cut = find_cut(pending[k], final)
            if cut:
                new = transcriber.transcribe_audio(pending[k][:cut], labels[k], k,
                                                   offset=done[k] / SAMPLE_RATE, quiet=True)
                utts[k] += new
                pending[k], done[k] = pending[k][cut:], done[k] + cut
                changed = True
        return changed

    def write(quiet: bool) -> None:
        duration = max(t.frames for t in tracks.values()) / SAMPLE_RATE
        write_outputs(recording, md_path, json_path, utts["mic"], utts["desktop"], args,
                      duration, False, started, quiet)

    print(f"\nRecording mic '{mic_dev.name}' -> {args.me}", flush=True)
    print(f"Recording desktop '{desk_dev.name}' -> {args.others}", flush=True)
    print(f"Transcript updates as you go: {md_path}\nPress Ctrl+C to stop.", flush=True)
    # shortcut: tracks are aligned by start time only; fine for meeting-length recordings,
    # add drift correction if mic and desktop ever disagree by more than a second or two.
    for t in tracks.values():
        t.thread.start()
    try:
        while True:
            failed = [(k, t.error) for k, t in tracks.items() if t.error]
            if failed:
                for k, e in failed:
                    print(f"!! {k} recording stopped: {e}", file=sys.stderr, flush=True)
                break
            if step():
                write(quiet=True)
            time.sleep(2)
    except KeyboardInterrupt:
        pass

    print("\nStopping; transcribing the rest (Ctrl+C again aborts, the .wav files are kept) ...", flush=True)
    for t in tracks.values():
        t.stop.set()
    for t in tracks.values():
        t.thread.join(timeout=5)
    if glitch_counts:
        summary = ", ".join(f"{k}: {n}" for k, n in sorted(glitch_counts.items()))
        print(f"Note: the sound system dropped audio frames ({summary} glitches); "
              "timestamps may drift by a few milliseconds.", flush=True)
    step(final=True)

    if args.diarize:
        try:
            turns = diarize(tracks["desktop"].wav)
            utts["desktop"] = split_by_speaker(utts["desktop"], turns, default=args.others)
        except Exception as e:  # keep the transcript even if diarization fails
            print(f"!! diarization failed, keeping '{args.others}' labels: {e}", file=sys.stderr, flush=True)

    try:
        run([ffmpeg_exe(), "-nostdin", "-y", "-v", "error",
             "-i", str(tracks["mic"].wav), "-i", str(tracks["desktop"].wav),
             "-map", "0:a", "-map", "1:a", "-c:a", "flac", str(recording)])
        for t in tracks.values():
            t.wav.unlink()
        print(f"Saved audio to {recording}", flush=True)
    except Exception as e:
        print(f"!! couldn't save {recording.name}, keeping the .wav files: {e}", file=sys.stderr, flush=True)

    write(quiet=False)
    print(f"Wrote {md_path}", flush=True)
    return md_path


def watch(folder: Path, args, transcriber: Engine, settle: float = 30.0, interval: float = 10.0):
    """Poll an OBS output folder; transcribe each new recording once it stops growing."""
    folder = folder.expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser() if args.out_dir else folder
    print(f"Watching {folder} for new recordings (Ctrl+C to stop) ...", flush=True)
    sizes: dict[Path, int] = {}
    failed: set[Path] = set()
    while True:
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in VIDEO_EXTS or f in failed:
                continue
            if (out_dir / f"{f.stem}.transcript.md").exists():
                continue
            st = f.stat()
            stable = sizes.get(f) == st.st_size and time.time() - st.st_mtime > settle
            sizes[f] = st.st_size
            if not stable:
                continue
            try:
                process(f, args, transcriber)
            except Exception as e:  # keep watching even if one file is bad
                print(f"!! {f.name}: {e}", file=sys.stderr, flush=True)
                failed.add(f)
        time.sleep(interval)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="*", type=Path, help="OBS recording(s) to transcribe")
    p.add_argument("--watch", type=Path, metavar="DIR", help="keep running and transcribe new recordings in DIR")
    p.add_argument("--record", action="store_true",
                   help="record your mic and system audio directly (no OBS), transcribing live; Ctrl+C to stop")
    p.add_argument("--mic", metavar="NAME", help="--record: microphone to use (part of its name; default: system default)")
    p.add_argument("--speaker", metavar="NAME", help="--record: output device whose sound is recorded as desktop audio")
    p.add_argument("--list-devices", action="store_true", help="list microphones and speakers for --mic/--speaker")
    p.add_argument("--me", default="Me", help="label for your mic track (default: %(default)s)")
    p.add_argument("--others", default="Remote", help="label for desktop audio without --diarize (default: %(default)s)")
    p.add_argument("--mic-track", type=int, default=1, help="OBS track number of your mic (default: %(default)s)")
    p.add_argument("--desktop-track", type=int, default=2, help="OBS track number of desktop audio (default: %(default)s)")
    p.add_argument("--engine", default="auto", choices=["auto", "whisper.cpp", "openvino", "faster-whisper"],
                   help="auto: whisper.cpp if whisper-cli is found, else OpenVINO if an Intel GPU is found, "
                        "else faster-whisper on CPU")
    p.add_argument("--model", help="model name (defaults per engine: large-v3-turbo for whisper.cpp and "
                                    "faster-whisper, distil-large-v3 for OpenVINO), or a local model path")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "gpu", "npu"],
                   help="cpu forces CPU; gpu/npu pick the OpenVINO device (default: %(default)s)")
    p.add_argument("--whisper-cpp", metavar="PATH", help="path to whisper-cli (or set WHISPER_CPP)")
    p.add_argument("--threads", type=int, help="CPU threads for whisper.cpp")
    p.add_argument("--compute-type", default="auto", help="faster-whisper only, e.g. int8")
    p.add_argument("--language", default="en", help="language code, or 'auto' to detect (default: %(default)s)")
    p.add_argument("--prompt", help="context to prime spelling, e.g. 'Kubernetes, PostgreSQL, OpenSpec, PR review'")
    p.add_argument("--hotwords", help="comma-separated names/terms to bias toward")
    p.add_argument("--diarize", action="store_true", help="split desktop audio into Speaker 1/2/... (up to 8 voices)")
    p.add_argument("--keep-echo", action="store_true", help="don't remove mic segments that duplicate desktop audio")
    p.add_argument("--out-dir", help="where to write transcripts (default: next to the recording; "
                                     "the current folder with --record)")
    args = p.parse_args()

    # Windows consoles/redirects may not be UTF-8; never crash on printing transcript text.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass

    if args.list_devices:
        list_devices()
        return
    if args.record and (args.recordings or args.watch):
        p.error("--record can't be combined with recordings or --watch")
    if not args.recordings and not args.watch and not args.record:
        p.error("give one or more recordings, --watch DIR, or --record")

    transcriber = make_engine(args)
    if args.record:
        record_live(args, transcriber)
        return
    rc = 0
    for rec in args.recordings:
        try:
            process(rec, args, transcriber)
        except Exception as e:
            print(f"!! {rec}: {e}", file=sys.stderr)
            rc = 1
    if args.watch:
        try:
            watch(args.watch, args, transcriber)
        except KeyboardInterrupt:
            pass
    sys.exit(rc)


if __name__ == "__main__":
    main()
