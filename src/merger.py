"""
Audio merging and post-processing.

Responsibilities:
- Concatenate per-chapter WAV files into a single track with small silences.
- Trim leading/trailing silence.
- Loudness-normalize to a target LUFS (default -16 LUFS, podcast standard).
- Apply mild dynamic compression for consistent volume.
- Export as MP3 (and optionally WAV).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import lfilter

from .utils import (
    SAMPLE_RATE,
    TARGET_LUFS,
    audio_duration,
    ensure_dir,
    get_logger,
    normalize_peak,
)


log = get_logger("merger")


CHAPTER_GAP_SEC = 0.6  # Silence between chapters


def _crossfade(a: np.ndarray, b: np.ndarray, fade_samples: int) -> np.ndarray:
    """Linear crossfade between two audio segments."""
    if fade_samples <= 0 or a.size < fade_samples or b.size < fade_samples:
        return np.concatenate([a, b])
    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    head = a.copy()
    head[-fade_samples:] *= fade_out
    tail = b.copy()
    tail[:fade_samples] *= fade_in
    overlap = head[-fade_samples:] + tail[:fade_samples]
    return np.concatenate([head[:-fade_samples], overlap, tail[fade_samples:]])


def _trim_silence(audio: np.ndarray, threshold: float = 0.005) -> np.ndarray:
    """Trim leading and trailing silence below an amplitude threshold."""
    if audio.size == 0:
        return audio
    abs_audio = np.abs(audio)
    nonzero = np.where(abs_audio > threshold)[0]
    if nonzero.size == 0:
        return audio
    start = max(0, nonzero[0] - int(0.05 * SAMPLE_RATE))  # 50 ms head
    end = min(audio.size, nonzero[-1] + int(0.10 * SAMPLE_RATE))  # 100 ms tail
    return audio[start:end]


def _measure_loudness(audio: np.ndarray, sr: int) -> float:
    """Measure integrated loudness in LUFS."""
    meter = pyln.Meter(sr)
    # pyloudnorm expects (samples, channels)
    if audio.ndim == 1:
        chunk = audio.reshape(-1, 1)
    else:
        chunk = audio
    return float(meter.integrated_loudness(chunk))


def _normalize_loudness(
    audio: np.ndarray,
    sr: int,
    target_lufs: float = TARGET_LUFS,
) -> np.ndarray:
    """Normalize audio to a target loudness in LUFS."""
    if audio.size == 0:
        return audio
    if audio.ndim == 1:
        chunk = audio.reshape(-1, 1)
    else:
        chunk = audio
    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(chunk)
    except Exception as exc:  # noqa: BLE001
        log.warning("Loudness measurement failed (%s); using peak normalization", exc)
        return normalize_peak(audio)
    if not np.isfinite(loudness):
        log.warning("Non-finite loudness; using peak normalization")
        return normalize_peak(audio)
    normalized = pyln.normalize.loudness(chunk, loudness, target_lufs)
    if normalized.ndim == 2 and normalized.shape[1] == 1:
        normalized = normalized[:, 0]
    return normalized.astype(np.float32)


def _compress(
    audio: np.ndarray,
    threshold: float = 0.6,
    ratio: float = 3.0,
    attack_ms: float = 5.0,
    release_ms: float = 50.0,
) -> np.ndarray:
    """Simple feed-forward dynamic-range compressor."""
    if audio.size == 0:
        return audio
    sr = SAMPLE_RATE
    attack = np.exp(-1.0 / (sr * (attack_ms / 1000.0)))
    release = np.exp(-1.0 / (sr * (release_ms / 1000.0)))
    abs_sig = np.abs(audio)
    env = np.zeros_like(abs_sig)
    for i in range(1, abs_sig.size):
        coeff = attack if abs_sig[i] > env[i - 1] else release
        env[i] = (1 - coeff) * abs_sig[i] + coeff * env[i - 1]
    gain = np.ones_like(env)
    over = env > threshold
    gain[over] = threshold + (env[over] - threshold) / ratio
    gain[over] /= env[over] + 1e-9
    gain[~over] = 1.0
    return (audio * gain).astype(np.float32)


def _resample_if_needed(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Resample audio to SAMPLE_RATE if needed."""
    if sr == SAMPLE_RATE:
        return audio, sr
    from scipy.signal import resample
    target_len = int(len(audio) * SAMPLE_RATE / sr)
    return resample(audio, target_len).astype(np.float32), SAMPLE_RATE


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV file and resample to the project sample rate."""
    data, sr = sf.read(str(path), always_2d=False, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return _resample_if_needed(data.astype(np.float32), sr)


def merge_wavs(
    wav_paths: Iterable[Path],
    out_path: Path,
    gap_sec: float = CHAPTER_GAP_SEC,
    normalize: bool = True,
    compress_audio: bool = True,
) -> Path:
    """
    Concatenate a sequence of WAV files, optionally applying loudness
    normalization and dynamic-range compression, and write the result.
    """
    paths = [p for p in wav_paths if p and p.exists()]
    if not paths:
        raise FileNotFoundError("No WAV files provided for merging.")

    ensure_dir(out_path.parent)
    gap = np.zeros(int(gap_sec * SAMPLE_RATE), dtype=np.float32)
    segments: list[np.ndarray] = []
    for p in paths:
        audio, _ = _load_wav(p)
        audio = _trim_silence(audio)
        if audio.size == 0:
            continue
        segments.append(audio)
        segments.append(gap.copy())

    if not segments:
        raise ValueError("All input segments are silent.")

    # Concatenate with small crossfades to avoid clicks
    full = segments[0]
    i = 1
    while i < len(segments):
        nxt = segments[i]
        if full.size > 200 and nxt.size > 200:
            full = _crossfade(full, nxt, fade_samples=64)
        else:
            full = np.concatenate([full, nxt])
        i += 1

    if compress_audio:
        log.info("Applying dynamic compression")
        full = _compress(full)

    if normalize:
        log.info("Normalizing loudness to %.1f LUFS", TARGET_LUFS)
        full = _normalize_loudness(full, SAMPLE_RATE)

    full = _trim_silence(full, threshold=0.003)
    full = normalize_peak(full, peak=0.98)
    sf.write(str(out_path), full, SAMPLE_RATE, subtype="PCM_16")
    log.info("Wrote merged audio: %s (%.2fs)", out_path, audio_duration(out_path))
    return out_path


def to_mp3(wav_path: Path, mp3_path: Path | None = None, bitrate: str = "192k") -> Path:
    """Convert a WAV file to MP3 using pydub (requires ffmpeg)."""
    from pydub import AudioSegment  # imported lazily so unit tests can stub it

    if mp3_path is None:
        mp3_path = wav_path.with_suffix(".mp3")
    ensure_dir(mp3_path.parent)
    audio = AudioSegment.from_wav(str(wav_path))
    audio.export(str(mp3_path), format="mp3", bitrate=bitrate)
    log.info("Wrote MP3: %s", mp3_path)
    return mp3_path


def wav_to_mp3(wav_path: Path, mp3_path: Path | None = None, bitrate: str = "192k") -> Path:
    """Public alias for clarity at the call site."""
    return to_mp3(wav_path, mp3_path=mp3_path, bitrate=bitrate)
