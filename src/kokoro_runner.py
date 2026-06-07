"""
Kokoro TTS runner.

Loads the Kokoro-82M ONNX model and generates per-chapter WAV files.

Voice selection follows the spec priority:
  am_michael > af_sarah > am_adam > af_nicole
"""

from __future__ import annotations

import os
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf

from .utils import (
    SAMPLE_RATE,
    Chapter,
    EngineStats,
    audio_duration,
    ensure_dir,
    get_logger,
    load_chapter_stats,
    sanitize_filename,
    save_chapter_stats,
    timer,
)


log = get_logger("kokoro")

VOICE_PRIORITY = ["am_michael", "af_sarah", "am_adam", "af_nicole"]
DEFAULT_VOICE = "am_michael"

# Kokoro-82M v0.19 model + voice embeddings (thewh1teagle/kokoro-onnx releases)
# Note: kokoro-onnx 0.3.x expects voices.json (not voices.bin).
KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/kokoro-v0_19.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files/voices.json"
)
KOKORO_MODEL_NAME = "kokoro-v0_19.onnx"
KOKORO_VOICES_NAME = "voices.json"


@dataclass
class KokoroArtifacts:
    """Paths to Kokoro model artifacts (auto-downloaded on first run)."""

    model_path: Path
    voices_path: Path

    def exists(self) -> bool:
        return self.model_path.exists() and self.voices_path.exists()


def _download(url: str, dest: Path) -> None:
    if dest.exists():
        return
    log.info("Downloading %s -> %s", url, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f)
    tmp.replace(dest)


def ensure_kokoro_artifacts(cache_dir: Path) -> KokoroArtifacts:
    """Download Kokoro model files if missing."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    artifacts = KokoroArtifacts(
        model_path=cache_dir / KOKORO_MODEL_NAME,
        voices_path=cache_dir / KOKORO_VOICES_NAME,
    )
    if not artifacts.exists():
        try:
            _download(KOKORO_MODEL_URL, artifacts.model_path)
            _download(KOKORO_VOICES_URL, artifacts.voices_path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to download Kokoro artifacts: {exc}. "
                "Place kokoro-v0_19.onnx and voices.bin manually under "
                f"{cache_dir} and re-run."
            ) from exc
    return artifacts


def select_voice(available: Iterable[str], preference: list[str] | None = None) -> str:
    """Pick the first available voice from the preference list."""
    pref = preference or VOICE_PRIORITY
    available_set = set(available)
    for v in pref:
        if v in available_set:
            return v
    # Fall back to the first available voice
    for v in available:
        return v
    raise RuntimeError("No Kokoro voices are available in the model.")


class KokoroRunner:
    """Lazy-loaded Kokoro engine wrapper."""

    def __init__(self, voice: str | None = None, cache_dir: Path | None = None):
        cache_dir = cache_dir or (Path.home() / ".cache" / "ai_audiobook" / "kokoro")
        self.cache_dir = cache_dir
        self.artifacts = ensure_kokoro_artifacts(self.cache_dir)
        self._kokoro = None
        self._voice = voice  # resolved later based on availability

    @property
    def kokoro(self):  # lazy load to keep startup fast
        if self._kokoro is None:
            log.info("Loading Kokoro model from %s", self.artifacts.model_path)
            from kokoro_onnx import Kokoro
            self._kokoro = Kokoro(
                str(self.artifacts.model_path),
                str(self.artifacts.voices_path),
            )
        return self._kokoro

    @property
    def voice(self) -> str:
        if self._voice is None:
            available = self.kokoro.get_voices()
            log.info("Kokoro voices available: %s", available)
            self._voice = select_voice(available, VOICE_PRIORITY)
            log.info("Selected Kokoro voice: %s", self._voice)
        return self._voice

    def sample_voices(
        self,
        sample_text: str,
        out_dir: Path,
        voices: list[str] | None = None,
    ) -> dict[str, Path]:
        """Generate short sample clips for several voices for A/B selection."""
        out_dir.mkdir(parents=True, exist_ok=True)
        voices = voices or VOICE_PRIORITY
        results: dict[str, Path] = {}
        available = set(self.kokoro.get_voices())
        for v in voices:
            if v not in available:
                log.warning("Voice %s not available; skipping sample", v)
                continue
            samples, sr = self.kokoro.create(sample_text, voice=v, speed=1.0, lang="en-us")
            path = out_dir / f"sample_{v}.wav"
            sf.write(str(path), samples, sr, subtype="PCM_16")
            results[v] = path
            log.info("Kokoro sample: %s -> %s (%.2fs)", v, path, audio_duration(path))
        return results

    def synthesize(self, text: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        """Synthesize a single chunk; returns (audio, sample_rate)."""
        samples, sr = self.kokoro.create(
            text,
            voice=self.voice,
            speed=speed,
            lang="en-us",
        )
        return np.asarray(samples, dtype=np.float32), int(sr)

    def render_chapter(
        self,
        chapter: Chapter,
        out_dir: Path,
        speed: float = 1.0,
    ) -> Path:
        """Render a single Chapter to a WAV file in out_dir and return its path."""
        ensure_dir(out_dir)
        filename = f"{chapter.index:02d}_{sanitize_filename(chapter.title)}.wav"
        path = out_dir / filename
        if path.exists() and path.stat().st_size > 0:
            cached = load_chapter_stats(path)
            if cached:
                chapter.audio_path = path
                chapter.duration_sec = float(cached.get("duration_sec", 0.0))
                chapter.generation_sec = float(cached.get("generation_sec", 0.0))
                log.info(
                    "Skipping (cached): %s (%.2fs, gen %.2fs)",
                    path.name,
                    chapter.duration_sec,
                    chapter.generation_sec,
                )
            else:
                chapter.audio_path = path
                chapter.duration_sec = audio_duration(path)
                chapter.generation_sec = 0.0
                log.info("Skipping (cached, no sidecar): %s", path.name)
            return path
        log.info(
            "Kokoro: rendering chapter %02d '%s' (%d words)",
            chapter.index,
            chapter.title,
            chapter.word_count,
        )
        t0 = time.perf_counter()
        # Add a brief silence between sentence runs by prepending the chapter title
        text = f"{chapter.title}. {chapter.text}"
        samples, sr = self.synthesize(text, speed=speed)
        elapsed = time.perf_counter() - t0
        sf.write(str(path), samples, sr, subtype="PCM_16")
        duration = audio_duration(path)
        chapter.audio_path = path
        chapter.duration_sec = duration
        chapter.generation_sec = elapsed
        save_chapter_stats(path, chapter)
        log.info(
            "Kokoro: %s -> %.2fs audio in %.2fs (RTF %.2f)",
            path.name,
            duration,
            elapsed,
            duration / max(elapsed, 1e-6),
        )
        return path


def generate_all(
    chapters: list[Chapter],
    out_dir: Path,
    voice: str | None = None,
    speed: float = 1.0,
    sample_first: bool = True,
    sample_text: str | None = None,
) -> EngineStats:
    """Generate audio for every chapter using Kokoro."""
    runner = KokoroRunner(voice=voice)
    chapters_dir = ensure_dir(out_dir / "chapters")
    stats = EngineStats(engine="kokoro", voice=runner.voice)

    if sample_first:
        sample_text = sample_text or (
            "Today we are going to dismantle six terms that have become dangerously "
            "interchangeable in our industry: Machine Learning, Artificial Intelligence, "
            "and Generative AI."
        )
        sample_dir = out_dir / "voice_samples"
        runner.sample_voices(sample_text, sample_dir)

    for ch in chapters:
        try:
            runner.render_chapter(ch, chapters_dir, speed=speed)
        except Exception as exc:  # noqa: BLE001
            log.error("Kokoro failed on chapter %02d '%s': %s", ch.index, ch.title, exc)
            raise
        stats.chapters.append(ch.to_dict())
        stats.total_chapters += 1
        stats.total_words += ch.word_count
        stats.total_duration_sec += ch.duration_sec
        stats.total_generation_sec += ch.generation_sec

    log.info(
        "Kokoro finished: %d chapters, %.2fs audio in %.2fs (RTF %.2f)",
        stats.total_chapters,
        stats.total_duration_sec,
        stats.total_generation_sec,
        stats.realtime_factor,
    )
    return stats
