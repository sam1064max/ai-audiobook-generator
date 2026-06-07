"""
Chatterbox-Turbo TTS runner.

Uses Resemble AI's ChatterboxTurboTTS. Targets a senior engineering
lecturer style: stable pacing, low exaggeration, long-form-friendly.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch

from .utils import (
    Chapter,
    EngineStats,
    audio_duration,
    ensure_dir,
    get_logger,
    sanitize_filename,
)


log = get_logger("chatterbox")

DEFAULT_EXAGGERATION = 0.30  # Low, controlled
DEFAULT_CFG_WEIGHT = 0.40    # Stability over expressiveness
DEFAULT_TEMPERATURE = 0.7
SAMPLE_RATE_TURBO = 24000


@dataclass
class ChatterboxConfig:
    exaggeration: float = DEFAULT_EXAGGERATION
    cfg_weight: float = DEFAULT_CFG_WEIGHT
    temperature: float = DEFAULT_TEMPERATURE
    speed: float = 1.0


class ChatterboxRunner:
    """Lazy-loaded Chatterbox-Turbo wrapper."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        config: ChatterboxConfig | None = None,
    ):
        self.cache_dir = cache_dir or (Path.home() / ".cache" / "ai_audiobook" / "chatterbox")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or ChatterboxConfig()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            log.info("Loading ChatterboxTurboTTS (CPU mode, this may take a moment)...")
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            self._model = ChatterboxTurboTTS.from_pretrained(
                device="cpu",
            )
        return self._model

    def synthesize(
        self,
        text: str,
        audio_prompt_path: Path | str | None = None,
    ) -> tuple[np.ndarray, int]:
        """Synthesize a single text chunk with stable long-form settings."""
        kwargs = dict(
            text=text,
            exaggeration=self.config.exaggeration,
            cfg_weight=self.config.cfg_weight,
            temperature=self.config.temperature,
        )
        if audio_prompt_path is not None:
            kwargs["audio_prompt_path"] = str(audio_prompt_path)
        wav = self.model.generate(**kwargs)
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().float().numpy()
        return np.asarray(wav, dtype=np.float32).reshape(-1), SAMPLE_RATE_TURBO

    def render_chapter(
        self,
        chapter: Chapter,
        out_dir: Path,
        audio_prompt_path: Path | str | None = None,
    ) -> Path:
        """Render a single Chapter to a WAV file in out_dir."""
        ensure_dir(out_dir)
        filename = f"{chapter.index:02d}_{sanitize_filename(chapter.title)}.wav"
        path = out_dir / filename
        if path.exists() and path.stat().st_size > 0:
            log.info("Skipping (cached): %s", path.name)
            chapter.audio_path = path
            chapter.duration_sec = audio_duration(path)
            return path
        log.info(
            "Chatterbox: rendering chapter %02d '%s' (%d words)",
            chapter.index,
            chapter.title,
            chapter.word_count,
        )
        t0 = time.perf_counter()
        text = f"{chapter.title}. {chapter.text}"
        samples, sr = self.synthesize(text, audio_prompt_path=audio_prompt_path)
        elapsed = time.perf_counter() - t0
        if sr != SAMPLE_RATE_TURBO:
            samples, sr = _resample(samples, sr, SAMPLE_RATE_TURBO)
        sf.write(str(path), samples, sr, subtype="PCM_16")
        duration = audio_duration(path)
        chapter.audio_path = path
        chapter.duration_sec = duration
        chapter.generation_sec = elapsed
        log.info(
            "Chatterbox: %s -> %.2fs audio in %.2fs (RTF %.2f)",
            path.name,
            duration,
            elapsed,
            duration / max(elapsed, 1e-6),
        )
        return path


def _resample(audio: np.ndarray, sr_in: int, sr_out: int) -> tuple[np.ndarray, int]:
    if sr_in == sr_out:
        return audio, sr_in
    from scipy.signal import resample
    target_len = int(len(audio) * sr_out / sr_in)
    return resample(audio, target_len).astype(np.float32), sr_out


def generate_all(
    chapters: list[Chapter],
    out_dir: Path,
    audio_prompt_path: Path | str | None = None,
    config: ChatterboxConfig | None = None,
) -> EngineStats:
    """Generate audio for every chapter using Chatterbox-Turbo."""
    runner = ChatterboxRunner(config=config)
    chapters_dir = ensure_dir(out_dir / "chapters")
    stats = EngineStats(engine="chatterbox", voice="default")
    stats.voice = f"chatterbox-turbo (ex={runner.config.exaggeration}, cfg={runner.config.cfg_weight})"

    for ch in chapters:
        try:
            runner.render_chapter(ch, chapters_dir, audio_prompt_path=audio_prompt_path)
        except Exception as exc:  # noqa: BLE001
            log.error("Chatterbox failed on chapter %02d '%s': %s", ch.index, ch.title, exc)
            raise
        stats.chapters.append(ch.to_dict())
        stats.total_chapters += 1
        stats.total_words += ch.word_count
        stats.total_duration_sec += ch.duration_sec
        stats.total_generation_sec += ch.generation_sec

    log.info(
        "Chatterbox finished: %d chapters, %.2fs audio in %.2fs (RTF %.2f)",
        stats.total_chapters,
        stats.total_duration_sec,
        stats.total_generation_sec,
        stats.realtime_factor,
    )
    return stats
