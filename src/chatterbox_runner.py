"""
Chatterbox-Turbo TTS runner.

Uses Resemble AI's ChatterboxTurboTTS. Targets a senior engineering
lecturer style: stable pacing, low exaggeration, long-form-friendly.

Long-form note:
    The model's T3 component early-terminates on inputs much above ~200
    words, hitting the max-new-tokens ceiling well before the speech is
    finished. We work around this by sentence-aware sub-chunking inside
    the runner at a configurable target size and concatenating the
    resulting audio segments. This adds a small amount of inference
    overhead but produces correct-length output.
"""

from __future__ import annotations

import re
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
    load_chapter_stats,
    sanitize_filename,
    save_chapter_stats,
    word_count,
)


log = get_logger("chatterbox")

DEFAULT_EXAGGERATION = 0.30  # Low, controlled
DEFAULT_CFG_WEIGHT = 0.40    # Stability over expressiveness
DEFAULT_TEMPERATURE = 0.7
SAMPLE_RATE_TURBO = 24000
# Chatterbox-Turbo's T3 component truncates outputs on long inputs. Empirically
# ~150 words per inference is a safe upper bound for CPU inference.
DEFAULT_CHUNK_WORDS = 150
INTER_SEGMENT_GAP_SEC = 0.35

SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z\"'\(])")


@dataclass
class ChatterboxConfig:
    exaggeration: float = DEFAULT_EXAGGERATION
    cfg_weight: float = DEFAULT_CFG_WEIGHT
    temperature: float = DEFAULT_TEMPERATURE
    speed: float = 1.0
    chunk_words: int = DEFAULT_CHUNK_WORDS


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

    def _split_into_subchunks(self, text: str) -> list[str]:
        """Split long text into ~chunk_words segments at sentence boundaries."""
        wc = word_count(text)
        if wc <= self.config.chunk_words:
            return [text]
        # Greedy packing of sentences until target is reached
        sentences = SENTENCE_RE.split(text)
        chunks: list[str] = []
        current: list[str] = []
        current_wc = 0
        for s in sentences:
            sw = word_count(s)
            if current_wc + sw > self.config.chunk_words and current:
                chunks.append(" ".join(current).strip())
                current = [s]
                current_wc = sw
            else:
                current.append(s)
                current_wc += sw
        if current:
            chunks.append(" ".join(current).strip())
        return chunks

    def synthesize(
        self,
        text: str,
        audio_prompt_path: Path | str | None = None,
    ) -> tuple[np.ndarray, int]:
        """
        Synthesize text. Long inputs are split at sentence boundaries and
        concatenated with small inter-segment silences.
        """
        subchunks = self._split_into_subchunks(text)
        gap = np.zeros(int(INTER_SEGMENT_GAP_SEC * SAMPLE_RATE_TURBO), dtype=np.float32)
        segments: list[np.ndarray] = []
        for idx, sub in enumerate(subchunks, start=1):
            if len(subchunks) > 1:
                log.info(
                    "  -> sub-chunk %d/%d (%d words)",
                    idx,
                    len(subchunks),
                    word_count(sub),
                )
            kwargs = dict(
                text=sub,
                exaggeration=self.config.exaggeration,
                cfg_weight=self.config.cfg_weight,
                temperature=self.config.temperature,
            )
            if audio_prompt_path is not None:
                kwargs["audio_prompt_path"] = str(audio_prompt_path)
            wav = self.model.generate(**kwargs)
            if isinstance(wav, torch.Tensor):
                wav = wav.detach().cpu().float().numpy()
            seg = np.asarray(wav, dtype=np.float32).reshape(-1)
            if seg.size:
                segments.append(seg)
            if idx < len(subchunks):
                segments.append(gap.copy())
        if not segments:
            return np.zeros(1, dtype=np.float32), SAMPLE_RATE_TURBO
        return np.concatenate(segments), SAMPLE_RATE_TURBO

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
            "Chatterbox: rendering chapter %02d '%s' (%d words)",
            chapter.index,
            chapter.title,
            chapter.word_count,
        )
        t0 = time.perf_counter()
        text = f"{chapter.title}. {chapter.text}"
        subchunks = self._split_into_subchunks(text)
        if len(subchunks) > 1:
            log.info(
                "  -> %d sub-chunks (T3 long-form guard, %d words/chunk)",
                len(subchunks),
                self.config.chunk_words,
            )
        samples, sr = self.synthesize(text, audio_prompt_path=audio_prompt_path)
        elapsed = time.perf_counter() - t0
        if sr != SAMPLE_RATE_TURBO:
            samples, sr = _resample(samples, sr, SAMPLE_RATE_TURBO)
        sf.write(str(path), samples, sr, subtype="PCM_16")
        duration = audio_duration(path)
        chapter.audio_path = path
        chapter.duration_sec = duration
        chapter.generation_sec = elapsed
        save_chapter_stats(path, chapter)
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
