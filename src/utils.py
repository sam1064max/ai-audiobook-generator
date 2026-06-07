"""
Shared utilities for the audiobook generation pipeline.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import soundfile as sf

# Make ffmpeg discoverable for pydub
try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except Exception:
    pass


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "ai_landscape_lecture.md"
DEFAULT_OUTPUT = PROJECT_ROOT / "output"
KOKORO_DIR = DEFAULT_OUTPUT / "kokoro"
CHATTERBOX_DIR = DEFAULT_OUTPUT / "chatterbox"

SAMPLE_RATE = 24000  # Both engines target 24 kHz mono
TARGET_LUFS = -16.0  # Podcast standard
WORDS_PER_MINUTE = 155  # Conversational technical lecturing pace


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Build a consistent logger with timestamps and module tag."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


log = get_logger("utils")


@dataclass
class Chapter:
    """A single chapter of narration."""

    index: int
    title: str
    text: str
    word_count: int = 0
    audio_path: Path | None = None
    duration_sec: float = 0.0
    generation_sec: float = 0.0

    def __post_init__(self) -> None:
        if not self.word_count:
            self.word_count = len(self.text.split())

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.audio_path is not None:
            d["audio_path"] = str(self.audio_path)
        return d


@dataclass
class EngineStats:
    """Aggregated metrics for a single engine run."""

    engine: str
    voice: str = ""
    total_chapters: int = 0
    total_words: int = 0
    total_duration_sec: float = 0.0
    total_generation_sec: float = 0.0
    file_size_bytes: int = 0
    chapters: list[dict[str, Any]] = field(default_factory=list)

    @property
    def realtime_factor(self) -> float:
        if self.total_generation_sec <= 0:
            return 0.0
        return self.total_duration_sec / self.total_generation_sec

    @property
    def speaking_rate_wpm(self) -> float:
        if self.total_duration_sec <= 0:
            return 0.0
        return self.total_words / (self.total_duration_sec / 60.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {
            "realtime_factor": round(self.realtime_factor, 3),
            "speaking_rate_wpm": round(self.speaking_rate_wpm, 1),
            "file_size_mb": round(self.file_size_bytes / (1024 * 1024), 2),
        }


@contextmanager
def timer(label: str):
    """Context manager that logs elapsed wall time."""
    start = time.perf_counter()
    log.info("Start: %s", label)
    yield
    elapsed = time.perf_counter() - start
    log.info("Done:  %s  (%.2fs)", label, elapsed)


def ensure_dir(path: Path) -> Path:
    """Create directory if missing and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any) -> None:
    """Write JSON with consistent formatting."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_text(path: Path) -> str:
    """Read a UTF-8 text file."""
    if not path.exists():
        raise FileNotFoundError(f"Markdown source not found: {path}")
    return path.read_text(encoding="utf-8")


def sanitize_filename(name: str, max_len: int = 80) -> str:
    """Make a string safe for use as a filename."""
    name = re.sub(r"[^\w\s.-]", "", name, flags=re.UNICODE)
    name = re.sub(r"\s+", "_", name.strip())
    if len(name) > max_len:
        name = name[:max_len].rstrip("_.")
    return name or "untitled"


def word_count(text: str) -> int:
    """Count words in a string (whitespace separated)."""
    return len([w for w in re.split(r"\s+", text.strip()) if w])


def audio_duration(path: Path) -> float:
    """Return audio duration in seconds using soundfile."""
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def normalize_peak(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Peak-normalize a float audio array to the given amplitude."""
    if audio.size == 0:
        return audio
    max_val = float(np.max(np.abs(audio)))
    if max_val <= 0:
        return audio
    return (audio / max_val) * peak


def estimate_speaking_rate(words: int, duration_sec: float) -> float:
    """Words-per-minute estimate from word count and audio duration."""
    if duration_sec <= 0:
        return 0.0
    return words / (duration_sec / 60.0)


def humanize_seconds(seconds: float) -> str:
    """Format seconds as H:MM:SS or M:SS."""
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b else default


def chapter_index_from_path(path: Path) -> int:
    """Extract chapter index from a path like 03_machine_learning.wav."""
    m = re.match(r"^(\d+)_", path.name)
    return int(m.group(1)) if m else -1


def stats_sidecar_path(audio_path: Path) -> Path:
    """Return the per-chapter stats sidecar path for an audio file."""
    return audio_path.with_suffix(audio_path.suffix + ".stats.json")


def save_chapter_stats(audio_path: Path, chapter: Chapter) -> None:
    """Persist per-chapter stats to a sidecar JSON next to the audio."""
    sidecar = stats_sidecar_path(audio_path)
    payload = {
        "index": chapter.index,
        "title": chapter.title,
        "word_count": chapter.word_count,
        "duration_sec": chapter.duration_sec,
        "generation_sec": chapter.generation_sec,
    }
    sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_chapter_stats(audio_path: Path) -> dict | None:
    """Load per-chapter stats from sidecar, or None if missing."""
    sidecar = stats_sidecar_path(audio_path)
    if not sidecar.exists():
        return None
    try:
        return json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
