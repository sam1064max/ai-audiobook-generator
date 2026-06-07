#!/usr/bin/env python
"""
AI Audiobook Generator CLI.

Examples:
    python run.py --engine both
    python run.py --engine kokoro --voice am_michael
    python run.py --engine chatterbox
    python run.py --engine both --chapter 3
    python run.py --engine kokoro --speed 1.1
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path so `src` imports work regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatterbox_runner import (
    ChatterboxConfig,
    generate_all as chatterbox_generate,
)
from src.chunker import chunk_text
from src.kokoro_runner import generate_all as kokoro_generate
from src.merger import merge_wavs, wav_to_mp3
from src.preprocess import preprocess_file
from src.report import write_report
from src.utils import (
    CHATTERBOX_DIR,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    KOKORO_DIR,
    EngineStats,
    ensure_dir,
    get_logger,
    timer,
    write_json,
)


log = get_logger("run")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate an audiobook from a markdown lecture using Kokoro and/or Chatterbox-Turbo.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                   help="Path to the source markdown file.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Output directory (defaults to ./output).")
    p.add_argument("--engine", choices=["kokoro", "chatterbox", "both"], default="both",
                   help="Which TTS engine(s) to run.")
    p.add_argument("--voice", type=str, default=None,
                   help="Kokoro voice to use (e.g. am_michael, af_sarah).")
    p.add_argument("--speed", type=float, default=1.0,
                   help="Speech rate multiplier (1.0 = normal).")
    p.add_argument("--chapter", type=int, default=None,
                   help="Render only the Nth chapter (0-indexed). Useful for smoke tests.")
    p.add_argument("--target-words", type=int, default=1000,
                   help="Target words per Kokoro chapter chunk.")
    p.add_argument("--max-words", type=int, default=1200,
                   help="Hard cap on words per Kokoro chapter chunk.")
    p.add_argument("--cb-chunk-words", type=int, default=150,
                   help="Sub-chunk size for Chatterbox-Turbo (handles long-form T3 truncation).")
    p.add_argument("--exaggeration", type=float, default=0.30,
                   help="Chatterbox exaggeration (0.0-1.0). Lower = more measured.")
    p.add_argument("--cfg-weight", type=float, default=0.40,
                   help="Chatterbox CFG weight. Lower = more stable delivery.")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="Chatterbox sampling temperature.")
    p.add_argument("--audio-prompt", type=Path, default=None,
                   help="Optional reference audio for Chatterbox voice cloning.")
    p.add_argument("--no-compress", action="store_true",
                   help="Skip dynamic-range compression in post-processing.")
    p.add_argument("--no-normalize", action="store_true",
                   help="Skip loudness normalization in post-processing.")
    p.add_argument("--skip-merge", action="store_true",
                   help="Render per-chapter WAVs but do not build the final MP3.")
    p.add_argument("--skip-samples", action="store_true",
                   help="(Kokoro) Skip the per-voice A/B sample generation.")
    return p.parse_args()


def _build_chapters(args: argparse.Namespace):
    log.info("Preprocessing: %s", args.input)
    pre = preprocess_file(args.input)
    log.info("Preprocessed text: %d words", len(pre.split()))

    log.info("Chunking (target=%d, max=%d)", args.target_words, args.max_words)
    chapters = chunk_text(pre, target_words=args.target_words, max_words=args.max_words)
    log.info("Chunked into %d chapters", len(chapters))
    for ch in chapters:
        log.info("  [%02d] %-60s %5d words", ch.index, ch.title, ch.word_count)

    if args.chapter is not None:
        if args.chapter < 0 or args.chapter >= len(chapters):
            raise ValueError(f"--chapter {args.chapter} out of range (0..{len(chapters)-1})")
        chapters = [chapters[args.chapter]]
        log.info("Filtered to single chapter: %s", chapters[0].title)
    return chapters


def _run_kokoro(args: argparse.Namespace, chapters) -> EngineStats:
    log.info("=== Running Kokoro ===")
    ensure_dir(KOKORO_DIR)
    stats = kokoro_generate(
        chapters=chapters,
        out_dir=KOKORO_DIR,
        voice=args.voice,
        speed=args.speed,
        sample_first=not args.skip_samples,
    )
    _post_process(KOKORO_DIR, args, stem="kokoro")
    return stats


def _run_chatterbox(args: argparse.Namespace, chapters) -> EngineStats:
    log.info("=== Running Chatterbox-Turbo ===")
    ensure_dir(CHATTERBOX_DIR)
    config = ChatterboxConfig(
        exaggeration=args.exaggeration,
        cfg_weight=args.cfg_weight,
        temperature=args.temperature,
        chunk_words=args.cb_chunk_words,
    )
    stats = chatterbox_generate(
        chapters=chapters,
        out_dir=CHATTERBOX_DIR,
        audio_prompt_path=args.audio_prompt,
        config=config,
    )
    _post_process(CHATTERBOX_DIR, args, stem="chatterbox")
    return stats


def _post_process(out_dir: Path, args: argparse.Namespace, stem: str) -> Path | None:
    chapters_dir = out_dir / "chapters"
    wav_files = sorted(chapters_dir.glob("*.wav"))
    if not wav_files:
        log.warning("No chapter WAVs found in %s; skipping merge", chapters_dir)
        return None
    combined_wav = out_dir / f"ai_landscape_lecture_{stem}.wav"
    with timer(f"merge {stem}"):
        merge_wavs(
            wav_files,
            combined_wav,
            normalize=not args.no_normalize,
            compress_audio=not args.no_compress,
        )
    combined_mp3 = out_dir / f"ai_landscape_lecture_{stem}.mp3"
    if not args.skip_merge:
        with timer(f"encode mp3 {stem}"):
            wav_to_mp3(combined_wav, combined_mp3, bitrate="192k")
        return combined_mp3
    return combined_wav


def main() -> int:
    args = parse_args()
    log.info("AI Audiobook Generator")
    log.info("Source: %s", args.input)
    log.info("Output: %s", args.output)
    log.info("Engine: %s", args.engine)

    if not args.input.exists():
        log.error("Source markdown not found: %s", args.input)
        return 1

    chapters = _build_chapters(args)

    kokoro_stats: EngineStats | None = None
    chatterbox_stats: EngineStats | None = None
    timings: dict[str, float] = {}
    started = time.perf_counter()

    if args.engine in ("kokoro", "both"):
        t = time.perf_counter()
        kokoro_stats = _run_kokoro(args, chapters)
        timings["kokoro"] = time.perf_counter() - t
        write_json(args.output / "kokoro" / "stats.json", kokoro_stats.to_dict())

    if args.engine in ("chatterbox", "both"):
        t = time.perf_counter()
        chatterbox_stats = _run_chatterbox(args, chapters)
        timings["chatterbox"] = time.perf_counter() - t
        write_json(args.output / "chatterbox" / "stats.json", chatterbox_stats.to_dict())

    timings["total"] = time.perf_counter() - started

    if args.engine == "both" and kokoro_stats and chatterbox_stats:
        report_path = write_report(
            args.output / "comparison_report.md",
            kokoro_stats=kokoro_stats,
            chatterbox_stats=chatterbox_stats,
            comparison_audio_paths={
                "kokoro_mp3": "output/kokoro/ai_landscape_lecture_kokoro.mp3",
                "chatterbox_mp3": "output/chatterbox/ai_landscape_lecture_chatterbox.mp3",
            },
            source_markdown=args.input.name,
        )
        log.info("Comparison report: %s", report_path)

    log.info("Total wall time: %.2fs", timings["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
