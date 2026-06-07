"""
Chapter-aware text chunking for TTS.

Splits a preprocessed speech-friendly string into chapters and then into
sub-chunks sized appropriately for the target TTS engine. Prefers to break
at chapter boundaries; if a chapter is too large, breaks at sentence
boundaries while preserving the chapter title in the chunk metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .utils import Chapter, word_count


CHAPTER_MARKER_RE = re.compile(r"^Chapter:\s*(.+?)\.\s*$", re.MULTILINE)
SENTENCE_RE = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z\"'])")


def _split_into_chapters(text: str) -> list[Chapter]:
    """Split preprocessed text into chapters using 'Chapter: X.' markers."""
    matches = list(CHAPTER_MARKER_RE.finditer(text))
    if not matches:
        return [Chapter(index=1, title="Lecture", text=text.strip())]

    chapters: list[Chapter] = []
    # Handle text before the first chapter marker (preface)
    if matches[0].start() > 0:
        preface = text[: matches[0].start()].strip()
        if preface and word_count(preface) > 30:
            chapters.append(Chapter(index=0, title="Preface", text=preface))

    for idx, m in enumerate(matches):
        title = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        chapters.append(
            Chapter(
                index=len(chapters) + 1,
                title=title,
                text=body,
            )
        )

    # Re-index after potential preface insertion
    for i, ch in enumerate(chapters, start=1):
        ch.index = i

    return chapters


def _split_long_chapter(text: str, target_words: int, max_words: int) -> list[str]:
    """Split a long chapter body into sub-chunks respecting sentence boundaries."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks: list[str] = []
    remaining = text
    while word_count(remaining) > max_words:
        sentences = SENTENCE_RE.split(remaining)
        current: list[str] = []
        current_words = 0
        split_at = len(sentences)
        for k, sentence in enumerate(sentences):
            sw = word_count(sentence)
            if current_words + sw > target_words and current:
                split_at = k
                break
            current.append(sentence)
            current_words += sw
        if split_at >= len(sentences):
            split_at = max(1, len(sentences) - 1)
        if split_at <= 0:
            split_at = 1
        joined = " ".join(sentences[:split_at]).strip()
        if not joined:
            # Safety: hard split by words
            head = " ".join(words[:target_words])
            chunks.append(head)
            words = words[target_words:]
            remaining = " ".join(words)
        else:
            chunks.append(joined)
            remaining = " ".join(sentences[split_at:]).strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def chunk_text(
    text: str,
    target_words: int = 1000,
    max_words: int = 1200,
) -> list[Chapter]:
    """
    Convert preprocessed text into a list of Chapter objects, splitting
    oversized chapters into sub-chapters while preserving chapter titles.
    """
    chapters = _split_into_chapters(text)
    result: list[Chapter] = []
    counter = 0
    for ch in chapters:
        sub_texts = _split_long_chapter(ch.text, target_words, max_words)
        if len(sub_texts) == 1:
            result.append(
                Chapter(
                    index=counter,
                    title=ch.title,
                    text=sub_texts[0],
                )
            )
            counter += 1
        else:
            for i, sub in enumerate(sub_texts, start=1):
                title = f"{ch.title} (part {i}/{len(sub_texts)})"
                result.append(Chapter(index=counter, title=title, text=sub))
                counter += 1
    return result


if __name__ == "__main__":
    from .preprocess import preprocess_file
    from pathlib import Path

    src = Path(__file__).resolve().parent.parent / "ai_landscape_lecture.md"
    pre = preprocess_file(src)
    chapters = chunk_text(pre, target_words=1000, max_words=1200)
    print(f"Total chapters: {len(chapters)}")
    for ch in chapters:
        print(f"  [{ch.index:02d}] {ch.title!r:60s} {ch.word_count:5d} words")
