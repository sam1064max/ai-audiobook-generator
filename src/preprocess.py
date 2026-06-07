"""
Markdown -> speech-friendly text conversion.

Rules (per spec):
- Headings become "Chapter: <title>."
- Bullet lists become "Point A. Point B." (separated by full stop + space)
- Code blocks -> "The document contains a code example demonstrating the concept."
- URLs -> "Reference link provided in the source material."
- Tables -> concise spoken summary
- Math / Greek / symbols -> pronounceable forms
- Strip timestamps, blockquote metadata, horizontal rules
"""

from __future__ import annotations

import re
from pathlib import Path

from .utils import read_text, word_count


# Greek letters common in technical writing
GREEK_MAP: dict[str, str] = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta",
    "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta",
    "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu",
    "ν": "nu", "ξ": "xi", "ο": "omicron", "π": "pi",
    "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau",
    "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi",
    "ω": "omega",
    "Α": "Alpha", "Β": "Beta", "Γ": "Gamma", "Δ": "Delta",
    "Ε": "Epsilon", "Ζ": "Zeta", "Η": "Eta", "Θ": "Theta",
    "Ι": "Iota", "Κ": "Kappa", "Λ": "Lambda", "Μ": "Mu",
    "Ν": "Nu", "Ξ": "Xi", "Ο": "Omicron", "Π": "Pi",
    "Ρ": "Rho", "Σ": "Sigma", "Τ": "Tau", "Υ": "Upsilon",
    "Φ": "Phi", "Χ": "Chi", "Ψ": "Psi", "Ω": "Omega",
}

# Math / set notation
SYMBOL_MAP: dict[str, str] = {
    "∞": " infinity ",
    "≤": " less than or equal to ",
    "≥": " greater than or equal to ",
    "≠": " is not equal to ",
    "≈": " approximately equal to ",
    "→": " maps to ",
    "←": " is mapped from ",
    "↔": " corresponds to ",
    "∈": " is in ",
    "∉": " is not in ",
    "⊂": " is a subset of ",
    "⊃": " is a superset of ",
    "∪": " union ",
    "∩": " intersection ",
    "∅": " the empty set ",
    "∀": " for all ",
    "∃": " there exists ",
    "∇": " gradient of ",
    "∂": " partial derivative of ",
    "∑": " sum over ",
    "∏": " product over ",
    "√": " square root of ",
    "×": " times ",
    "÷": " divided by ",
    "±": " plus or minus ",
    "·": " times ",
    "…": "...",
    "—": " — ",
    "–": " - ",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
}


# Regex helpers
TIMESTAMP_RE = re.compile(r"\[(\d{1,2}):(\d{2})\]")
CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
URL_RE = re.compile(r"https?://[^\s)\]]+")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
TABLE_DIVIDER_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", re.MULTILINE)
H1_RE = re.compile(r"^#\s+(.*)$", re.MULTILINE)
H2_RE = re.compile(r"^##\s+(.*)$", re.MULTILINE)
H3_RE = re.compile(r"^###\s+(.*)$", re.MULTILINE)
H4_RE = re.compile(r"^####\s+(.*)$", re.MULTILINE)
BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_)(.*?)\1")
BLOCKQUOTE_RE = re.compile(r"^>\s?.*$", re.MULTILINE)
HORIZONTAL_RULE_RE = re.compile(r"^\s*[-*_]{3,}\s*$", re.MULTILINE)
BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*)$", re.MULTILINE)
NUMBERED_RE = re.compile(r"^\s*\d+\.\s+(.*)$", re.MULTILINE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\n{3,}")


def _replace_symbols(text: str) -> str:
    """Replace mathematical / typographic symbols with their spoken form."""
    for sym, replacement in SYMBOL_MAP.items():
        text = text.replace(sym, replacement)
    out: list[str] = []
    for ch in text:
        out.append(GREEK_MAP.get(ch, ch))
    return "".join(out)


def _strip_markdown_decorations(text: str) -> str:
    """Remove bold/italic markers and HTML tags."""
    text = HTML_TAG_RE.sub("", text)
    text = BOLD_ITALIC_RE.sub(r"\2", text)
    return text


def _summarize_table(match: re.Match[str]) -> str:
    """Convert a markdown table into a brief spoken summary."""
    block = match.group(0)
    rows = [r for r in block.strip().splitlines() if r.strip()]
    if len(rows) < 2:
        return "A table is provided in the source material."
    header_cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    data_rows = [r for r in rows[2:] if TABLE_DIVIDER_RE.match(r) is None]
    if not data_rows:
        return "A table is provided in the source material."
    summary = "A table comparing "
    summary += ", ".join(header_cells) if header_cells else "several items"
    summary += " is provided. "
    summary += f"It contains {len(data_rows)} rows of data."
    return summary


def _normalize_inline(text: str) -> str:
    """Apply inline replacements that don't depend on block structure."""
    # Strip timestamps first so backticks-wrapped timestamps don't get
    # announced as "inline code snippet" markers.
    text = TIMESTAMP_RE.sub("", text)
    text = URL_RE.sub("Reference link provided in the source material.", text)
    # Drop any remaining orphan backticks (often wrap timestamps or are stray)
    text = re.sub(r"`+", "", text)
    text = _strip_markdown_decorations(text)
    text = _replace_symbols(text)
    return text


def preprocess(markdown_text: str) -> str:
    """
    Convert a markdown document into a flat, speech-friendly string.

    Returns plain text suitable for TTS ingestion. Chapter structure is
    preserved by emitting "Chapter: <title>." markers before each section.
    """
    text = markdown_text

    # 1. Drop blockquote metadata and horizontal rules
    text = BLOCKQUOTE_RE.sub("", text)
    text = HORIZONTAL_RULE_RE.sub("", text)

    # 2. Replace code blocks
    code_block_count = len(CODE_FENCE_RE.findall(text))
    text = CODE_FENCE_RE.sub(
        " The document contains a code example demonstrating the concept. ", text
    )

    # 3. Replace tables with summaries
    table_blocks: list[str] = []
    for m in TABLE_ROW_RE.finditer(text):
        block = m.group(0)
        if TABLE_DIVIDER_RE.match(block.splitlines()[-1] if "\n" in block else ""):
            continue
    # Find table regions: a header row followed by a divider and data rows
    text = _collapse_tables(text)

    # 4. Headings -> "Chapter: X."
    def _h2(match: re.Match[str]) -> str:
        title = _normalize_inline(match.group(1).strip())
        title = re.sub(r"^[\s\-\u2014\u2013:]+", "", title).strip()
        if not title:
            return "\n\n"
        return f"\n\nChapter: {title}.\n\n"

    def _h1(match: re.Match[str]) -> str:
        title = _normalize_inline(match.group(1).strip())
        title = re.sub(r"^[\s\-\u2014\u2013:]+", "", title).strip()
        if not title:
            return "\n\n"
        return f"\n\nChapter: {title}.\n\n"

    def _h3(match: re.Match[str]) -> str:
        return f"\n\n{_normalize_inline(match.group(1).strip())}.\n\n"

    def _h4(match: re.Match[str]) -> str:
        return f"\n{_normalize_inline(match.group(1).strip())}.\n"

    text = H2_RE.sub(_h2, text)
    text = H1_RE.sub(_h1, text)
    text = H3_RE.sub(_h3, text)
    text = H4_RE.sub(_h4, text)

    # 5. Bullet lists -> "Point A. Point B."
    def _bullet(match: re.Match[str]) -> str:
        content = _normalize_inline(match.group(1).strip())
        return f"\n{content}. "

    text = BULLET_RE.sub(_bullet, text)

    # 6. Numbered lists
    def _numbered(match: re.Match[str]) -> str:
        content = _normalize_inline(match.group(1).strip())
        return f"\n{content}. "

    text = NUMBERED_RE.sub(_numbered, text)

    # 7. Inline replacements for what remains
    text = _normalize_inline(text)

    # 8. Final whitespace cleanup
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = WHITESPACE_RE.sub("\n\n", text)
    text = text.strip()

    if code_block_count:
        text = (
            f"The document contains {code_block_count} code examples. "
            "They will be summarized rather than read verbatim.\n\n" + text
        )

    return text


def _collapse_tables(text: str) -> str:
    """Replace markdown table regions with spoken summaries."""
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if TABLE_ROW_RE.match(line) and i + 1 < len(lines) and TABLE_DIVIDER_RE.match(lines[i + 1]):
            header_cells = [c.strip() for c in line.strip().strip("|").split("|")]
            data_rows: list[str] = []
            j = i + 2
            while j < len(lines) and TABLE_ROW_RE.match(lines[j]):
                data_rows.append(lines[j])
                j += 1
            summary = "A table comparing "
            summary += ", ".join(header_cells) if header_cells else "several items"
            summary += " is provided. "
            summary += f"It contains {len(data_rows)} rows of data."
            out.append(summary)
            i = j
        else:
            out.append(line)
            i += 1
    return "\n".join(out)


def preprocess_file(path: Path) -> str:
    """Read a markdown file from disk and preprocess it."""
    return preprocess(read_text(path))


if __name__ == "__main__":
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("ai_landscape_lecture.md")
    out = preprocess_file(src)
    print(f"Original words: {word_count(read_text(src))}")
    print(f"Preprocessed words: {word_count(out)}")
    print("---")
    print(out[:1500])
