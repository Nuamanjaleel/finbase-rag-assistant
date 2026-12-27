"""Step 2 - Clean extracted PDF text without touching financial values."""
import re

# pypdf renders the rupee sign of these PDFs as a black square
RUPEE_FIXES = {"\u25a0": "₹", "\x7f": "-"}  # rupee sign, bullet glyph
TOC_LINE = re.compile(r"^[^\[]{0,4}\[Section \d+:.*\]\(#section-\d+\)\s*$")
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")       # bullet glyphs from the PDF font
MARKDOWN_BOLD = re.compile(r"\*\*(.+?)\*\*")


def clean_line(line: str) -> str:
    for bad, good in RUPEE_FIXES.items():
        line = line.replace(bad, good)
    line = PRIVATE_USE.sub("-", line)
    line = MARKDOWN_BOLD.sub(r"\1", line)
    line = re.sub(r"[ \t]+", " ", line).strip()
    line = re.sub(r"^-\s*-\s*", "- ", line)       # doubled bullets
    return line


def clean_page(text: str) -> list[str]:
    """Return cleaned, non-empty lines. Wrapped sentence lines are re-joined,
    but headings, bullets and short table cells stay on their own line."""
    lines = []
    for raw in text.splitlines():
        if TOC_LINE.match(raw) or raw.strip() == "Table of Contents":
            continue
        line = clean_line(raw)
        if not line:
            continue
        starts_new = bool(re.match(r"^(Section \d|\d+\.\d+ |Q\d{3}:|- |[A-Z][\w &/-]{0,40}:)", line))
        if (lines and not starts_new and line[:1].islower()
                and not lines[-1].endswith((".", ":", ")", "]"))):
            lines[-1] = f"{lines[-1]} {line}"      # re-join a sentence broken across lines
        else:
            lines.append(line)
    return lines

