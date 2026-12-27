"""Step 3 - Section-aware and FAQ-aware chunking with traceable metadata.

Strategy
- Section headings ("Section 6: ...") and sub-headings ("6.2 ...") start new blocks, so a chunk
  never mixes two policy topics.
- Each FAQ ("Q071: ...") becomes ONE chunk: question + answer + clause reference. The
  operational boilerplate lines after the answer (verification notes, SLAs) are dropped.
- The PDFs repeat each of 10 FAQ questions 10 times with different case numbers. Identical
  question/answer pairs are indexed once (their clause codes are kept in metadata), otherwise
  near-duplicates would fill every top-k slot and push out the actual policy section.
- Long sections are packed into ~CHUNK_SIZE character chunks on line boundaries with
  CHUNK_OVERLAP characters of overlap.
- Every chunk text starts with a context header (document + section) so the embedding knows
  which product the numbers belong to.
"""
import hashlib
import re

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .preprocess import clean_page

SECTION_RE = re.compile(r"^Section (\d+(?:\.\d+)?):\s*(.+)$")
SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
FAQ_RE = re.compile(r"^Q(\d{3}):\s*(.+)$")
CLAUSE_RE = re.compile(r"Clause ([A-Z]{2,}[A-Z0-9-]*\d)")


def _doc_lines(pages: list[dict]) -> list[tuple[str, int]]:
    out = []
    for p in pages:
        out.extend((line, p["page"]) for line in clean_page(p["text"]))
    return out


LABEL_RE = re.compile(r"\s*\((?:[A-Za-z]+ ){1,4}\d+\)")   # "(Operational case 71)", "(Wealth product query 3)"
CLAUSE_ANY_RE = re.compile(r"Clause\s+[A-Z]{2,}[A-Z0-9-]*\d")


def _norm(text: str) -> str:
    """Normalise for duplicate detection: drop FAQ numbers, case labels and clause codes."""
    text = re.sub(r"\s+", " ", text)
    text = LABEL_RE.sub("", text)
    text = CLAUSE_ANY_RE.sub("", text)
    text = re.sub(r"Q\d{3}:\s*", "", text)
    return text.strip().lower()


def _pack(lines: list[str], size: int, overlap: int) -> list[str]:
    """Pack lines into chunks of <= size chars; next chunk repeats ~overlap chars of tail lines."""
    chunks, cur = [], []
    for line in lines:
        if cur and len("\n".join(cur + [line])) > size:
            chunks.append("\n".join(cur))
            tail, n = [], 0
            for prev in reversed(cur):          # carry whole lines up to `overlap` chars
                if n + len(prev) > overlap:
                    break
                tail.insert(0, prev); n += len(prev)
            cur = tail
        cur.append(line)
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def chunk_document(pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    if not pages:
        return []
    meta = {k: pages[0][k] for k in ("source", "category", "category_label")}
    lines = _doc_lines(pages)
    title = lines[0][0] if lines else meta["source"]

    blocks = []  # each: {"kind", "section", "sub", "lines", "page"}
    section, sub = "Document header", ""
    cur = {"kind": "text", "section": section, "sub": sub, "lines": [], "page": 1}

    def flush():
        if cur["lines"]:
            blocks.append(dict(cur))

    for line, page in lines:
        m_sec, m_sub, m_faq = SECTION_RE.match(line), SUBSECTION_RE.match(line), FAQ_RE.match(line)
        if m_sec:
            flush(); section, sub = line, ""
            cur = {"kind": "text", "section": section, "sub": sub, "lines": [], "page": page}
        elif m_faq:
            flush()
            cur = {"kind": "faq", "section": section, "sub": f"FAQ Q{m_faq.group(1)}", "lines": [line], "page": page}
        elif m_sub and cur["kind"] == "text":
            flush(); sub = line
            cur = {"kind": "text", "section": section, "sub": sub, "lines": [line], "page": page}
        else:
            if cur["kind"] == "faq":
                so_far = " ".join(cur["lines"])
                ref = so_far.find("[Reference")
                if ref != -1 and "]" in so_far[ref:]:
                    continue                     # answer + reference complete: skip boilerplate lines
            cur["lines"].append(line)
    flush()

    chunks, seen_faq = [], {}
    for b in blocks:
        header = f"{title} | {b['section']}" + (f" | {b['sub']}" if b["sub"] and b["kind"] == "text" else "")
        if b["kind"] == "faq":
            body = "\n".join(b["lines"])
            clauses = CLAUSE_RE.findall(re.sub(r"\s+", " ", body))
            key = _norm(body)
            if key in seen_faq:                  # duplicate FAQ: just record its clause code
                seen_faq[key]["metadata"]["duplicates"] += 1
                if clauses:
                    seen_faq[key]["metadata"]["clauses"].extend(clauses)
                continue
            body = LABEL_RE.sub("", re.sub(r"\s*\n\s*(\d+\))", r" \1", body))
            chunk = {"text": f"{title} | FAQ\n{body}",
                     "metadata": {**meta, "page": b["page"], "section": b["section"],
                                  "subsection": b["sub"], "type": "faq",
                                  "clauses": clauses, "duplicates": 0}}
            seen_faq[key] = chunk
            chunks.append(chunk)
        else:
            for piece in _pack(b["lines"], size, overlap):
                chunks.append({"text": f"{header}\n{piece}",
                               "metadata": {**meta, "page": b["page"], "section": b["section"],
                                            "subsection": b["sub"], "type": "policy",
                                            "clauses": CLAUSE_RE.findall(piece), "duplicates": 0}})

    for i, c in enumerate(chunks):
        m = c["metadata"]
        m["clauses"] = ", ".join(sorted(set(m["clauses"]))[:5])   # Chroma metadata must be scalar
        m["chunk_index"] = i
        c["id"] = f"{m['source']}::{i:04d}::" + hashlib.md5(c["text"].encode()).hexdigest()[:8]
    return chunks


def chunk_all(pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    by_doc: dict[str, list[dict]] = {}
    for p in pages:
        by_doc.setdefault(p["source"], []).append(p)
    out = []
    for doc_pages in by_doc.values():
        out.extend(chunk_document(doc_pages, size, overlap))
    return out
