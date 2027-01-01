"""Page-aware PDF ingestion and overlapping chunking for exact page citations."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import pymupdf

from app.models import DocType, DocumentChunk

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "our", "you", "your", "i", "my",
    "do", "does", "did", "can", "could", "should", "would", "will", "shall",
    "may", "might", "must", "have", "has", "had", "not", "no", "so", "very",
    "just", "about", "what", "which", "who", "whom", "when", "where", "why",
    "how", "give", "tell", "me", "please", "explain", "describe", "define",
    "list", "compare", "write", "notes", "question", "answer", "exam", "pdf",
    "show", "briefly", "detail", "details", "help", "need", "want", "know",
    "something", "thing", "things", "between", "difference", "differences",
    "vs", "versus", "work", "works", "used", "use", "using", "make", "makes",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\+\#\-/]*")


def light_stem(word: str) -> str:
    """Lightweight deterministic stemmer that preserves CS acronyms."""
    w = word.lower()
    if len(w) <= 3 or w in {
        "acid", "bcnf", "lru", "fifo", "tcp", "udp", "os", "dbms", "sql",
        "bplus", "bplus_tree", "cpp", "rdbms", "mvcc", "tlb", "sjf", "srtf", "fcfs",
    }:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ation") and len(w) > 6:
        return w[:-5] + "ate"
    if w.endswith("tion") and len(w) > 5:
        return w[:-3] + "t"
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if w.endswith("es") and len(w) > 4 and w[-3] in "sxzho":
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


SYNONYM_MAP = {
    "better": "prefer",
    "faster": "prefer",
    "superior": "prefer",
    "scan": "query",
    "scans": "query",
    "queries": "query",
    "databases": "database",
    "db": "database",
    "b-tree": "btree",
    "b-trees": "btree",
    "btrees": "btree",
    "range": "range",
    "trees": "tree",
}


def tokenize_academic(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize text while keeping CS terms like B+, 2NF, BCNF, O(log n), C++."""
    normalized = (
        text.replace("B+ tree", "bplus_tree")
        .replace("B+ trees", "bplus_tree")
        .replace("B+-tree", "bplus_tree")
        .replace("B+ Tree", "bplus_tree")
        .replace("B+ Trees", "bplus_tree")
        .replace("B+", "bplus")
        .replace("C++", "cpp")
        .replace("RDBMS", "rdbms")
    )
    raw_tokens = TOKEN_PATTERN.findall(normalized.lower())
    out: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip("-/")
        if not clean:
            continue
        if remove_stopwords and clean in STOPWORDS:
            continue
        if clean in SYNONYM_MAP:
            clean = SYNONYM_MAP[clean]
        if stem:
            clean = light_stem(clean)
        if remove_stopwords and clean in STOPWORDS:
            continue
        if clean in SYNONYM_MAP:
            clean = SYNONYM_MAP[clean]
        out.append(clean)
    return out


def clean_pdf_text(text: str) -> str:
    """Fix hyphenated wraps, remove running PDF header/footer lines, and normalize whitespace."""
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        # Strip CiteGuard running headers & generic "Page X of Y" footers
        if re.match(r"^CiteGuard Demo Pack\s*\|", line, flags=re.IGNORECASE):
            continue
        if re.match(r"^Page\s+\d+\s+of\s+\d+$", line, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page_text(
    text: str,
    chunk_size: int = 1050,
    chunk_overlap: int = 180,
) -> list[str]:
    """Split a single page's text into overlapping sentence-aligned chunks without crossing page boundaries."""
    cleaned = clean_pdf_text(text)
    if not cleaned:
        return []
    # Normalize single soft newlines inside paragraphs so sentences flow intact
    cleaned = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned).strip()
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            para_break = cleaned.rfind("\n\n", start + int(chunk_size * 0.4), end)
            if para_break != -1:
                end = para_break
            else:
                sent_break = max(
                    cleaned.rfind(". ", start + int(chunk_size * 0.35), end),
                    cleaned.rfind("? ", start + int(chunk_size * 0.35), end),
                    cleaned.rfind("! ", start + int(chunk_size * 0.35), end),
                )
                # Avoid splitting right after a section digit like "1. " or "2. "
                if sent_break != -1 and not re.search(r"\b\d$", cleaned[:sent_break]):
                    end = sent_break + 1
                else:
                    # Step back past any trailing " 1." / " 2." stub
                    earlier = cleaned.rfind(". ", start + int(chunk_size * 0.25), max(start + int(chunk_size * 0.25), sent_break - 3)) if sent_break > 4 else -1
                    if earlier != -1 and not re.search(r"\b\d$", cleaned[:earlier]):
                        end = earlier + 1
                    else:
                        ws_break = cleaned.rfind(" ", start + int(chunk_size * 0.6), end)
                        if ws_break != -1:
                            end = ws_break

        piece = re.sub(r"\s+\d+\.$", "", cleaned[start:end].strip()).strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        target_start = max(end - chunk_overlap, start + 1)
        prev_sent = cleaned.rfind(". ", start + 1, end - 20)
        if prev_sent != -1 and not re.search(r"\b\d$", cleaned[:prev_sent]) and prev_sent + 2 >= max(target_start - 120, start + 1):
            next_start = prev_sent + 2
        else:
            ws = cleaned.find(" ", target_start, min(target_start + 40, length))
            next_start = ws + 1 if ws != -1 else target_start
        start = max(next_start, start + 1)

    return chunks


def extract_pdf_chunks(
    pdf_path: str | Path,
    subject: str = "General",
    doc_type: DocType = "notes",
    doc_id: str | None = None,
    filename_override: str | None = None,
    chunk_size: int = 1050,
    chunk_overlap: int = 180,
) -> tuple[str, int, list[DocumentChunk]]:
    """Extract text page-by-page from a PDF and return (doc_id, page_count, chunks)."""
    path = Path(pdf_path)
    resolved_doc_id = doc_id or uuid.uuid4().hex[:12]
    filename = filename_override or path.name

    chunks: list[DocumentChunk] = []
    with pymupdf.open(path) as doc:
        page_count = len(doc)
        global_idx = 0
        for page_idx in range(page_count):
            page = doc[page_idx]
            page_text = page.get_text("text") or ""
            page_chunks = chunk_page_text(
                page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for piece in page_chunks:
                chunk_id = f"{resolved_doc_id}_p{page_idx + 1}_c{global_idx}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=resolved_doc_id,
                        filename=filename,
                        subject=subject,
                        doc_type=doc_type,
                        page_number=page_idx + 1,
                        chunk_index=global_idx,
                        text=piece,
                        char_count=len(piece),
                    )
                )
                global_idx += 1

    return resolved_doc_id, page_count, chunks
