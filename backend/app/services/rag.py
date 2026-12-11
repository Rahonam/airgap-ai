from __future__ import annotations

import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Document, DocumentChunk
from ..schemas import DocumentChunkCitation
from .ollama import OllamaClient

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".json",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".yml",
    ".yaml",
    ".toml",
    ".log",
    ".rst",
}

SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf", ".docx"}

_WORD_RE = re.compile(r"[a-z0-9_]+")
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_PDF_STRING_RE = re.compile(rb"\(((?:\\.|[^\\()])*)\)")


def _decode_pdf_literal(raw: bytes) -> str:
    """Decode basic PDF literal string escapes into readable text."""
    out = bytearray()
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == 0x5C and i + 1 < len(raw):  # backslash escape
            nxt = raw[i + 1]
            escape_map = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): ord("("),
                ord(")"): ord(")"),
                ord("\\"): ord("\\"),
            }
            if nxt in escape_map:
                out.append(escape_map[nxt])
                i += 2
                continue
            if ord("0") <= nxt <= ord("7"):
                oct_digits = raw[i + 1 : i + 4]
                digits = bytes(b for b in oct_digits if ord("0") <= b <= ord("7"))
                if digits:
                    out.append(int(digits, 8) & 0xFF)
                    i += 1 + len(digits)
                    continue
        out.append(ch)
        i += 1
    return out.decode("utf-8", errors="ignore")


def extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a DOCX archive using Python's stdlib."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
            xml_bytes = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError("Invalid or corrupted DOCX file") from exc

    root = ET.fromstring(xml_bytes)
    paragraphs: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            parts = [
                node.text
                for node in elem.iter()
                if node.tag.endswith("}t") and node.text
            ]
            line = "".join(parts).strip()
            if line:
                paragraphs.append(line)

    text = "\n\n".join(paragraphs).strip()
    if not text:
        raise ValueError("No readable text found inside DOCX document")
    return text


def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract text from a PDF using pypdf when available, else stdlib stream parsing."""
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        joined = "\n\n".join(p for p in pages if p).strip()
        if joined:
            return joined
    except ImportError:
        pass
    except Exception as exc:
        raise ValueError(f"Could not read PDF file: {exc}") from exc

    extracted_parts: List[str] = []
    for match in _PDF_STREAM_RE.finditer(raw_bytes):
        stream_data = match.group(1)
        candidates = [stream_data]
        try:
            candidates.insert(0, zlib.decompress(stream_data))
        except zlib.error:
            pass

        for candidate in candidates:
            if b"BT" not in candidate and b"Tj" not in candidate and b"TJ" not in candidate:
                continue
            strings = [
                _decode_pdf_literal(m.group(1))
                for m in _PDF_STRING_RE.finditer(candidate)
            ]
            cleaned = " ".join(s.strip() for s in strings if s.strip())
            if cleaned:
                extracted_parts.append(cleaned)
                break

    text = "\n\n".join(extracted_parts).strip()
    if not text:
        raise ValueError(
            "Could not extract selectable text from PDF (install pypdf or upload a text-based PDF)"
        )
    return text


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> Tuple[str, str]:
    """Extract normalized plain text and file_type from uploaded file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or 'unknown'}'. Supported: PDF, DOCX, TXT, MD, CSV, JSON, code."
        )

    if ext == ".pdf":
        return extract_pdf_text(raw_bytes), "pdf"
    if ext == ".docx":
        return extract_docx_text(raw_bytes), "docx"

    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"File '{filename}' is empty")
    return text, ext.lstrip(".")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """Split text into overlapping, boundary-friendly chunks for retrieval."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: List[str] = []
    start = 0
    length = len(normalized)
    step_floor = max(1, chunk_size - overlap)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = max(
                normalized.rfind("\n\n", start + step_floor // 2, end),
                normalized.rfind("\n", start + step_floor // 2, end),
                normalized.rfind(". ", start + step_floor // 2, end),
                normalized.rfind(" ", start + step_floor // 2, end),
            )
            if split_at > start:
                end = split_at + (1 if normalized[split_at] == "." else 0)

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        start = max(start + 1, end - overlap)

    return chunks


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 scoring."""
    return _WORD_RE.findall(text.lower())


def compute_bm25_scores(query: str, corpus: List[str]) -> List[float]:
    """Compute Okapi BM25 relevance scores for a query against chunk texts."""
    query_terms = tokenize(query)
    if not query_terms or not corpus:
        return [0.0] * len(corpus)

    tokenized_docs = [tokenize(doc) for doc in corpus]
    doc_count = len(tokenized_docs)
    avg_len = sum(len(doc) for doc in tokenized_docs) / max(1, doc_count)
    if avg_len == 0:
        return [0.0] * len(corpus)

    doc_freqs: Counter[str] = Counter()
    for doc_tokens in tokenized_docs:
        doc_freqs.update(set(doc_tokens))

    k1 = 1.5
    b = 0.75
    scores: List[float] = []

    for doc_tokens in tokenized_docs:
        doc_len = len(doc_tokens)
        if doc_len == 0:
            scores.append(0.0)
            continue

        tf_map = Counter(doc_tokens)
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)

    return scores


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def retrieve_relevant_chunks(
    db: AsyncSession,
    ollama_client: OllamaClient,
    query: str,
    top_k: int,
    embedding_model: Optional[str] = None,
) -> Tuple[List[DocumentChunkCitation], str]:
    """Retrieve top-K local chunks using Ollama embeddings + BM25 hybrid or BM25 fallback."""
    stmt = (
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .order_by(Document.created_at, DocumentChunk.chunk_index)
    )
    rows = (await db.execute(stmt)).all()
    if not rows:
        return [], "none"

    chunk_texts = [chunk.content for chunk, _ in rows]
    bm25_scores = compute_bm25_scores(query, chunk_texts)
    max_bm25 = max(bm25_scores) if bm25_scores else 0.0

    # Check whether any chunks have stored embeddings and matching model
    target_emb_model = embedding_model or next(
        (doc.embedding_model for _, doc in rows if doc.embedding_model),
        None,
    )

    query_embedding: Optional[List[float]] = None
    if target_emb_model and any(chunk.embedding_json for chunk, _ in rows):
        vectors = await ollama_client.embed(target_emb_model, [query])
        if vectors and vectors[0]:
            query_embedding = vectors[0]

    scored: List[Tuple[float, DocumentChunk, Document]] = []
    mode = "lexical"

    if query_embedding is not None:
        mode = "hybrid"
        for idx, (chunk, doc) in enumerate(rows):
            sem_score = 0.0
            if chunk.embedding_json:
                try:
                    vec = json.loads(chunk.embedding_json)
                    sem_score = max(0.0, cosine_similarity(query_embedding, vec))
                except Exception:
                    sem_score = 0.0
            norm_bm25 = (bm25_scores[idx] / max_bm25) if max_bm25 > 0 else 0.0
            combined = 0.7 * sem_score + 0.3 * norm_bm25
            if combined > 0.05:
                scored.append((combined, chunk, doc))
    else:
        for idx, (chunk, doc) in enumerate(rows):
            if bm25_scores[idx] > 0.0:
                scored.append((bm25_scores[idx], chunk, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_items = scored[:top_k]

    citations = [
        DocumentChunkCitation(
            chunk_id=chunk.id,
            document_id=doc.id,
            filename=doc.filename,
            chunk_index=chunk.chunk_index,
            score=round(score, 4),
            retrieval_mode=mode,
            excerpt=chunk.content[:260] + ("…" if len(chunk.content) > 260 else ""),
        )
        for score, chunk, doc in top_items
    ]
    return citations, mode


def format_rag_context(
    citations: List[DocumentChunkCitation],
    full_contents: Optional[Dict[str, str]] = None,
) -> str:
    """Format retrieved chunks into a grounded system-context block."""
    if not citations:
        return ""

    blocks: List[str] = [
        "Use the following local knowledge base excerpts to answer the user accurately. "
        "Cite filenames in brackets like [filename] when referencing them. "
        "If the excerpts do not contain the answer, say so clearly."
    ]
    for idx, cite in enumerate(citations, start=1):
        body = (
            full_contents.get(cite.chunk_id, cite.excerpt)
            if full_contents
            else cite.excerpt
        )
        blocks.append(
            f"[Source {idx}: {cite.filename} (chunk #{cite.chunk_index + 1})]\n{body}"
        )
    return "\n\n".join(blocks)
