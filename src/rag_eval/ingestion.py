"""Document loading and sentence-aware overlapping chunking utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from rag_eval.models import Chunk, Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".json", ".jsonl"}
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: str | Path) -> list[Document]:
    """Load one or more Documents from a .txt, .md, .json, or .jsonl file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document path does not exist: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{suffix}' for {file_path}")

    raw = file_path.read_text(encoding="utf-8")

    if suffix in {".txt", ".md", ".markdown"}:
        content = normalize_text(raw)
        if not content:
            return []
        return [
            Document(
                doc_id=file_path.stem,
                content=content,
                source=str(file_path),
                metadata={"format": suffix.lstrip(".")},
            )
        ]

    if suffix == ".json":
        payload = json.loads(raw)
        items = payload if isinstance(payload, list) else [payload]
        return _parse_structured_items(items, default_prefix=file_path.stem, source=str(file_path))

    # .jsonl
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return _parse_structured_items(items, default_prefix=file_path.stem, source=str(file_path))


def _parse_structured_items(
    items: list[dict], default_prefix: str, source: str
) -> list[Document]:
    docs: list[Document] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        content = normalize_text(str(item.get("content") or item.get("text") or ""))
        if not content:
            continue
        doc_id = str(item.get("doc_id") or item.get("id") or f"{default_prefix}_{idx}")
        meta = dict(item.get("metadata") or {})
        docs.append(
            Document(
                doc_id=doc_id,
                content=content,
                source=str(item.get("source") or source),
                metadata=meta,
            )
        )
    return docs


def load_directory(directory: str | Path, recursive: bool = True) -> list[Document]:
    """Load all supported documents from a directory."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {dir_path}")

    pattern = "**/*" if recursive else "*"
    docs: list[Document] = []
    for file_path in sorted(dir_path.glob(pattern)):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(file_path))
    return docs


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Split a Document into overlapping, sentence-aware Chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    text = normalize_text(document.content)
    if not text:
        return []

    if len(text) <= chunk_size:
        return [
            Chunk(
                chunk_id=f"{document.doc_id}#0",
                doc_id=document.doc_id,
                content=text,
                source=document.source,
                chunk_index=0,
                start_char=0,
                end_char=len(text),
                metadata=dict(document.metadata),
            )
        ]

    # Split into sentences to prefer clean boundaries when building chunks.
    sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text]

    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_len = 0
    cursor = 0
    chunk_index = 0

    def _emit(parts: list[str], start_pos: int) -> int:
        nonlocal chunk_index
        chunk_text = " ".join(parts).strip()
        if not chunk_text:
            return start_pos
        end_pos = min(len(text), start_pos + len(chunk_text))
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}#{chunk_index}",
                doc_id=document.doc_id,
                content=chunk_text,
                source=document.source,
                chunk_index=chunk_index,
                start_char=start_pos,
                end_char=end_pos,
                metadata=dict(document.metadata),
            )
        )
        chunk_index += 1
        return end_pos

    for sentence in sentences:
        # Handle single sentences longer than chunk_size by hard-splitting.
        if len(sentence) > chunk_size:
            if current_parts:
                end_pos = _emit(current_parts, cursor)
                cursor = max(0, end_pos - chunk_overlap)
                current_parts = []
                current_len = 0
            step = chunk_size - chunk_overlap
            for offset in range(0, len(sentence), step):
                piece = sentence[offset : offset + chunk_size].strip()
                if piece:
                    end_pos = _emit([piece], cursor)
                    cursor = max(0, end_pos - chunk_overlap)
            continue

        projected = current_len + (1 if current_parts else 0) + len(sentence)
        if projected <= chunk_size:
            current_parts.append(sentence)
            current_len = projected
        else:
            end_pos = _emit(current_parts, cursor)
            # Build overlap tail from trailing sentences
            overlap_parts: list[str] = []
            overlap_len = 0
            for prev_sent in reversed(current_parts):
                added = len(prev_sent) + (1 if overlap_parts else 0)
                if overlap_len + added <= chunk_overlap:
                    overlap_parts.insert(0, prev_sent)
                    overlap_len += added
                else:
                    break
            cursor = max(0, end_pos - overlap_len)
            current_parts = overlap_parts + [sentence]
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)

    if current_parts:
        _emit(current_parts, cursor)

    return chunks


def chunk_documents(
    documents: Iterable[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """Chunk an iterable of Documents."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_chunks
