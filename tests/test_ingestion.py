"""Tests for document loading and sentence-aware chunking."""

from pathlib import Path
import json
import pytest

from rag_eval.ingestion import chunk_document, load_directory, load_file
from rag_eval.models import Document


def test_chunk_document_short_and_long() -> None:
    short_doc = Document(doc_id="short", content="Single short sentence.")
    chunks = chunk_document(short_doc, chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "short#0"

    sentences = [f"Sentence number {i} contains enterprise policy details." for i in range(12)]
    long_doc = Document(doc_id="long", content=" ".join(sentences), source="policy.md")
    long_chunks = chunk_document(long_doc, chunk_size=180, chunk_overlap=50)
    assert len(long_chunks) > 2
    assert [c.chunk_id for c in long_chunks] == [f"long#{i}" for i in range(len(long_chunks))]
    assert all(c.source == "policy.md" for c in long_chunks)


def test_chunk_document_validation() -> None:
    doc = Document(doc_id="d1", content="Hello world.")
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=100, chunk_overlap=100)


def test_load_file_formats_and_directory(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# Title\n\nMarkdown content here.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Plain text document.", encoding="utf-8")
    (tmp_path / "c.json").write_text(
        json.dumps([{"doc_id": "j1", "content": "JSON doc one."}]), encoding="utf-8"
    )
    (tmp_path / "d.jsonl").write_text(
        json.dumps({"id": "jl1", "text": "JSONL doc one."}) + "\n", encoding="utf-8"
    )
    (tmp_path / "ignored.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    docs = load_directory(tmp_path)
    doc_ids = {d.doc_id for d in docs}
    assert doc_ids == {"a", "b", "j1", "jl1"}

    with pytest.raises(ValueError):
        load_file(tmp_path / "ignored.csv")
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "missing.txt")
