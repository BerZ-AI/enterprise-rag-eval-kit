"""Lightweight hybrid lexical + dense-LSA retriever using scikit-learn and numpy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from rag_eval.models import Chunk, RetrievedChunk


class HybridRetriever:
    """Hybrid TF-IDF (lexical) + LSA/SVD (dense semantic) retriever.

    Designed to run fast with zero external model downloads in CI or air-gapped
    environments while supporting hybrid scoring and JSON index persistence.
    """

    def __init__(
        self,
        lexical_weight: float = 0.55,
        semantic_weight: float = 0.45,
        svd_components: int = 64,
        rrf_k: int = 60,
    ) -> None:
        if lexical_weight < 0 or semantic_weight < 0 or (lexical_weight + semantic_weight) == 0:
            raise ValueError("Weights must be non-negative and sum to > 0.")
        total = lexical_weight + semantic_weight
        self.lexical_weight = lexical_weight / total
        self.semantic_weight = semantic_weight / total
        self.svd_components = svd_components
        self.rrf_k = rrf_k

        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._svd: TruncatedSVD | None = None
        self._dense_matrix: np.ndarray | None = None

    @property
    def chunks(self) -> list[Chunk]:
        """Return indexed chunks."""
        return list(self._chunks)

    @property
    def is_indexed(self) -> bool:
        """Whether at least one chunk is indexed."""
        return len(self._chunks) > 0 and self._vectorizer is not None

    def add_chunks(self, chunks: Iterable[Chunk]) -> int:
        """Add chunks and rebuild the hybrid index. Returns total indexed chunks."""
        new_chunks = list(chunks)
        if not new_chunks:
            return len(self._chunks)

        existing_ids = {c.chunk_id for c in self._chunks}
        for chunk in new_chunks:
            if chunk.chunk_id in existing_ids:
                # Replace existing chunk with same ID
                self._chunks = [c for c in self._chunks if c.chunk_id != chunk.chunk_id]
            self._chunks.append(chunk)
            existing_ids.add(chunk.chunk_id)

        self._build_index()
        return len(self._chunks)

    def _build_index(self) -> None:
        corpus = [c.content for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=20_000,
        )
        try:
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus)
        except ValueError:
            # Fallback if all tokens are stop words or empty
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 1), stop_words=None)
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

        n_docs, n_features = self._tfidf_matrix.shape
        n_comp = min(self.svd_components, n_docs - 1, n_features - 1)
        if n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(self._tfidf_matrix)
            self._dense_matrix = normalize(dense, norm="l2", axis=1)
        else:
            self._svd = None
            self._dense_matrix = normalize(self._tfidf_matrix.toarray(), norm="l2", axis=1)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.0) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using hybrid lexical + semantic scoring + RRF."""
        if not query.strip():
            return []
        if not self.is_indexed or self._vectorizer is None or self._tfidf_matrix is None:
            return []

        q_tfidf = self._vectorizer.transform([query])
        lexical_scores = np.asarray((self._tfidf_matrix @ q_tfidf.T).toarray()).ravel()

        if self._svd is not None and self._dense_matrix is not None:
            q_dense = normalize(self._svd.transform(q_tfidf), norm="l2", axis=1)
            semantic_scores = np.asarray((self._dense_matrix @ q_dense.T)).ravel()
        elif self._dense_matrix is not None:
            q_dense = normalize(q_tfidf.toarray(), norm="l2", axis=1)
            semantic_scores = np.asarray((self._dense_matrix @ q_dense.T)).ravel()
        else:
            semantic_scores = lexical_scores.copy()

        # Clip negative cosine similarities from SVD
        semantic_scores = np.clip(semantic_scores, 0.0, 1.0)
        lexical_scores = np.clip(lexical_scores, 0.0, 1.0)

        # Compute RRF bonus + weighted cosine fusion
        lex_ranks = np.argsort(np.argsort(-lexical_scores))
        sem_ranks = np.argsort(np.argsort(-semantic_scores))
        rrf_scores = (
            self.lexical_weight / (self.rrf_k + lex_ranks + 1)
            + self.semantic_weight / (self.rrf_k + sem_ranks + 1)
        )
        # Normalize RRF to [0, 1] relative to theoretical max 1/(rrf_k+1)
        max_rrf = 1.0 / (self.rrf_k + 1)
        rrf_norm = rrf_scores / max_rrf

        cosine_blend = (
            self.lexical_weight * lexical_scores + self.semantic_weight * semantic_scores
        )
        # Combined score favors cosine relevance gated by hybrid agreement
        combined = 0.75 * cosine_blend + 0.25 * rrf_norm * np.where(cosine_blend > 0, 1.0, 0.0)

        order = np.argsort(-combined)
        results: list[RetrievedChunk] = []
        for idx in order[:top_k]:
            score = float(combined[idx])
            if score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=round(score, 4),
                    lexical_score=round(float(lexical_scores[idx]), 4),
                    semantic_score=round(float(semantic_scores[idx]), 4),
                    rank=len(results) + 1,
                )
            )
        return results

    def save(self, path: str | Path) -> Path:
        """Persist chunks and retriever config to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "lexical_weight": self.lexical_weight,
                "semantic_weight": self.semantic_weight,
                "svd_components": self.svd_components,
                "rrf_k": self.rrf_k,
            },
            "chunks": [c.model_dump() for c in self._chunks],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "HybridRetriever":
        """Load a persisted JSON index and rebuild the scikit-learn matrices."""
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        retriever = cls(
            lexical_weight=cfg.get("lexical_weight", 0.55),
            semantic_weight=cfg.get("semantic_weight", 0.45),
            svd_components=cfg.get("svd_components", 64),
            rrf_k=cfg.get("rrf_k", 60),
        )
        chunks = [Chunk(**c) for c in payload.get("chunks", [])]
        if chunks:
            retriever.add_chunks(chunks)
        return retriever
