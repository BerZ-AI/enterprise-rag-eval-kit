"""Automated RAG evaluator for Faithfulness, Relevance, and Citation Groundedness."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_eval.models import (
    BatchEvalReport,
    ClaimCheck,
    EvalCase,
    EvalResult,
    EvalScores,
    RAGResponse,
    RetrievedChunk,
)
from rag_eval.pipeline import CITATION_PATTERN, RAGPipeline

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "will", "with",
    "can", "could", "would", "should", "into", "about", "using", "used",
}

_REFUSAL_PHRASES = (
    "could not find sufficient information",
    "not enough information",
    "cannot answer",
    "no relevant context",
)


class RAGEvaluator:
    """Evaluates RAG responses on faithfulness, relevance, and citation groundedness."""

    def __init__(
        self,
        support_threshold: float = 0.35,
        pass_threshold: float = 0.55,
        min_faithfulness: float = 0.5,
        min_citation_groundedness: float = 0.5,
    ) -> None:
        self.support_threshold = support_threshold
        self.pass_threshold = pass_threshold
        self.min_faithfulness = min_faithfulness
        self.min_citation_groundedness = min_citation_groundedness

    def evaluate_response(
        self,
        response: RAGResponse,
        *,
        case_id: str = "single",
        reference_answer: str | None = None,
        expected_doc_ids: list[str] | None = None,
    ) -> EvalResult:
        """Evaluate a single RAGResponse against its retrieved context and query."""
        retrieved = response.retrieved_chunks
        chunk_map: dict[str, RetrievedChunk] = {rc.chunk.chunk_id: rc for rc in retrieved}
        notes: list[str] = []

        all_citations = CITATION_PATTERN.findall(response.answer)
        valid_citations = list(dict.fromkeys(c for c in all_citations if c in chunk_map))
        invalid_citations = list(dict.fromkeys(c for c in all_citations if c not in chunk_map))
        if invalid_citations:
            notes.append(f"Hallucinated/unknown citations detected: {invalid_citations}")

        claims = self._split_claims(response.answer)
        is_refusal = any(phrase in response.answer.lower() for phrase in _REFUSAL_PHRASES)

        if not retrieved and is_refusal:
            # Grounded refusal when no context was retrieved
            scores = EvalScores(
                faithfulness=1.0,
                answer_relevance=0.5,
                context_relevance=0.0,
                citation_groundedness=1.0,
                overall_score=0.7,
                passed=True,
            )
            notes.append("Grounded refusal with empty retrieval context.")
            return EvalResult(
                case_id=case_id,
                query=response.query,
                answer=response.answer,
                scores=scores,
                claim_checks=[],
                valid_citations=[],
                invalid_citations=[],
                retrieved_chunk_ids=[],
                notes=notes,
            )

        claim_checks: list[ClaimCheck] = []
        for raw_claim in claims:
            cited_ids = CITATION_PATTERN.findall(raw_claim)
            clean_claim = CITATION_PATTERN.sub("", raw_claim).strip()
            if not clean_claim:
                continue

            best_score = 0.0
            best_chunk_id: str | None = None
            for rc in retrieved:
                sim = self._text_support_score(clean_claim, rc.chunk.content)
                if sim > best_score:
                    best_score = sim
                    best_chunk_id = rc.chunk.chunk_id

            supported = best_score >= self.support_threshold

            # Check citation validity and whether cited chunk(s) actually support the claim
            citation_valid = False
            if cited_ids:
                all_exist = all(cid in chunk_map for cid in cited_ids)
                cited_support = max(
                    (
                        self._text_support_score(clean_claim, chunk_map[cid].chunk.content)
                        for cid in cited_ids
                        if cid in chunk_map
                    ),
                    default=0.0,
                )
                citation_valid = all_exist and (cited_support >= self.support_threshold)
                if not all_exist:
                    notes.append(f"Claim cites unknown chunk(s): {cited_ids}")
                elif cited_support < self.support_threshold:
                    notes.append(
                        f"Claim cited {cited_ids} with weak support ({cited_support:.2f})."
                    )

            claim_checks.append(
                ClaimCheck(
                    claim=clean_claim,
                    supported=supported,
                    support_score=round(best_score, 4),
                    best_chunk_id=best_chunk_id,
                    cited_chunk_ids=cited_ids,
                    citation_valid=citation_valid,
                )
            )

        faithfulness = self._compute_faithfulness(claim_checks, is_refusal)
        answer_relevance = self._compute_answer_relevance(
            response.query, response.answer, reference_answer
        )
        context_relevance = self._compute_context_relevance(
            response.query, retrieved, expected_doc_ids
        )
        citation_groundedness = self._compute_citation_groundedness(
            claim_checks, all_citations, valid_citations, invalid_citations
        )

        overall = round(
            0.35 * faithfulness
            + 0.25 * answer_relevance
            + 0.15 * context_relevance
            + 0.25 * citation_groundedness,
            4,
        )
        passed = (
            faithfulness >= self.min_faithfulness
            and citation_groundedness >= self.min_citation_groundedness
            and overall >= self.pass_threshold
        )

        scores = EvalScores(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(answer_relevance, 4),
            context_relevance=round(context_relevance, 4),
            citation_groundedness=round(citation_groundedness, 4),
            overall_score=overall,
            passed=passed,
        )

        return EvalResult(
            case_id=case_id,
            query=response.query,
            answer=response.answer,
            scores=scores,
            claim_checks=claim_checks,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            retrieved_chunk_ids=[rc.chunk.chunk_id for rc in retrieved],
            notes=notes,
        )

    def evaluate_batch(
        self,
        pipeline: RAGPipeline,
        cases: Iterable[EvalCase],
        top_k: int = 4,
    ) -> BatchEvalReport:
        """Run the RAGPipeline on a batch of EvalCases and aggregate metrics."""
        results: list[EvalResult] = []
        for case in cases:
            rag_resp = pipeline.query(case.query, top_k=top_k)
            eval_res = self.evaluate_response(
                rag_resp,
                case_id=case.case_id,
                reference_answer=case.reference_answer,
                expected_doc_ids=case.expected_doc_ids,
            )
            results.append(eval_res)

        total = len(results)
        if total == 0:
            return BatchEvalReport(
                total_cases=0,
                passed_cases=0,
                pass_rate=0.0,
                mean_faithfulness=0.0,
                mean_answer_relevance=0.0,
                mean_context_relevance=0.0,
                mean_citation_groundedness=0.0,
                mean_overall_score=0.0,
                results=[],
            )

        passed_count = sum(1 for r in results if r.scores.passed)
        return BatchEvalReport(
            total_cases=total,
            passed_cases=passed_count,
            pass_rate=round(passed_count / total, 4),
            mean_faithfulness=round(sum(r.scores.faithfulness for r in results) / total, 4),
            mean_answer_relevance=round(
                sum(r.scores.answer_relevance for r in results) / total, 4
            ),
            mean_context_relevance=round(
                sum(r.scores.context_relevance for r in results) / total, 4
            ),
            mean_citation_groundedness=round(
                sum(r.scores.citation_groundedness for r in results) / total, 4
            ),
            mean_overall_score=round(sum(r.scores.overall_score for r in results) / total, 4),
            results=results,
        )

    @staticmethod
    def _split_claims(answer: str) -> list[str]:
        cleaned = answer.strip()
        if not cleaned:
            return []
        return [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        return {
            tok.lower()
            for tok in _TOKEN_RE.findall(text)
            if tok.lower() not in _STOPWORDS and len(tok) > 1
        }

    def _text_support_score(self, claim: str, source_text: str) -> float:
        """Compute [0, 1] support of a claim by a source chunk."""
        claim_tokens = self._content_tokens(claim)
        source_tokens = self._content_tokens(source_text)
        if not claim_tokens or not source_tokens:
            return 0.0

        # Asymmetric containment: what fraction of claim's content words appear in source?
        containment = len(claim_tokens & source_tokens) / len(claim_tokens)

        # TF-IDF cosine similarity between claim and source
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
            mat = vec.fit_transform([claim, source_text])
            cosine = float((mat[0] @ mat[1].T).toarray()[0, 0])
        except ValueError:
            cosine = 0.0

        return float(np.clip(0.65 * containment + 0.35 * cosine, 0.0, 1.0))

    def _compute_faithfulness(self, claim_checks: list[ClaimCheck], is_refusal: bool) -> float:
        if not claim_checks:
            return 1.0 if is_refusal else 0.0
        supported_ratio = sum(1 for c in claim_checks if c.supported) / len(claim_checks)
        mean_support = sum(min(1.0, c.support_score / 0.65) for c in claim_checks) / len(
            claim_checks
        )
        return float(np.clip(0.6 * supported_ratio + 0.4 * mean_support, 0.0, 1.0))

    def _compute_answer_relevance(
        self, query: str, answer: str, reference_answer: str | None
    ) -> float:
        clean_answer = CITATION_PATTERN.sub("", answer).strip()
        if not clean_answer:
            return 0.0
        q_tokens = self._content_tokens(query)
        a_tokens = self._content_tokens(clean_answer)
        if not q_tokens or not a_tokens:
            return 0.0

        q_stems = {t[:5] if len(t) >= 5 else t for t in q_tokens}
        a_stems = {t[:5] if len(t) >= 5 else t for t in a_tokens}
        query_coverage = len(q_stems & a_stems) / len(q_stems)
        try:
            word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", use_idf=False)
            w_mat = word_vec.fit_transform([query, clean_answer])
            q_cos = float((w_mat[0] @ w_mat[1].T).toarray()[0, 0])
        except ValueError:
            q_cos = 0.0

        try:
            char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), use_idf=False)
            c_mat = char_vec.fit_transform([query.lower(), clean_answer.lower()])
            c_cos = float((c_mat[0] @ c_mat[1].T).toarray()[0, 0])
        except ValueError:
            c_cos = 0.0

        base_rel = float(
            np.clip(
                0.50 * query_coverage + 0.20 * q_cos + 0.30 * c_cos + 0.10 * (query_coverage > 0),
                0.0,
                1.0,
            )
        )

        if reference_answer:
            ref_score = self._text_support_score(reference_answer, clean_answer)
            return float(np.clip(0.5 * base_rel + 0.5 * ref_score, 0.0, 1.0))
        return base_rel

    def _compute_context_relevance(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        expected_doc_ids: list[str] | None,
    ) -> float:
        if not retrieved:
            return 0.0
        q_tokens = self._content_tokens(query)
        chunk_scores = [rc.score for rc in retrieved]
        top_score = max(chunk_scores)
        mean_score = sum(chunk_scores) / len(chunk_scores)

        # Union token coverage of query across retrieved chunks
        retrieved_tokens: set[str] = set()
        for rc in retrieved:
            retrieved_tokens |= self._content_tokens(rc.chunk.content)
        q_cov = len(q_tokens & retrieved_tokens) / max(1, len(q_tokens))

        base_ctx = float(np.clip(0.45 * q_cov + 0.35 * top_score + 0.20 * mean_score, 0.0, 1.0))

        if expected_doc_ids:
            retrieved_doc_ids = {rc.chunk.doc_id for rc in retrieved}
            doc_recall = len(set(expected_doc_ids) & retrieved_doc_ids) / len(set(expected_doc_ids))
            return float(np.clip(0.5 * base_ctx + 0.5 * doc_recall, 0.0, 1.0))
        return base_ctx

    @staticmethod
    def _compute_citation_groundedness(
        claim_checks: list[ClaimCheck],
        all_citations: list[str],
        valid_citations: list[str],
        invalid_citations: list[str],
    ) -> float:
        if not claim_checks:
            return 0.0
        if not all_citations:
            return 0.0

        valid_claim_ratio = sum(1 for c in claim_checks if c.citation_valid) / len(claim_checks)
        citation_precision = len(valid_citations) / max(1, len(valid_citations) + len(invalid_citations))
        return float(np.clip(0.65 * valid_claim_ratio + 0.35 * citation_precision, 0.0, 1.0))
