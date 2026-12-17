"""End-to-end integration tests for RAGPipeline + RAGEvaluator."""

from pathlib import Path

from rag_eval.evaluator import RAGEvaluator
from rag_eval.ingestion import load_directory
from rag_eval.models import EvalCase
from rag_eval.pipeline import RAGPipeline


def test_end_to_end_pipeline_and_batch_eval() -> None:
    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
    docs = load_directory(sample_dir)
    assert len(docs) >= 2

    pipeline = RAGPipeline()
    total_chunks = pipeline.ingest_documents(docs)
    assert total_chunks >= 2

    cases = [
        EvalCase(
            case_id="c1",
            query="What encryption standard is required for production data at rest?",
            expected_doc_ids=["security_policy"],
        ),
        EvalCase(
            case_id="c2",
            query="Within how many minutes must Sev-1 alerts be acknowledged?",
            expected_doc_ids=["sla_runbook"],
        ),
    ]
    report = RAGEvaluator().evaluate_batch(pipeline, cases, top_k=3)
    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.pass_rate == 1.0
    assert report.mean_faithfulness >= 0.7
    assert report.mean_citation_groundedness >= 0.7
