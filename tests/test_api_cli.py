"""Tests for FastAPI endpoints and Typer CLI commands."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_eval.api import create_app
from rag_eval.cli import app as cli_app


def test_fastapi_lifecycle() -> None:
    client = TestClient(create_app())

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["indexed_chunks"] == 0

    # Query before ingest returns 400
    pre_q = client.post("/query", json={"query": "What is the SLA?"})
    assert pre_q.status_code == 400

    ingest_res = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "doc_id": "sla",
                    "content": "The inference API has a 99.95% uptime SLA across two zones.",
                    "source": "sla.md",
                }
            ]
        },
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["total_chunks"] == 1

    stats_res = client.get("/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["unique_documents"] == 1

    q_res = client.post(
        "/query", json={"query": "What is the inference API uptime SLA?", "evaluate": True}
    )
    assert q_res.status_code == 200
    body = q_res.json()
    assert "[sla#0]" in body["rag"]["answer"]
    assert body["evaluation"]["scores"]["passed"] is True

    eval_res = client.post(
        "/evaluate",
        json={
            "cases": [
                {
                    "case_id": "sla_case",
                    "query": "What is the uptime SLA?",
                    "expected_doc_ids": ["sla"],
                }
            ]
        },
    )
    assert eval_res.status_code == 200
    assert eval_res.json()["passed_cases"] == 1


def test_cli_ingest_query_and_eval(tmp_path: Path) -> None:
    runner = CliRunner()
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "data" / "sample_docs"
    dataset = root / "data" / "sample_eval_dataset.json"
    index_path = tmp_path / "index.json"
    report_path = tmp_path / "report.json"

    res_ingest = runner.invoke(
        cli_app, ["ingest", str(docs_dir), "--index", str(index_path)]
    )
    assert res_ingest.exit_code == 0, res_ingest.output
    assert index_path.exists()

    res_query = runner.invoke(
        cli_app,
        ["query", "How long must audit logs be retained?", "--index", str(index_path)],
    )
    assert res_query.exit_code == 0, res_query.output
    assert "365 days" in res_query.output

    res_eval = runner.invoke(
        cli_app,
        [
            "eval",
            str(dataset),
            "--index",
            str(index_path),
            "--out",
            str(report_path),
        ],
    )
    assert res_eval.exit_code == 0, res_eval.output
    assert report_path.exists()
    report_data = json.loads(report_path.read_text(encoding="utf-8"))
    assert report_data["total_cases"] == 3
    assert report_data["passed_cases"] == 3
