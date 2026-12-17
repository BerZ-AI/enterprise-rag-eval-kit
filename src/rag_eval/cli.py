"""Typer CLI for ingesting documents, querying RAG, running evals, and serving FastAPI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from rag_eval.evaluator import RAGEvaluator
from rag_eval.ingestion import chunk_documents, load_directory, load_file
from rag_eval.models import EvalCase, ProviderConfig
from rag_eval.pipeline import RAGPipeline
from rag_eval.retrieval import HybridRetriever

app = typer.Typer(
    name="rag-eval",
    help="Enterprise RAG & Automated LLM Evaluation CLI.",
    no_args_is_help=True,
)
console = Console()


def _load_documents_from_path(source_path: Path):
    if source_path.is_dir():
        return load_directory(source_path)
    if source_path.is_file():
        return load_file(source_path)
    raise typer.BadParameter(f"Path not found: {source_path}")


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="File or directory of documents to ingest."),
    index_path: Path = typer.Option(
        Path(".rag_index/index.json"), "--index", "-i", help="Output JSON index path."
    ),
    chunk_size: int = typer.Option(500, "--chunk-size", help="Target chunk size in characters."),
    chunk_overlap: int = typer.Option(80, "--chunk-overlap", help="Overlap between chunks."),
) -> None:
    """Ingest and chunk documents into a persisted hybrid retrieval index."""
    docs = _load_documents_from_path(path)
    if not docs:
        console.print("[yellow]No supported documents found.[/yellow]")
        raise typer.Exit(code=1)

    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    retriever = HybridRetriever.load(index_path) if index_path.exists() else HybridRetriever()
    total = retriever.add_chunks(chunks)
    saved_to = retriever.save(index_path)
    console.print(
        f"[green]Indexed {len(docs)} document(s) into {len(chunks)} new chunk(s). "
        f"Total indexed chunks: {total}. Saved to {saved_to}[/green]"
    )


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask the RAG pipeline."),
    index_path: Path = typer.Option(
        Path(".rag_index/index.json"), "--index", "-i", help="Path to persisted JSON index."
    ),
    provider: str = typer.Option("local", "--provider", "-p", help="local | openai | bedrock"),
    model: str = typer.Option("local-extractive-v1", "--model", "-m", help="Model identifier."),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of chunks to retrieve."),
    evaluate: bool = typer.Option(
        True, "--eval/--no-eval", help="Run automated faithfulness & citation eval."
    ),
) -> None:
    """Query the indexed knowledge base and optionally evaluate the response."""
    if not index_path.exists():
        console.print(f"[red]Index not found at {index_path}. Run `rag-eval ingest` first.[/red]")
        raise typer.Exit(code=1)

    retriever = HybridRetriever.load(index_path)
    cfg = ProviderConfig(provider=provider, model=model)  # type: ignore[arg-type]
    pipeline = RAGPipeline(retriever=retriever, provider_config=cfg)
    response = pipeline.query(question, top_k=top_k)

    console.print(f"\n[bold cyan]Answer ({response.provider}/{response.model}):[/bold cyan]")
    console.print(response.answer)
    console.print(f"\n[dim]Citations: {response.citations_used} | Latency: {response.latency_ms} ms[/dim]")

    if evaluate:
        ev = RAGEvaluator()
        res = ev.evaluate_response(response)
        table = Table(title="Automated RAG Evaluation")
        table.add_column("Metric", style="bold")
        table.add_column("Score", justify="right")
        table.add_row("Faithfulness", f"{res.scores.faithfulness:.3f}")
        table.add_row("Answer Relevance", f"{res.scores.answer_relevance:.3f}")
        table.add_row("Context Relevance", f"{res.scores.context_relevance:.3f}")
        table.add_row("Citation Groundedness", f"{res.scores.citation_groundedness:.3f}")
        table.add_row("Overall", f"{res.scores.overall_score:.3f}")
        table.add_row("Passed", "[green]YES[/green]" if res.scores.passed else "[red]NO[/red]")
        console.print(table)


@app.command(name="eval")
def evaluate_dataset(
    dataset: Path = typer.Argument(..., help="Path to JSON file containing EvalCase list."),
    index_path: Path = typer.Option(
        Path(".rag_index/index.json"), "--index", "-i", help="Path to persisted JSON index."
    ),
    provider: str = typer.Option("local", "--provider", "-p", help="local | openai | bedrock"),
    model: str = typer.Option("local-extractive-v1", "--model", "-m", help="Model identifier."),
    top_k: int = typer.Option(4, "--top-k", "-k", help="Number of chunks to retrieve."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write JSON report to path."),
) -> None:
    """Run batch evaluation over an EvalCase JSON dataset."""
    if not index_path.exists():
        console.print(f"[red]Index not found at {index_path}. Run `rag-eval ingest` first.[/red]")
        raise typer.Exit(code=1)
    if not dataset.exists():
        console.print(f"[red]Dataset not found at {dataset}.[/red]")
        raise typer.Exit(code=1)

    raw_cases = json.loads(dataset.read_text(encoding="utf-8"))
    cases = [EvalCase(**item) for item in raw_cases]

    retriever = HybridRetriever.load(index_path)
    cfg = ProviderConfig(provider=provider, model=model)  # type: ignore[arg-type]
    pipeline = RAGPipeline(retriever=retriever, provider_config=cfg)
    report = RAGEvaluator().evaluate_batch(pipeline, cases, top_k=top_k)

    table = Table(title=f"Batch Evaluation Report ({report.passed_cases}/{report.total_cases} passed)")
    table.add_column("Metric", style="bold")
    table.add_column("Mean Score", justify="right")
    table.add_row("Pass Rate", f"{report.pass_rate:.1%}")
    table.add_row("Faithfulness", f"{report.mean_faithfulness:.3f}")
    table.add_row("Answer Relevance", f"{report.mean_answer_relevance:.3f}")
    table.add_row("Context Relevance", f"{report.mean_context_relevance:.3f}")
    table.add_row("Citation Groundedness", f"{report.mean_citation_groundedness:.3f}")
    table.add_row("Overall Score", f"{report.mean_overall_score:.3f}")
    console.print(table)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[green]Saved detailed report to {out}[/green]")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
    index_path: Optional[Path] = typer.Option(None, "--index", "-i", help="Optional index to preload."),
) -> None:
    """Start the FastAPI RAG & Evaluation server."""
    if index_path is not None:
        os.environ["RAG_INDEX_PATH"] = str(index_path)
    uvicorn.run("rag_eval.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
