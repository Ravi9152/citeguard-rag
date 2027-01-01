"""Integration tests for the full CiteGuard LangGraph Self-Corrective RAG pipeline."""

from pathlib import Path

import pytest

from app.config import Settings
from app.embeddings import EmbeddingService
from app.hybrid_retriever import HybridRetriever
from app.llm import LLMService
from app.models import QueryRequest
from app.pdf_processor import extract_pdf_chunks
from app.rag_graph import CiteGuardRAGGraph
from app.seed import generate_sample_pdfs
from app.semantic_cache import SemanticCache


@pytest.fixture
async def rag_system(tmp_path: Path) -> CiteGuardRAGGraph:
    settings = Settings(
        data_dir=tmp_path / "data",
        qdrant_url="memory",
        redis_url="memory",
        llm_provider="local",
        embedding_provider="local",
        cache_similarity_threshold=0.80,
    )
    embedder = EmbeddingService(settings)
    retriever = HybridRetriever(settings, embedder)
    llm = LLMService(settings)
    cache = SemanticCache(settings)

    specs = generate_sample_pdfs(tmp_path / "samples")
    for spec in specs:
        _, _, chunks = extract_pdf_chunks(
            pdf_path=spec["path"],
            subject=spec["subject"],
            doc_type=spec["doc_type"],
            doc_id=spec["doc_id"],
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        await retriever.index_chunks(chunks)

    return CiteGuardRAGGraph(settings, embedder, retriever, llm, cache)


@pytest.mark.asyncio
async def test_grounded_cited_answer(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(
        QueryRequest(question="What is the time complexity of Banker's Algorithm safety check?")
    )
    assert resp.refused is False
    assert resp.cache_hit is False
    assert len(resp.citations) >= 1
    assert resp.citations[0].index == 1
    assert resp.citations[0].filename == "OS_Unit3_Deadlocks_Paging.pdf"
    assert resp.citations[0].page_number == 2
    assert "[1]" in resp.answer
    assert "O(m" in resp.answer or "Banker" in resp.answer
    assert resp.grounding_score >= 0.35


@pytest.mark.asyncio
async def test_semantic_cache_hit_on_second_query(rag_system: CiteGuardRAGGraph):
    r1 = await rag_system.run(QueryRequest(question="Why do databases prefer B+ trees over B-trees?"))
    assert r1.cache_hit is False
    assert r1.refused is False

    r2 = await rag_system.run(QueryRequest(question="Why do databases prefer B+ trees over B-trees?"))
    assert r2.cache_hit is True
    assert r2.cache_similarity == 1.0
    assert r2.tokens_saved > 0
    assert r2.trace[0].status == "hit"


@pytest.mark.asyncio
async def test_out_of_scope_refusal_guardrail(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(
        QueryRequest(question="Who won the 2026 IPL final and give me a butter chicken recipe?")
    )
    assert resp.refused is True
    assert len(resp.citations) == 0
    assert any(step.node == "refuse" for step in resp.trace)


@pytest.mark.asyncio
async def test_self_corrective_rewrite_loop(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(
        QueryRequest(
            question="How do I stop things from getting stuck waiting forever?",
            use_self_correction=True,
        )
    )
    # Either retrieves deadlock directly or rewrites and succeeds
    assert resp.refused is False
    assert any(c.filename == "OS_Unit3_Deadlocks_Paging.pdf" for c in resp.citations)


@pytest.mark.asyncio
async def test_cs_out_of_scope_transformer_refused(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(
        QueryRequest(
            question="Explain Transformer self-attention mechanism and positional encoding.",
            use_self_correction=True,
        )
    )
    assert resp.refused is True
    assert len(resp.citations) == 0


@pytest.mark.asyncio
async def test_no_pdf_running_header_noise(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(
        QueryRequest(question="Why do databases prefer B+ Trees over B-Trees for range queries?")
    )
    assert resp.refused is False
    assert "CiteGuard Demo Pack" not in resp.answer
    assert all("CiteGuard Demo Pack" not in c.full_text for c in resp.citations)


@pytest.mark.asyncio
async def test_acid_answer_includes_durability(rag_system: CiteGuardRAGGraph):
    resp = await rag_system.run(QueryRequest(question="Explain ACID properties in DBMS."))
    assert resp.refused is False
    assert "Durability" in resp.answer
    assert "Atomicity" in resp.answer
    # Assert no orphan "1." / "2." heading artifacts
    assert " 1. [" not in resp.answer
    assert " 2. [" not in resp.answer
    # Assert every citation chip maps to a unique (filename, page_number)
    page_keys = [(c.filename, c.page_number) for c in resp.citations]
    assert len(page_keys) == len(set(page_keys))


@pytest.mark.asyncio
async def test_bplus_paraphrase_semantic_cache_hit(rag_system: CiteGuardRAGGraph):
    r1 = await rag_system.run(
        QueryRequest(question="Why do databases prefer B+ Trees over B-Trees for range queries?")
    )
    assert r1.cache_hit is False

    r2 = await rag_system.run(
        QueryRequest(question="Why are B+ trees better than B-trees for database range scans?")
    )
    assert r2.cache_hit is True
    assert r2.tokens_saved > 0
