"""Tests for semantic cache hits, paraphrased matches, corpus invalidation, and telemetry."""

import pytest

from app.config import Settings
from app.embeddings import EmbeddingService
from app.semantic_cache import SemanticCache


@pytest.mark.asyncio
async def test_semantic_cache_hit_and_invalidation():
    settings = Settings(redis_url="memory", cache_similarity_threshold=0.78)
    embedder = EmbeddingService(settings)
    cache = SemanticCache(settings)

    q1 = "How does deadlock prevention break Coffman conditions?"
    q1_vec = await embedder.embed_query(q1)
    cache.store(
        query=q1,
        query_embedding=q1_vec,
        response_payload={
            "answer": "Deadlock prevention breaks Coffman conditions [1].",
            "input_tokens": 300,
            "output_tokens": 80,
            "estimated_cost_usd": 0.000093,
            "latency_ms": 420.0,
        },
    )

    # Exact hit
    exact = cache.lookup(q1, q1_vec)
    assert exact.hit is True
    assert exact.similarity == 1.0

    # Paraphrased semantic hit
    q2 = "Explain deadlock prevention and Coffman conditions in OS"
    q2_vec = await embedder.embed_query(q2)
    para = cache.lookup(q2, q2_vec)
    assert para.hit is True
    assert para.similarity >= 0.78

    # Unrelated query must MISS
    q3 = "What is consistent hashing in system design?"
    q3_vec = await embedder.embed_query(q3)
    miss = cache.lookup(q3, q3_vec)
    assert miss.hit is False

    # Corpus invalidation clears stale entries & increments version
    v_before = cache.get_corpus_version()
    v_after = cache.invalidate_corpus()
    assert v_after == v_before + 1
    assert cache.lookup(q1, q1_vec).hit is False
