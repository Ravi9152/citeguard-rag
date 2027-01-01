"""Pydantic schemas for requests, responses, citations, pipeline trace, and telemetry."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DocType = Literal["notes", "pyq", "syllabus", "other"]
RetrievalMode = Literal["hybrid", "vector", "bm25"]


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    subject: str
    doc_type: DocType = "notes"
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str
    char_count: int


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    subject: str
    doc_type: DocType = "notes"
    page_count: int
    chunk_count: int
    file_size_bytes: int
    uploaded_at: str
    is_sample: bool = False


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    subject: str
    doc_type: DocType = "notes"
    page_number: int
    chunk_index: int
    text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    relevance_score: float = 0.0
    is_relevant: bool = False
    grader_reason: str = ""


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    subject: str
    page_number: int
    excerpt: str
    full_text: str
    relevance_score: float
    rrf_score: float
    dense_score: float
    bm25_score: float


class TraceStep(BaseModel):
    node: str
    label: str
    status: Literal["ok", "hit", "miss", "rewrite", "refused", "skipped", "error"]
    duration_ms: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1200)
    subject_filter: str | None = None
    doc_ids: list[str] | None = None
    retrieval_mode: RetrievalMode = "hybrid"
    use_cache: bool = True
    use_self_correction: bool = True
    top_k: int | None = Field(default=None, ge=1, le=12)


class QueryResponse(BaseModel):
    query_id: str
    question: str
    final_query: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    retry_count: int = 0
    cache_hit: bool = False
    cache_similarity: float | None = None
    matched_cached_query: str | None = None
    grounding_score: float = 0.0
    retrieval_mode: RetrievalMode = "hybrid"
    latency_ms: float = 0.0
    baseline_latency_saved_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_saved: int = 0
    estimated_cost_usd: float = 0.0
    cost_saved_usd: float = 0.0
    llm_provider: str = "local"
    embedding_provider: str = "local"


class CacheMetrics(BaseModel):
    hits: int = 0
    misses: int = 0
    hit_rate_pct: float = 0.0
    cached_entries: int = 0
    similarity_threshold: float = 0.84
    avg_hit_latency_ms: float = 0.0
    avg_miss_latency_ms: float = 0.0
    total_latency_saved_ms: float = 0.0
    total_tokens_saved: int = 0
    total_cost_saved_usd: float = 0.0
    backend: str = "memory"


class SystemMetrics(BaseModel):
    total_documents: int = 0
    total_pages: int = 0
    total_chunks: int = 0
    total_queries: int = 0
    refusal_count: int = 0
    refusal_rate_pct: float = 0.0
    rewrite_count: int = 0
    rewrite_rate_pct: float = 0.0
    avg_grounding_score: float = 0.0
    corpus_version: int = 1
    llm_provider: str = "local"
    embedding_provider: str = "local"
    vector_backend: str = "qdrant-memory"
    cache: CacheMetrics = Field(default_factory=CacheMetrics)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    llm_provider: str
    embedding_provider: str
    vector_backend: str
    cache_backend: str
    documents_indexed: int
    chunks_indexed: int
    demo_locked: bool = False
