"""Self-Corrective Guardrailed RAG orchestrated with LangGraph StateGraph.

Graph flow:
  check_cache --(hit)--> END
              --(miss)--> retrieve -> grade_documents
                                        --(relevant)--> generate -> verify_grounding
                                        --(retry)-----> rewrite_query -> retrieve
                                        --(exhausted)-> refuse -> END

  verify_grounding --(grounded)--> cache_store -> END
                   --(retry)-----> rewrite_query -> retrieve
                   --(exhausted)-> refuse -> END
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from app.config import Settings
from app.embeddings import EmbeddingService
from app.hybrid_retriever import HybridRetriever
from app.llm import LLMService
from app.models import (
    Citation,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
    TraceStep,
)
from app.semantic_cache import SemanticCache


class RAGState(TypedDict, total=False):
    query_id: str
    question: str
    current_query: str
    subject_filter: str | None
    doc_ids: list[str] | None
    retrieval_mode: RetrievalMode
    use_cache: bool
    use_self_correction: bool
    top_k: int

    query_embedding: list[float]
    cache_hit: bool
    cache_similarity: float | None
    matched_cached_query: str | None
    cached_response: dict[str, Any] | None

    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    retry_count: int
    rewritten_queries: list[str]
    grade_summary: str

    answer: str
    cited_indices: list[int]
    citations: list[Citation]
    grounding_score: float
    is_grounded: bool
    grounding_reason: str

    refused: bool
    refusal_reason: str | None

    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    tokens_saved: int
    cost_saved_usd: float
    baseline_latency_saved_ms: float

    trace: list[TraceStep]
    started_at: float


class CiteGuardRAGGraph:
    """Compiles and executes the CiteGuard self-corrective LangGraph pipeline."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingService,
        retriever: HybridRetriever,
        llm: LLMService,
        cache: SemanticCache,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.retriever = retriever
        self.llm = llm
        self.cache = cache
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(RAGState)

        workflow.add_node("check_cache", self._node_check_cache)
        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("grade_documents", self._node_grade_documents)
        workflow.add_node("rewrite_query", self._node_rewrite_query)
        workflow.add_node("generate", self._node_generate)
        workflow.add_node("verify_grounding", self._node_verify_grounding)
        workflow.add_node("refuse", self._node_refuse)
        workflow.add_node("cache_store", self._node_cache_store)

        workflow.set_entry_point("check_cache")

        workflow.add_conditional_edges(
            "check_cache",
            self._route_after_cache,
            {"hit": END, "miss": "retrieve"},
        )
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self._route_after_grade,
            {"generate": "generate", "rewrite": "rewrite_query", "refuse": "refuse"},
        )
        workflow.add_edge("rewrite_query", "retrieve")
        workflow.add_edge("generate", "verify_grounding")
        workflow.add_conditional_edges(
            "verify_grounding",
            self._route_after_verify,
            {"cache_store": "cache_store", "rewrite": "rewrite_query", "refuse": "refuse"},
        )
        workflow.add_edge("cache_store", END)
        workflow.add_edge("refuse", END)

        return workflow.compile()

    @staticmethod
    def _append_trace(state: RAGState, step: TraceStep) -> list[TraceStep]:
        return [*state.get("trace", []), step]

    async def _node_check_cache(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = await self.embedder.embed_query(state["question"])

        if not state.get("use_cache", True) or not self.settings.cache_enabled:
            step = TraceStep(
                node="check_cache",
                label="Semantic Cache",
                status="skipped",
                duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                summary="Semantic cache bypassed for this query.",
                details={"backend": self.cache.backend_label},
            )
            return {
                "query_embedding": q_vec,
                "cache_hit": False,
                "trace": self._append_trace(state, step),
            }

        res = self.cache.lookup(
            query=state["question"],
            query_embedding=q_vec,
            subject_filter=state.get("subject_filter"),
            doc_ids=state.get("doc_ids"),
            retrieval_mode=state.get("retrieval_mode", "hybrid"),
        )
        dt = round((time.perf_counter() - t0) * 1000, 2)

        if res.hit and res.response_payload is not None:
            orig_tokens = int(res.response_payload.get("input_tokens", 0)) + int(
                res.response_payload.get("output_tokens", 0)
            )
            orig_cost = float(res.response_payload.get("estimated_cost_usd", 0.0))
            orig_latency = float(res.response_payload.get("latency_ms", 0.0))
            saved_ms = max(0.0, round(orig_latency - dt, 2))
            self.cache.record_hit(
                latency_ms=dt,
                latency_saved_ms=saved_ms,
                tokens_saved=orig_tokens,
                cost_saved_usd=orig_cost,
            )
            step = TraceStep(
                node="check_cache",
                label="Semantic Cache",
                status="hit",
                duration_ms=dt,
                summary=f"Cache HIT ({res.similarity:.3f} similarity >= {self.cache.threshold:.2f}). Saved {orig_tokens} tokens.",
                details={
                    "backend": self.cache.backend_label,
                    "similarity": res.similarity,
                    "threshold": self.cache.threshold,
                    "matched_query": res.matched_query,
                    "tokens_saved": orig_tokens,
                    "cost_saved_usd": orig_cost,
                    "latency_saved_ms": saved_ms,
                },
            )
            return {
                "query_embedding": q_vec,
                "cache_hit": True,
                "cache_similarity": res.similarity,
                "matched_cached_query": res.matched_query,
                "cached_response": res.response_payload,
                "tokens_saved": orig_tokens,
                "cost_saved_usd": orig_cost,
                "baseline_latency_saved_ms": saved_ms,
                "trace": self._append_trace(state, step),
            }

        step = TraceStep(
            node="check_cache",
            label="Semantic Cache",
            status="miss",
            duration_ms=dt,
            summary=f"Cache MISS (best similarity {res.similarity:.3f} < {self.cache.threshold:.2f}). Proceeding to retrieval.",
            details={
                "backend": self.cache.backend_label,
                "best_similarity": res.similarity,
                "threshold": self.cache.threshold,
            },
        )
        return {
            "query_embedding": q_vec,
            "cache_hit": False,
            "cache_similarity": res.similarity,
            "trace": self._append_trace(state, step),
        }

    def _route_after_cache(self, state: RAGState) -> Literal["hit", "miss"]:
        return "hit" if state.get("cache_hit") else "miss"

    async def _node_retrieve(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["current_query"]
        mode = state.get("retrieval_mode", "hybrid")
        q_vec = state.get("query_embedding") if state.get("retry_count", 0) == 0 else None

        chunks = await self.retriever.search(
            query=query,
            mode=mode,
            top_k=state.get("top_k", self.settings.top_k_final),
            subject_filter=state.get("subject_filter"),
            doc_ids=state.get("doc_ids"),
            query_vector=q_vec,
        )
        dt = round((time.perf_counter() - t0) * 1000, 2)
        attempt = state.get("retry_count", 0) + 1
        retrieval_summary = (
            f"Fetched {len(chunks)} candidate chunks via HYBRID (RRF k={self.settings.rrf_k})."
            if mode == "hybrid"
            else f"Fetched {len(chunks)} candidate chunks via {mode.upper()}."
        )
        step = TraceStep(
            node="retrieve",
            label=f"Hybrid Retrieval (#{attempt})" if mode == "hybrid" else f"{mode.upper()} Retrieval (#{attempt})",
            status="ok",
            duration_ms=dt,
            summary=retrieval_summary,
            details={
                "attempt": attempt,
                "query_used": query,
                "mode": mode,
                "candidates": [
                    {
                        "doc": f"{c.filename} p.{c.page_number}",
                        "rrf": c.rrf_score,
                        "dense": c.dense_score,
                        "bm25": c.bm25_score,
                    }
                    for c in chunks
                ],
            },
        )
        return {
            "retrieved_chunks": chunks,
            "trace": self._append_trace(state, step),
        }

    async def _node_grade_documents(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("retrieved_chunks", [])
        query = state["current_query"]

        graded: list[RetrievedChunk] = []
        relevant: list[RetrievedChunk] = []
        for ch in chunks:
            score, is_rel, reason = await self.llm.grade_chunk(query, ch)
            updated = ch.model_copy(
                update={
                    "relevance_score": score,
                    "is_relevant": is_rel,
                    "grader_reason": reason,
                }
            )
            graded.append(updated)
            if is_rel:
                relevant.append(updated)

        relevant.sort(key=lambda c: (c.relevance_score, c.rrf_score), reverse=True)
        dt = round((time.perf_counter() - t0) * 1000, 2)
        max_score = max((c.relevance_score for c in graded), default=0.0)
        passed = len(relevant) >= self.settings.min_relevant_chunks

        if passed:
            summary = f"PASS: {len(relevant)}/{len(graded)} chunks relevant (top score {max_score:.2f})."
            status: Literal["ok", "rewrite", "refused"] = "ok"
        else:
            # Peek whether a real synonym rewrite exists so trace status matches actual transition
            can_retry = (
                state.get("use_self_correction", True)
                and not self.llm.is_obviously_out_of_scope(state["question"])
                and state.get("retry_count", 0) < self.settings.max_retries
            )
            if can_retry:
                probe_rw = await self.llm.rewrite_query(
                    original_query=state["question"],
                    current_query=query,
                    attempt=state.get("retry_count", 0) + 1,
                )
                can_retry = probe_rw.strip().lower() != query.strip().lower()
            status = "rewrite" if can_retry else "refused"
            summary = (
                f"LOW RELEVANCE ({len(relevant)}/{len(graded)} passed, top {max_score:.2f}). "
                + ("Triggering query rewrite loop." if can_retry else "No matching notes or synonym expansion — refusing safely.")
            )

        step = TraceStep(
            node="grade_documents",
            label="Relevance Grader",
            status=status,
            duration_ms=dt,
            summary=summary,
            details={
                "passed": len(relevant),
                "total": len(graded),
                "threshold": self.settings.relevance_threshold,
                "max_score": round(max_score, 3),
                "can_rewrite": status == "rewrite",
                "top_reasons": [
                    {"doc": f"{c.filename} p.{c.page_number}", "score": c.relevance_score, "relevant": c.is_relevant, "reason": c.grader_reason}
                    for c in graded[:4]
                ],
            },
        )
        return {
            "retrieved_chunks": graded,
            "relevant_chunks": relevant,
            "grade_summary": summary,
            "trace": self._append_trace(state, step),
        }

    def _route_after_grade(self, state: RAGState) -> Literal["generate", "rewrite", "refuse"]:
        if len(state.get("relevant_chunks", [])) >= self.settings.min_relevant_chunks:
            return "generate"
        if self.llm.is_obviously_out_of_scope(state["question"]):
            return "refuse"
        last_trace = state.get("trace", [])[-1] if state.get("trace") else None
        can_rewrite = bool(last_trace and last_trace.details.get("can_rewrite"))
        if (
            can_rewrite
            and state.get("use_self_correction", True)
            and state.get("retry_count", 0) < self.settings.max_retries
        ):
            return "rewrite"
        return "refuse"

    async def _node_rewrite_query(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        new_retry = state.get("retry_count", 0) + 1
        prev_query = state["current_query"]
        rewritten = await self.llm.rewrite_query(
            original_query=state["question"],
            current_query=prev_query,
            attempt=new_retry,
            failed_reason=state.get("grade_summary", ""),
        )
        dt = round((time.perf_counter() - t0) * 1000, 2)
        rewritten_list = [*state.get("rewritten_queries", []), rewritten]

        step = TraceStep(
            node="rewrite_query",
            label=f"Query Rewriter (#{new_retry})",
            status="rewrite",
            duration_ms=dt,
            summary=f"Rewrote query for retry #{new_retry}/{self.settings.max_retries}.",
            details={
                "from_query": prev_query,
                "to_query": rewritten,
                "retry": new_retry,
                "max_retries": self.settings.max_retries,
            },
        )
        return {
            "current_query": rewritten,
            "retry_count": new_retry,
            "rewritten_queries": rewritten_list,
            "trace": self._append_trace(state, step),
        }

    async def _node_generate(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("relevant_chunks", [])[: self.settings.top_k_final]
        gen = await self.llm.generate_answer(state["question"], chunks)
        dt = round((time.perf_counter() - t0) * 1000, 2)
        cost = self.llm.estimate_cost_usd(gen.input_tokens, gen.output_tokens)

        citations: list[Citation] = []
        for display_pos, idx in enumerate(gen.cited_indices, start=1):
            if 1 <= idx <= len(chunks):
                ch = chunks[idx - 1]
                citations.append(
                    Citation(
                        index=display_pos,
                        chunk_id=ch.chunk_id,
                        doc_id=ch.doc_id,
                        filename=ch.filename,
                        subject=ch.subject,
                        page_number=ch.page_number,
                        excerpt=ch.text[:260].replace("\n", " ").strip(),
                        full_text=ch.text,
                        relevance_score=ch.relevance_score,
                        rrf_score=ch.rrf_score,
                        dense_score=ch.dense_score,
                        bm25_score=ch.bm25_score,
                    )
                )

        step = TraceStep(
            node="generate",
            label="Cited Generator",
            status="ok",
            duration_ms=dt,
            summary=f"Generated grounded draft citing {len(citations)} exact PDF page(s) ({gen.input_tokens + gen.output_tokens} tok).",
            details={
                "llm_provider": self.llm.provider,
                "input_tokens": gen.input_tokens,
                "output_tokens": gen.output_tokens,
                "estimated_cost_usd": cost,
                "cited_pages": [f"{c.filename} p.{c.page_number}" for c in citations],
            },
        )
        return {
            "answer": gen.answer,
            "cited_indices": gen.cited_indices,
            "citations": citations,
            "input_tokens": state.get("input_tokens", 0) + gen.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + gen.output_tokens,
            "estimated_cost_usd": round(state.get("estimated_cost_usd", 0.0) + cost, 6),
            "trace": self._append_trace(state, step),
        }

    async def _node_verify_grounding(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = state.get("relevant_chunks", [])[: self.settings.top_k_final]
        faithfulness, is_grounded, reason = await self.llm.verify_grounding(
            question=state["question"],
            answer=state.get("answer", ""),
            chunks=chunks,
        )
        dt = round((time.perf_counter() - t0) * 1000, 2)
        status: Literal["ok", "rewrite", "refused"] = "ok"
        if not is_grounded:
            can_retry = (
                state.get("use_self_correction", True)
                and state.get("retry_count", 0) < self.settings.max_retries
            )
            status = "rewrite" if can_retry else "refused"

        step = TraceStep(
            node="verify_grounding",
            label="Hallucination Guardrail",
            status=status,
            duration_ms=dt,
            summary=f"{'VERIFIED' if is_grounded else 'UNGROUNDED'} (faithfulness {faithfulness:.2f}). {reason}",
            details={
                "faithfulness": faithfulness,
                "threshold": self.settings.grounding_threshold,
                "grounded": is_grounded,
                "reason": reason,
            },
        )
        return {
            "grounding_score": faithfulness,
            "is_grounded": is_grounded,
            "grounding_reason": reason,
            "grade_summary": reason,
            "trace": self._append_trace(state, step),
        }

    def _route_after_verify(self, state: RAGState) -> Literal["cache_store", "rewrite", "refuse"]:
        if state.get("is_grounded"):
            return "cache_store"
        if (
            state.get("use_self_correction", True)
            and state.get("retry_count", 0) < self.settings.max_retries
        ):
            return "rewrite"
        return "refuse"

    async def _node_refuse(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        out_of_scope = self.llm.is_obviously_out_of_scope(state["question"])
        if out_of_scope:
            reason = "Query is outside the scope of your uploaded college notes and placement prep PDFs."
        elif state.get("retry_count", 0) > 0:
            reason = (
                f"After {state['retry_count']} self-corrective query rewrite(s), no uploaded PDF page "
                "contained sufficiently relevant evidence to answer without hallucinating."
            )
        else:
            reason = "No uploaded PDF page cleared the relevance and grounding guardrails."

        answer = (
            "I can't answer this from your uploaded notes and placement PDFs.\n\n"
            f"**Why CiteGuard refused:** {reason}\n\n"
            "**What you can do:**\n"
            "- Upload a PDF covering this topic in the **Library** tab.\n"
            "- Try rephrasing with exact syllabus keywords (e.g., *deadlock prevention*, *BCNF*, *LRU paging*, *B+ tree*)."
        )
        dt = round((time.perf_counter() - t0) * 1000, 2)
        total_ms = round((time.perf_counter() - state["started_at"]) * 1000, 2)
        self.cache.record_miss(total_ms)

        step = TraceStep(
            node="refuse",
            label="Guardrail Refusal",
            status="refused",
            duration_ms=dt,
            summary="Safely refused to prevent hallucination outside PDF sources.",
            details={"reason": reason, "retries_attempted": state.get("retry_count", 0)},
        )
        return {
            "answer": answer,
            "citations": [],
            "refused": True,
            "refusal_reason": reason,
            "grounding_score": 0.0,
            "trace": self._append_trace(state, step),
        }

    async def _node_cache_store(self, state: RAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        total_ms = round((time.perf_counter() - state["started_at"]) * 1000, 2)
        self.cache.record_miss(total_ms)

        payload_to_cache = {
            "final_query": state["current_query"],
            "answer": state["answer"],
            "refused": False,
            "citations": [c.model_dump() for c in state.get("citations", [])],
            "retrieved_chunks": [c.model_dump() for c in state.get("retrieved_chunks", [])],
            "rewritten_queries": state.get("rewritten_queries", []),
            "retry_count": state.get("retry_count", 0),
            "grounding_score": state.get("grounding_score", 0.0),
            "latency_ms": total_ms,
            "input_tokens": state.get("input_tokens", 0),
            "output_tokens": state.get("output_tokens", 0),
            "estimated_cost_usd": state.get("estimated_cost_usd", 0.0),
        }
        if state.get("use_cache", True) and self.settings.cache_enabled:
            self.cache.store(
                query=state["question"],
                query_embedding=state["query_embedding"],
                response_payload=payload_to_cache,
                subject_filter=state.get("subject_filter"),
                doc_ids=state.get("doc_ids"),
                retrieval_mode=state.get("retrieval_mode", "hybrid"),
            )
            status: Literal["ok", "skipped"] = "ok"
            summary = f"Stored grounded response in {self.cache.backend_label.upper()} semantic cache (TTL {self.cache.ttl // 3600}h)."
        else:
            status = "skipped"
            summary = "Skipped caching because cache toggle was off."

        dt = round((time.perf_counter() - t0) * 1000, 2)
        step = TraceStep(
            node="cache_store",
            label="Cache Write",
            status=status,
            duration_ms=dt,
            summary=summary,
            details={"backend": self.cache.backend_label, "ttl_seconds": self.cache.ttl},
        )
        return {
            "refused": False,
            "trace": self._append_trace(state, step),
        }

    async def run(self, req: QueryRequest) -> QueryResponse:
        started = time.perf_counter()
        query_id = uuid.uuid4().hex[:12]

        init_state: RAGState = {
            "query_id": query_id,
            "question": req.question.strip(),
            "current_query": req.question.strip(),
            "subject_filter": req.subject_filter,
            "doc_ids": req.doc_ids,
            "retrieval_mode": req.retrieval_mode,
            "use_cache": req.use_cache,
            "use_self_correction": req.use_self_correction,
            "top_k": req.top_k or self.settings.top_k_final,
            "retry_count": 0,
            "rewritten_queries": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
            "tokens_saved": 0,
            "cost_saved_usd": 0.0,
            "baseline_latency_saved_ms": 0.0,
            "trace": [],
            "started_at": started,
        }

        final_state = await self.graph.ainvoke(init_state)
        total_ms = round((time.perf_counter() - started) * 1000, 2)

        if final_state.get("cache_hit") and final_state.get("cached_response"):
            cached = final_state["cached_response"]
            orig_latency = float(cached.get("latency_ms", 0.0))
            accurate_saved_ms = max(0.0, round(orig_latency - total_ms, 2))
            return QueryResponse(
                query_id=query_id,
                question=req.question.strip(),
                final_query=cached.get("final_query", req.question.strip()),
                answer=cached["answer"],
                refused=False,
                citations=[Citation(**c) for c in cached.get("citations", [])],
                retrieved_chunks=[RetrievedChunk(**c) for c in cached.get("retrieved_chunks", [])],
                trace=final_state.get("trace", []),
                rewritten_queries=cached.get("rewritten_queries", []),
                retry_count=int(cached.get("retry_count", 0)),
                cache_hit=True,
                cache_similarity=final_state.get("cache_similarity"),
                matched_cached_query=final_state.get("matched_cached_query"),
                grounding_score=float(cached.get("grounding_score", 0.0)),
                retrieval_mode=req.retrieval_mode,
                latency_ms=total_ms,
                baseline_latency_saved_ms=accurate_saved_ms,
                input_tokens=0,
                output_tokens=0,
                tokens_saved=int(final_state.get("tokens_saved", 0)),
                estimated_cost_usd=0.0,
                cost_saved_usd=float(final_state.get("cost_saved_usd", 0.0)),
                llm_provider=self.llm.provider,
                embedding_provider=self.embedder.provider,
            )

        return QueryResponse(
            query_id=query_id,
            question=req.question.strip(),
            final_query=final_state.get("current_query", req.question.strip()),
            answer=final_state.get("answer", ""),
            refused=bool(final_state.get("refused", False)),
            refusal_reason=final_state.get("refusal_reason"),
            citations=final_state.get("citations", []),
            retrieved_chunks=final_state.get("retrieved_chunks", []),
            trace=final_state.get("trace", []),
            rewritten_queries=final_state.get("rewritten_queries", []),
            retry_count=int(final_state.get("retry_count", 0)),
            cache_hit=False,
            cache_similarity=final_state.get("cache_similarity"),
            grounding_score=float(final_state.get("grounding_score", 0.0)),
            retrieval_mode=req.retrieval_mode,
            latency_ms=total_ms,
            input_tokens=int(final_state.get("input_tokens", 0)),
            output_tokens=int(final_state.get("output_tokens", 0)),
            estimated_cost_usd=float(final_state.get("estimated_cost_usd", 0.0)),
            llm_provider=self.llm.provider,
            embedding_provider=self.embedder.provider,
        )
