"""CiteGuard RAG Evaluation Harness.

Compares 3 pipeline configurations on eval/golden_dataset.json:
  1. Naive Vector RAG (dense-only, no self-correction, no guardrail)
  2. Hybrid RRF RAG (BM25 + Qdrant dense vector + RRF, no self-correction)
  3. CiteGuard Self-Corrective RAG (Hybrid RRF + LangGraph rewrite loop + hallucination guardrail)

Also measures Redis semantic cache latency & token savings on repeated/paraphrased queries.
Pass `--use-ragas` with OPENAI_API_KEY configured to additionally execute the official `ragas` library!

Usage:
  cd backend && python ../eval/run_eval.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.embeddings import EmbeddingService
from app.hybrid_retriever import HybridRetriever
from app.llm import LLMService
from app.models import QueryRequest
from app.pdf_processor import extract_pdf_chunks, tokenize_academic
from app.rag_graph import CiteGuardRAGGraph
from app.seed import generate_sample_pdfs
from app.semantic_cache import SemanticCache


def compute_context_precision(retrieved_chunks, expected_doc: str, expected_page: int) -> float:
    if not retrieved_chunks:
        return 0.0
    hits = 0
    weighted_sum = 0.0
    for rank, ch in enumerate(retrieved_chunks, start=1):
        if ch.filename == expected_doc and ch.page_number == expected_page:
            hits += 1
            weighted_sum += hits / rank
    return round(weighted_sum / hits, 4) if hits > 0 else 0.0


def compute_context_recall(retrieved_chunks, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    corpus = " ".join(c.text for c in retrieved_chunks).lower()
    matched = sum(1 for kw in expected_keywords if kw.lower() in corpus)
    return round(matched / len(expected_keywords), 4)


def compute_answer_relevancy(question: str, answer: str) -> float:
    q_toks = set(tokenize_academic(question, remove_stopwords=True, stem=True))
    a_toks = set(tokenize_academic(answer, remove_stopwords=True, stem=True))
    if not q_toks or not a_toks:
        return 0.0
    return round(min(1.0, (len(q_toks & a_toks) / len(q_toks)) * 1.15), 4)


async def evaluate_config(
    name: str,
    rag: CiteGuardRAGGraph,
    dataset: list[dict],
    mode: str,
    use_self_correction: bool,
    apply_guardrail: bool,
) -> dict:
    rag.cache.clear_entries()

    in_scope_faithfulness: list[float] = []
    in_scope_relevancy: list[float] = []
    in_scope_precision: list[float] = []
    in_scope_recall: list[float] = []
    citation_hits = 0
    in_scope_total = 0

    oos_refused = 0
    oos_total = 0
    false_refusals = 0
    rewrite_triggers = 0
    latencies: list[float] = []
    per_item: list[dict] = []

    for item in dataset:
        t0 = time.perf_counter()
        if apply_guardrail:
            resp = await rag.run(
                QueryRequest(
                    question=item["question"],
                    retrieval_mode=mode,  # type: ignore[arg-type]
                    use_cache=False,
                    use_self_correction=use_self_correction,
                )
            )
            dt = (time.perf_counter() - t0) * 1000
            chunks_used = resp.retrieved_chunks
            answer = resp.answer
            refused = resp.refused
            grounding = resp.grounding_score
            citations = resp.citations
            retries = resp.retry_count
        else:
            # Baseline pipeline without guardrail/self-correction (never refuses -> hallucinates on OOS)
            chunks_used = await rag.retriever.search(item["question"], mode=mode, top_k=5)  # type: ignore[arg-type]
            for c in chunks_used:
                sc, rel, rsn = await rag.llm.grade_chunk(item["question"], c)
                c.relevance_score = sc
                c.is_relevant = rel
                c.grader_reason = rsn
            gen = await rag.llm.generate_answer(item["question"], chunks_used)
            grounding, _, _ = await rag.llm.verify_grounding(item["question"], gen.answer, chunks_used)
            dt = (time.perf_counter() - t0) * 1000
            answer = gen.answer
            refused = False
            citations = [
                type("C", (), {"filename": chunks_used[i - 1].filename, "page_number": chunks_used[i - 1].page_number})()
                for i in gen.cited_indices
                if 1 <= i <= len(chunks_used)
            ]
            retries = 0

        latencies.append(dt)
        if retries > 0:
            rewrite_triggers += 1

        if item["category"] == "out_of_scope":
            oos_total += 1
            if refused:
                oos_refused += 1
            per_item.append({
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "refused": refused,
                "correct": refused,
                "latency_ms": round(dt, 2),
            })
        else:
            in_scope_total += 1
            if refused:
                false_refusals += 1
            f_score = grounding if not refused else 0.0
            r_score = compute_answer_relevancy(item["question"], answer) if not refused else 0.0
            p_score = compute_context_precision(chunks_used, item["expected_doc"], item["expected_page"])
            rec_score = compute_context_recall(chunks_used, item["expected_keywords"])
            page_cited = any(
                c.filename == item["expected_doc"] and c.page_number == item["expected_page"]
                for c in citations
            )
            if page_cited:
                citation_hits += 1

            in_scope_faithfulness.append(f_score)
            in_scope_relevancy.append(r_score)
            in_scope_precision.append(p_score)
            in_scope_recall.append(rec_score)
            per_item.append({
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "refused": refused,
                "page_cited": page_cited,
                "retries": retries,
                "faithfulness": round(f_score, 3),
                "context_precision": p_score,
                "context_recall": rec_score,
                "latency_ms": round(dt, 2),
            })

    avg = lambda vals: round(sum(vals) / len(vals), 4) if vals else 0.0
    lat_sorted = sorted(latencies)
    p95 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2) if lat_sorted else 0.0

    return {
        "name": name,
        "retrieval_mode": mode,
        "self_correction": use_self_correction,
        "guardrail_enabled": apply_guardrail,
        "metrics": {
            "faithfulness": avg(in_scope_faithfulness),
            "answer_relevancy": avg(in_scope_relevancy),
            "context_precision": avg(in_scope_precision),
            "context_recall": avg(in_scope_recall),
            "citation_accuracy": round(citation_hits / in_scope_total, 4) if in_scope_total else 0.0,
            "refusal_accuracy": round(oos_refused / oos_total, 4) if oos_total else 0.0,
            "false_refusal_rate": round(false_refusals / in_scope_total, 4) if in_scope_total else 0.0,
            "rewrite_trigger_rate": round(rewrite_triggers / len(dataset), 4) if dataset else 0.0,
            "avg_latency_ms": round(avg(latencies), 2),
            "p95_latency_ms": p95,
        },
        "samples": per_item,
    }


async def benchmark_semantic_cache(rag: CiteGuardRAGGraph) -> dict:
    rag.cache.clear_entries()
    pairs = [
        (
            "What are the four necessary Coffman conditions for a deadlock?",
            "Explain deadlock Coffman conditions in operating systems",
        ),
        (
            "Why do databases prefer B+ Trees over B-Trees for range queries?",
            "Why prefer B+ tree indexing over B-tree for DBMS range queries?",
        ),
        (
            "What is the time complexity of Banker's Algorithm safety check?",
            "Explain Banker's algorithm safety check time complexity",
        ),
        (
            "Compare FIFO and LRU page replacement and explain Belady's Anomaly.",
            "Compare FIFO and LRU page replacement Belady anomaly",
        ),
    ]
    miss_latencies = []
    hit_latencies = []
    hits = 0
    tokens_saved = 0

    for cold_q, warm_q in pairs:
        r_cold = await rag.run(QueryRequest(question=cold_q, use_cache=True))
        miss_latencies.append(r_cold.latency_ms)
        r_warm = await rag.run(QueryRequest(question=warm_q, use_cache=True))
        if r_warm.cache_hit:
            hits += 1
            hit_latencies.append(r_warm.latency_ms)
            tokens_saved += r_warm.tokens_saved

    avg_miss = round(sum(miss_latencies) / len(miss_latencies), 2) if miss_latencies else 0.0
    avg_hit = round(sum(hit_latencies) / len(hit_latencies), 2) if hit_latencies else 0.0
    speedup = round(avg_miss / avg_hit, 2) if avg_hit > 0 else 0.0
    return {
        "paraphrase_pairs_tested": len(pairs),
        "cache_hits": hits,
        "hit_rate_pct": round((hits / len(pairs)) * 100.0, 1),
        "avg_miss_latency_ms": avg_miss,
        "avg_hit_latency_ms": avg_hit,
        "latency_speedup_x": speedup,
        "tokens_saved": tokens_saved,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CiteGuard RAG configurations.")
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "golden_dataset.json"))
    parser.add_argument("--output", default=str(ROOT / "eval" / "latest_results.json"))
    parser.add_argument("--use-ragas", action="store_true", help="Also run official ragas library (requires OPENAI_API_KEY).")
    args = parser.parse_args()

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            qdrant_url="memory",
            redis_url="memory",
            cache_similarity_threshold=0.78,
        )
        embedder = EmbeddingService(settings)
        retriever = HybridRetriever(settings, embedder)
        llm = LLMService(settings)
        cache = SemanticCache(settings)

        specs = generate_sample_pdfs(ROOT / "sample_docs")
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

        rag = CiteGuardRAGGraph(settings, embedder, retriever, llm, cache)

        naive = await evaluate_config(
            "Naive Vector RAG", rag, dataset, mode="vector", use_self_correction=False, apply_guardrail=False
        )
        hybrid = await evaluate_config(
            "Hybrid RRF (BM25 + Qdrant)", rag, dataset, mode="hybrid", use_self_correction=False, apply_guardrail=False
        )
        citeguard = await evaluate_config(
            "CiteGuard (Self-Corrective + Guardrails)", rag, dataset, mode="hybrid", use_self_correction=True, apply_guardrail=True
        )
        cache_bench = await benchmark_semantic_cache(rag)

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset_size": len(dataset),
            "in_scope_queries": sum(1 for d in dataset if d["category"] != "out_of_scope"),
            "out_of_scope_queries": sum(1 for d in dataset if d["category"] == "out_of_scope"),
            "llm_provider": llm.provider,
            "embedding_provider": embedder.provider,
            "methodology": (
                "ragas-official"
                if args.use_ragas
                else "ragas-compatible-deterministic (pass --use-ragas with OPENAI_API_KEY for LLM-judge scoring)"
            ),
            "configurations": [naive, hybrid, citeguard],
            "semantic_cache_benchmark": cache_bench,
        }

        if args.use_ragas:
            try:
                from datasets import Dataset  # type: ignore
                from ragas import evaluate  # type: ignore
                from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness  # type: ignore

                print("Running official Ragas evaluation via LLM judge...")
                rows = []
                for item in dataset:
                    if item["category"] == "out_of_scope":
                        continue
                    r = await rag.run(QueryRequest(question=item["question"], use_cache=False))
                    rows.append(
                        {
                            "question": item["question"],
                            "answer": r.answer,
                            "contexts": [c.full_text for c in r.citations] or [c.text for c in r.retrieved_chunks[:3]],
                            "ground_truth": ", ".join(item["expected_keywords"]),
                        }
                    )
                ds = Dataset.from_list(rows)
                ragas_res = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
                report["ragas_official_scores"] = dict(ragas_res)
            except Exception as exc:
                report["ragas_official_error"] = str(exc)

        out_path = Path(args.output)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print("\n=== CiteGuard RAG Benchmark Results ===")
        header = f"{'Pipeline':<42} {'Faith':>7} {'Relev':>7} {'Prec':>7} {'Recall':>7} {'CiteAcc':>8} {'Refusal':>8} {'AvgMs':>7}"
        print(header)
        print("-" * len(header))
        for cfg in report["configurations"]:
            m = cfg["metrics"]
            print(
                f"{cfg['name']:<42} {m['faithfulness']:>7.3f} {m['answer_relevancy']:>7.3f} "
                f"{m['context_precision']:>7.3f} {m['context_recall']:>7.3f} "
                f"{m['citation_accuracy']:>8.3f} {m['refusal_accuracy']:>8.3f} {m['avg_latency_ms']:>7.2f}"
            )
        print("\nSemantic Cache Benchmark:", json.dumps(cache_bench, indent=2))
        print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
