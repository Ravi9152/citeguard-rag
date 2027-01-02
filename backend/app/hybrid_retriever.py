"""Hybrid Retriever combining Qdrant dense vector search + BM25Okapi keyword search + Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import Settings
from app.embeddings import EmbeddingService
from app.models import DocumentChunk, RetrievalMode, RetrievedChunk
from app.pdf_processor import tokenize_academic

logger = logging.getLogger(__name__)

try:
    import sqlite3 as _sqlite3  # noqa: F401
    _HAS_SQLITE = True
except Exception:
    _HAS_SQLITE = False

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchAny,
        MatchValue,
        PointStruct,
        VectorParams,
    )
    _HAS_QDRANT = True
except Exception:
    QdrantClient = Any  # type: ignore[assignment,misc]
    _HAS_QDRANT = False


def reciprocal_rank_fusion(
    dense_results: list[tuple[str, float]],
    bm25_results: list[tuple[str, float]],
    k: int = 60,
    weight_dense: float = 0.55,
    weight_bm25: float = 0.45,
) -> dict[str, dict[str, float | int | None]]:
    """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF).

    score(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))
    """
    fused: dict[str, dict[str, float | int | None]] = {}

    for rank, (cid, score) in enumerate(dense_results, start=1):
        entry = fused.setdefault(
            cid,
            {"rrf": 0.0, "dense_score": 0.0, "bm25_score": 0.0, "dense_rank": None, "bm25_rank": None},
        )
        entry["dense_score"] = float(score)
        entry["dense_rank"] = rank
        entry["rrf"] = float(entry["rrf"] or 0.0) + (weight_dense / (k + rank))

    for rank, (cid, score) in enumerate(bm25_results, start=1):
        entry = fused.setdefault(
            cid,
            {"rrf": 0.0, "dense_score": 0.0, "bm25_score": 0.0, "dense_rank": None, "bm25_rank": None},
        )
        entry["bm25_score"] = float(score)
        entry["bm25_rank"] = rank
        entry["rrf"] = float(entry["rrf"] or 0.0) + (weight_bm25 / (k + rank))

    return fused


def _chunk_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"citeguard:{chunk_id}"))


class HybridRetriever:
    """Manages Qdrant vector collection alongside an in-sync BM25Okapi inverted index."""

    def __init__(self, settings: Settings, embedder: EmbeddingService) -> None:
        self.settings = settings
        self.embedder = embedder
        self.collection = settings.qdrant_collection
        self.backend_label = "qdrant-memory"
        self._vectors: dict[str, np.ndarray] = {}
        self.client = self._connect_qdrant()
        if self.client is not None:
            self._ensure_collection()

        # In-memory chunk store + BM25 index (rebuilt cleanly on mutations / boot)
        self._chunks: dict[str, DocumentChunk] = {}
        self._bm25_ids: list[str] = []
        self._bm25_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def _connect_qdrant(self):
        url = (self.settings.qdrant_url or "").strip()
        if _HAS_QDRANT and url and url.lower() not in {"memory", ":memory:"}:
            try:
                client = QdrantClient(
                    url=url,
                    api_key=self.settings.qdrant_api_key or None,
                    timeout=10.0,
                )
                client.get_collections()
                self.backend_label = f"qdrant ({url})"
                return client
            except Exception as exc:
                logger.warning("Qdrant at %s unreachable (%s); falling back to in-memory vector store.", url, exc)
        if _HAS_QDRANT and _HAS_SQLITE:
            try:
                self.backend_label = "qdrant-memory"
                return QdrantClient(location=":memory:")
            except Exception as exc:
                logger.warning("Qdrant local memory unavailable (%s); using NumPy vector index.", exc)
        self.backend_label = "numpy-memory"
        return None

    def _ensure_collection(self) -> None:
        if self.client is None:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            info = self.client.get_collection(self.collection)
            vectors_cfg = info.config.params.vectors
            current_size = getattr(vectors_cfg, "size", None)
            if current_size is not None and current_size != self.embedder.dim:
                logger.info("Recreating Qdrant collection %s for dim=%d", self.collection, self.embedder.dim)
                self.client.delete_collection(self.collection)
                existing.remove(self.collection)

        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
            )

    def _rebuild_bm25(self) -> None:
        if not self._chunks:
            self._bm25_ids = []
            self._bm25_tokens = []
            self._bm25 = None
            return
        self._bm25_ids = list(self._chunks.keys())
        self._bm25_tokens = [
            tokenize_academic(
                f"{c.subject} {c.filename} {c.text}",
                remove_stopwords=True,
                stem=True,
            )
            for c in self._chunks.values()
        ]
        self._bm25 = BM25Okapi(self._bm25_tokens)

    def hydrate_from_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Restore BM25 index from persisted chunks on backend startup."""
        self._chunks = {c.chunk_id: c for c in chunks}
        self._rebuild_bm25()

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def get_doc_chunks(self, doc_id: str) -> list[DocumentChunk]:
        return [c for c in self._chunks.values() if c.doc_id == doc_id]

    async def index_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed chunks and upsert into both Qdrant and BM25 index."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = await self.embedder.embed_texts(texts)

        if self.client is not None and vectors and vectors[0]:
            actual_dim = len(vectors[0])
            if actual_dim != self.embedder.dim:
                self.embedder.dim = actual_dim
            self._ensure_collection()

        points: list = []
        for ch, vec in zip(chunks, vectors, strict=True):
            self._chunks[ch.chunk_id] = ch
            if self.client is None:
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                self._vectors[ch.chunk_id] = arr / norm if norm > 1e-12 else arr
            else:
                points.append(
                    PointStruct(
                        id=_chunk_point_id(ch.chunk_id),
                        vector=vec,
                        payload=ch.model_dump(),
                    )
                )

        if self.client is not None:
            # Upsert in safe batches
            batch_size = 64
            for i in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection,
                    points=points[i : i + batch_size],
                    wait=True,
                )
        self._rebuild_bm25()
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove a document's chunks from both vector store and BM25 index."""
        to_remove = [cid for cid, c in self._chunks.items() if c.doc_id == doc_id]
        if not to_remove:
            return 0

        if self.client is not None:
            self.client.delete(
                collection_name=self.collection,
                points_selector=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
                wait=True,
            )
        for cid in to_remove:
            self._chunks.pop(cid, None)
            self._vectors.pop(cid, None)
        self._rebuild_bm25()
        return len(to_remove)

    def _build_qdrant_filter(
        self,
        subject_filter: str | None = None,
        doc_ids: list[str] | None = None,
    ):
        conditions = []
        if subject_filter and subject_filter.lower() != "all":
            conditions.append(FieldCondition(key="subject", match=MatchValue(value=subject_filter)))
        if doc_ids:
            conditions.append(FieldCondition(key="doc_id", match=MatchAny(any=doc_ids)))
        return Filter(must=conditions) if conditions else None

    async def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int | None = None,
        subject_filter: str | None = None,
        doc_ids: list[str] | None = None,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunks:
            return []

        final_k = top_k or self.settings.top_k_final
        dense_k = max(self.settings.top_k_dense, final_k)
        bm25_k = max(self.settings.top_k_bm25, final_k)

        dense_results: list[tuple[str, float]] = []
        if mode in {"hybrid", "vector"}:
            q_vec = query_vector or await self.embedder.embed_query(query)
            if self.client is not None:
                q_filter = self._build_qdrant_filter(subject_filter, doc_ids)
                response = self.client.query_points(
                    collection_name=self.collection,
                    query=q_vec,
                    query_filter=q_filter,
                    limit=dense_k,
                    with_payload=True,
                )
                for hit in response.points:
                    payload = hit.payload or {}
                    cid = str(payload.get("chunk_id", ""))
                    if cid in self._chunks:
                        dense_results.append((cid, float(hit.score)))
            else:
                q_arr = np.asarray(q_vec, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_arr))
                if q_norm > 1e-12:
                    q_arr = q_arr / q_norm
                allowed_doc_ids = set(doc_ids) if doc_ids else None
                scored_dense: list[tuple[str, float]] = []
                for cid, vec in self._vectors.items():
                    ch = self._chunks.get(cid)
                    if not ch:
                        continue
                    if subject_filter and subject_filter.lower() != "all" and ch.subject != subject_filter:
                        continue
                    if allowed_doc_ids is not None and ch.doc_id not in allowed_doc_ids:
                        continue
                    scored_dense.append((cid, float(np.dot(q_arr, vec))))
                scored_dense.sort(key=lambda x: x[1], reverse=True)
                dense_results = scored_dense[:dense_k]

        bm25_results: list[tuple[str, float]] = []
        if mode in {"hybrid", "bm25"} and self._bm25 is not None:
            q_tokens = tokenize_academic(query, remove_stopwords=True, stem=True)
            if q_tokens:
                scores = self._bm25.get_scores(q_tokens)
                allowed_doc_ids = set(doc_ids) if doc_ids else None
                ranked = []
                for idx, score in enumerate(scores):
                    if score <= 0:
                        continue
                    cid = self._bm25_ids[idx]
                    ch = self._chunks.get(cid)
                    if not ch:
                        continue
                    if subject_filter and subject_filter.lower() != "all" and ch.subject != subject_filter:
                        continue
                    if allowed_doc_ids is not None and ch.doc_id not in allowed_doc_ids:
                        continue
                    ranked.append((cid, float(score)))
                ranked.sort(key=lambda x: x[1], reverse=True)
                bm25_results = ranked[:bm25_k]

        if mode == "vector":
            w_dense, w_bm25 = 1.0, 0.0
        elif mode == "bm25":
            w_dense, w_bm25 = 0.0, 1.0
        else:
            w_dense = self.settings.rrf_weight_dense
            w_bm25 = self.settings.rrf_weight_bm25

        fused = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            k=self.settings.rrf_k,
            weight_dense=w_dense,
            weight_bm25=w_bm25,
        )

        ordered = sorted(fused.items(), key=lambda x: float(x[1]["rrf"] or 0.0), reverse=True)
        out: list[RetrievedChunk] = []
        for cid, meta in ordered[:final_k]:
            ch = self._chunks[cid]
            out.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    filename=ch.filename,
                    subject=ch.subject,
                    doc_type=ch.doc_type,
                    page_number=ch.page_number,
                    chunk_index=ch.chunk_index,
                    text=ch.text,
                    dense_score=round(float(meta["dense_score"] or 0.0), 4),
                    bm25_score=round(float(meta["bm25_score"] or 0.0), 4),
                    rrf_score=round(float(meta["rrf"] or 0.0), 5),
                    dense_rank=meta["dense_rank"],  # type: ignore[arg-type]
                    bm25_rank=meta["bm25_rank"],  # type: ignore[arg-type]
                )
            )
        return out
