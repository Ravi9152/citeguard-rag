"""Lightweight SQLite persistence for uploaded document metadata, chunks, and query telemetry."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.models import DocumentChunk, DocumentInfo, QueryResponse


class MetadataStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS query_logs (
                    query_id TEXT PRIMARY KEY,
                    question TEXT NOT NULL,
                    final_query TEXT NOT NULL,
                    refused INTEGER NOT NULL,
                    retry_count INTEGER NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    grounding_score REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    tokens_saved INTEGER NOT NULL,
                    cost_saved_usd REAL NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    response_json TEXT NOT NULL
                );
                """
            )

    def add_document(self, info: DocumentInfo, chunks: list[DocumentChunk]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, filename, subject, doc_type, page_count, chunk_count, file_size_bytes, uploaded_at, is_sample)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    info.doc_id,
                    info.filename,
                    info.subject,
                    info.doc_type,
                    info.page_count,
                    info.chunk_count,
                    info.file_size_bytes,
                    info.uploaded_at,
                    1 if info.is_sample else 0,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (info.doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks
                (chunk_id, doc_id, filename, subject, doc_type, page_number, chunk_index, text, char_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.filename,
                        c.subject,
                        c.doc_type,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        c.char_count,
                    )
                    for c in chunks
                ],
            )

    def list_documents(self) -> list[DocumentInfo]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY uploaded_at DESC"
            ).fetchall()
        return [
            DocumentInfo(
                doc_id=r["doc_id"],
                filename=r["filename"],
                subject=r["subject"],
                doc_type=r["doc_type"],
                page_count=r["page_count"],
                chunk_count=r["chunk_count"],
                file_size_bytes=r["file_size_bytes"],
                uploaded_at=r["uploaded_at"],
                is_sample=bool(r["is_sample"]),
            )
            for r in rows
        ]

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if not r:
            return None
        return DocumentInfo(
            doc_id=r["doc_id"],
            filename=r["filename"],
            subject=r["subject"],
            doc_type=r["doc_type"],
            page_count=r["page_count"],
            chunk_count=r["chunk_count"],
            file_size_bytes=r["file_size_bytes"],
            uploaded_at=r["uploaded_at"],
            is_sample=bool(r["is_sample"]),
        )

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def load_all_chunks(self) -> list[DocumentChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks ORDER BY doc_id, page_number, chunk_index"
            ).fetchall()
        return [DocumentChunk(**dict(r)) for r in rows]

    def get_page_chunks(self, doc_id: str, page_number: int) -> list[DocumentChunk]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? AND page_number = ? ORDER BY chunk_index",
                (doc_id, page_number),
            ).fetchall()
        return [DocumentChunk(**dict(r)) for r in rows]

    def log_query(self, resp: QueryResponse) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_logs
                (query_id, question, final_query, refused, retry_count, cache_hit, grounding_score,
                 latency_ms, tokens_saved, cost_saved_usd, retrieval_mode, created_at, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp.query_id,
                    resp.question,
                    resp.final_query,
                    1 if resp.refused else 0,
                    resp.retry_count,
                    1 if resp.cache_hit else 0,
                    resp.grounding_score,
                    resp.latency_ms,
                    resp.tokens_saved,
                    resp.cost_saved_usd,
                    resp.retrieval_mode,
                    now,
                    resp.model_dump_json(),
                ),
            )

    def get_recent_history(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT query_id, question, refused, retry_count, cache_hit, grounding_score, latency_ms, retrieval_mode, created_at FROM query_logs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_aggregate_stats(self) -> dict[str, float | int]:
        with self._connect() as conn:
            q_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(refused), 0) AS refusals,
                    COALESCE(SUM(CASE WHEN retry_count > 0 THEN 1 ELSE 0 END), 0) AS rewrites,
                    COALESCE(AVG(CASE WHEN refused = 0 THEN grounding_score END), 0.0) AS avg_grounding
                FROM query_logs
                """
            ).fetchone()
            d_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS docs,
                    COALESCE(SUM(page_count), 0) AS pages,
                    COALESCE(SUM(chunk_count), 0) AS chunks
                FROM documents
                """
            ).fetchone()

        total_q = int(q_row["total"] or 0)
        refusals = int(q_row["refusals"] or 0)
        rewrites = int(q_row["rewrites"] or 0)
        return {
            "total_documents": int(d_row["docs"] or 0),
            "total_pages": int(d_row["pages"] or 0),
            "total_chunks": int(d_row["chunks"] or 0),
            "total_queries": total_q,
            "refusal_count": refusals,
            "refusal_rate_pct": round((refusals / total_q) * 100.0, 1) if total_q else 0.0,
            "rewrite_count": rewrites,
            "rewrite_rate_pct": round((rewrites / total_q) * 100.0, 1) if total_q else 0.0,
            "avg_grounding_score": round(float(q_row["avg_grounding"] or 0.0), 3),
        }
