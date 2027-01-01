"""FastAPI entry point for CiteGuard RAG — Guardrailed Self-Corrective Academic RAG."""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.hybrid_retriever import HybridRetriever
from app.llm import LLMService
from app.models import (
    DocType,
    DocumentInfo,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SystemMetrics,
)
from app.pdf_processor import extract_pdf_chunks
from app.rag_graph import CiteGuardRAGGraph
from app.seed import generate_sample_pdfs
from app.semantic_cache import SemanticCache
from app.store import MetadataStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("citeguard")

settings = get_settings()


class AppContainer:
    store: MetadataStore
    embedder: EmbeddingService
    retriever: HybridRetriever
    llm: LLMService
    cache: SemanticCache
    rag_graph: CiteGuardRAGGraph
    uploads_dir: Path


container = AppContainer()


async def _bootstrap_corpus() -> None:
    """Restore persisted chunks or auto-seed sample BTech CS notes on first boot."""
    existing_docs = container.store.list_documents()
    if existing_docs:
        chunks = container.store.load_all_chunks()
        container.retriever.hydrate_from_chunks(chunks)
        # Ensure Qdrant in-memory mode also has vectors populated
        if "memory" in container.retriever.backend_label:
            await container.retriever.index_chunks(chunks)
        logger.info("Restored %d documents (%d chunks).", len(existing_docs), len(chunks))
        return

    if not settings.auto_seed:
        return

    sample_dir = settings.sample_docs_dir
    if not sample_dir.is_absolute():
        sample_dir = (Path(__file__).resolve().parents[1] / sample_dir).resolve()
    specs = generate_sample_pdfs(sample_dir)

    for spec in specs:
        pdf_path: Path = spec["path"]
        dest_path = container.uploads_dir / spec["filename"]
        if not dest_path.exists():
            shutil.copy2(pdf_path, dest_path)

        doc_id, page_count, chunks = extract_pdf_chunks(
            pdf_path=dest_path,
            subject=spec["subject"],
            doc_type=spec["doc_type"],
            doc_id=spec["doc_id"],
            filename_override=spec["filename"],
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        info = DocumentInfo(
            doc_id=doc_id,
            filename=spec["filename"],
            subject=spec["subject"],
            doc_type=spec["doc_type"],
            page_count=page_count,
            chunk_count=len(chunks),
            file_size_bytes=dest_path.stat().st_size,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            is_sample=True,
        )
        container.store.add_document(info, chunks)
        await container.retriever.index_chunks(chunks)
        logger.info("Seeded %s (%d pages, %d chunks).", info.filename, page_count, len(chunks))


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    container.uploads_dir = settings.data_dir / "uploads"
    container.uploads_dir.mkdir(parents=True, exist_ok=True)

    container.store = MetadataStore(settings.data_dir / "citeguard.db")
    container.embedder = EmbeddingService(settings)
    container.retriever = HybridRetriever(settings, container.embedder)
    container.llm = LLMService(settings)
    container.cache = SemanticCache(settings)
    container.rag_graph = CiteGuardRAGGraph(
        settings=settings,
        embedder=container.embedder,
        retriever=container.retriever,
        llm=container.llm,
        cache=container.cache,
    )

    await _bootstrap_corpus()
    logger.info(
        "CiteGuard ready | llm=%s | embed=%s | vector=%s | cache=%s",
        container.llm.provider,
        container.embedder.provider,
        container.retriever.backend_label,
        container.cache.backend_label,
    )
    yield


app = FastAPI(
    title="CiteGuard RAG API",
    version="1.0.0",
    description="Guardrailed Self-Corrective RAG System for College Notes & Placement Prep",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


def _deduplicate_page_chunks(texts: list[str]) -> str:
    """Stitch overlapping chunks from the same PDF page without repeating overlapping sentences."""
    if not texts:
        return ""
    merged = texts[0].strip()
    for nxt in texts[1:]:
        nxt_clean = nxt.strip()
        if not nxt_clean:
            continue
        # Find longest suffix of merged matching prefix of nxt_clean
        max_ol = min(len(merged), len(nxt_clean), 420)
        overlap = 0
        for length in range(max_ol, 20, -1):
            if merged.endswith(nxt_clean[:length]):
                overlap = length
                break
        if overlap > 0:
            remainder = nxt_clean[overlap:].lstrip()
            if remainder:
                merged = f"{merged} {remainder}"
        else:
            merged = f"{merged}\n\n{nxt_clean}"
    return merged


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    docs = container.store.list_documents()
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version="1.0.0",
        llm_provider=container.llm.provider,
        embedding_provider=container.embedder.provider,
        vector_backend=container.retriever.backend_label,
        cache_backend=container.cache.backend_label,
        documents_indexed=len(docs),
        chunks_indexed=container.retriever.chunk_count,
        demo_locked=(settings.environment == "production" and settings.protect_demo_docs),
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_rag(req: QueryRequest) -> QueryResponse:
    if container.retriever.chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents are indexed yet. Upload a PDF first.",
        )
    response = await container.rag_graph.run(req)
    container.store.log_query(response)
    return response


@app.get("/api/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    return container.store.list_documents()


MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@app.post("/api/documents/upload", response_model=DocumentInfo)
async def upload_document(
    file: UploadFile = File(...),
    subject: str = Form("General CS"),
    doc_type: DocType = Form("notes"),
) -> DocumentInfo:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    safe_name = Path(file.filename).name.replace(" ", "_")
    doc_id = f"doc_{uuid.uuid4().hex[:10]}"
    dest_path = container.uploads_dir / f"{doc_id}_{safe_name}"

    total_bytes = 0
    first_chunk = b""
    try:
        with dest_path.open("wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                if total_bytes == 0:
                    first_chunk = chunk[:8]
                    if not first_chunk.startswith(b"%PDF-"):
                        raise HTTPException(status_code=400, detail="Invalid PDF file header.")
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds 25 MB limit.")
                out_f.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    try:
        _, page_count, chunks = extract_pdf_chunks(
            pdf_path=dest_path,
            subject=subject.strip() or "General CS",
            doc_type=doc_type,
            doc_id=doc_id,
            filename_override=safe_name,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

    if not chunks:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No selectable text found in PDF. Scanned image-only PDFs require OCR.",
        )

    info = DocumentInfo(
        doc_id=doc_id,
        filename=safe_name,
        subject=subject.strip() or "General CS",
        doc_type=doc_type,
        page_count=page_count,
        chunk_count=len(chunks),
        file_size_bytes=total_bytes,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        is_sample=False,
    )
    container.store.add_document(info, chunks)
    await container.retriever.index_chunks(chunks)
    # Invalidate semantic cache since corpus changed
    container.cache.invalidate_corpus()
    return info


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    doc = container.store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if doc.is_sample and settings.protect_demo_docs and settings.environment == "production":
        raise HTTPException(
            status_code=403,
            detail="Demo Pack PDFs are read-only in the live showcase. Upload your own PDF to test deletion.",
        )

    container.retriever.delete_document(doc_id)
    container.store.delete_document(doc_id)

    for candidate in (
        container.uploads_dir / f"{doc_id}_{doc.filename}",
        container.uploads_dir / doc.filename,
    ):
        candidate.unlink(missing_ok=True)

    new_ver = container.cache.invalidate_corpus()
    return {"deleted": doc_id, "filename": doc.filename, "corpus_version": new_ver}


@app.get("/api/documents/{doc_id}/page/{page_number}")
async def get_document_page(doc_id: str, page_number: int) -> dict:
    doc = container.store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    chunks = container.store.get_page_chunks(doc_id, page_number)
    if not chunks:
        raise HTTPException(status_code=404, detail="Page not found in indexed chunks.")
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "subject": doc.subject,
        "page_number": page_number,
        "page_count": doc.page_count,
        "chunks": [c.model_dump() for c in chunks],
        "full_text": _deduplicate_page_chunks([c.text for c in chunks]),
    }


@app.get("/api/documents/{doc_id}/file")
async def download_document_file(doc_id: str):
    doc = container.store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    candidates = [
        container.uploads_dir / f"{doc_id}_{doc.filename}",
        container.uploads_dir / doc.filename,
    ]
    for path in candidates:
        if path.exists():
            return FileResponse(path, media_type="application/pdf", filename=doc.filename)
    raise HTTPException(status_code=404, detail="PDF file missing on disk.")


@app.get("/api/metrics", response_model=SystemMetrics)
async def get_metrics() -> SystemMetrics:
    stats = container.store.get_aggregate_stats()
    return SystemMetrics(
        total_documents=int(stats["total_documents"]),
        total_pages=int(stats["total_pages"]),
        total_chunks=int(stats["total_chunks"]),
        total_queries=int(stats["total_queries"]),
        refusal_count=int(stats["refusal_count"]),
        refusal_rate_pct=float(stats["refusal_rate_pct"]),
        rewrite_count=int(stats["rewrite_count"]),
        rewrite_rate_pct=float(stats["rewrite_rate_pct"]),
        avg_grounding_score=float(stats["avg_grounding_score"]),
        corpus_version=container.cache.get_corpus_version(),
        llm_provider=container.llm.provider,
        embedding_provider=container.embedder.provider,
        vector_backend=container.retriever.backend_label,
        cache=container.cache.get_metrics(),
    )


@app.post("/api/cache/clear")
async def clear_cache() -> dict:
    if settings.environment == "production" and settings.protect_demo_docs:
        raise HTTPException(
            status_code=403,
            detail="Clearing the shared cache is locked in the public demo showcase.",
        )
    container.cache.clear_entries()
    return {"cleared": True, "backend": container.cache.backend_label}


@app.get("/api/history")
async def get_history(limit: int = 20) -> list[dict]:
    return container.store.get_recent_history(limit=min(max(limit, 1), 100))


@app.get("/api/eval/results")
async def get_eval_results() -> dict:
    candidates = [
        Path("./eval/latest_results.json"),
        Path(__file__).resolve().parents[1] / "eval" / "latest_results.json",
        Path(__file__).resolve().parents[2] / "eval" / "latest_results.json",
        Path("/eval/latest_results.json"),
    ]
    eval_file = next((p for p in candidates if p.exists()), None)
    if eval_file is None:
        return {"available": False, "message": "Run `python eval/run_eval.py` to generate Ragas benchmark results."}
    return {"available": True, **json.loads(eval_file.read_text(encoding="utf-8"))}
