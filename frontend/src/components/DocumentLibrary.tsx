"use client";

import { useRef, useState, type DragEvent } from "react";
import { api, type DocType, type DocumentInfo } from "@/lib/api";

interface DocumentLibraryProps {
  documents: DocumentInfo[];
  vectorBackend?: string;
  onRefresh: () => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DocumentLibrary({
  documents,
  vectorBackend = "qdrant",
  onRefresh,
}: DocumentLibraryProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [subject, setSubject] = useState("Operating Systems");
  const [docType, setDocType] = useState<DocType>("notes");
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const backendLabel = vectorBackend.includes("numpy")
    ? "In-Memory Vector + BM25"
    : vectorBackend.includes("memory")
    ? "Qdrant (mem) + BM25"
    : "Qdrant + BM25";

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && dropped.name.toLowerCase().endsWith(".pdf")) {
      setFile(dropped);
      setError(null);
    } else {
      setError("Please select a .pdf file.");
    }
  };

  const handleUpload = async () => {
    if (!file || uploading) return;
    setUploading(true);
    setError(null);
    setMessage(null);
    try {
      const info = await api.uploadDocument(file, subject, docType);
      setMessage(
        `Indexed "${info.filename}" (${info.page_count} pages → ${info.chunk_count} chunks). Semantic cache invalidated.`
      );
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (doc: DocumentInfo) => {
    setError(null);
    setMessage(null);
    try {
      await api.deleteDocument(doc.doc_id);
      setConfirmDeleteId(null);
      setMessage(`Removed "${doc.filename}" and invalidated semantic cache.`);
      await onRefresh();
    } catch (err) {
      setConfirmDeleteId(null);
      setError(err instanceof Error ? err.message : "Delete failed.");
    }
  };

  const totalPages = documents.reduce((s, d) => s + d.page_count, 0);
  const totalChunks = documents.reduce((s, d) => s + d.chunk_count, 0);

  return (
    <div className="library-grid">
      <section className="card card-pad">
        <div className="panel-title">Upload Notes / PYQ PDF</div>
        <p className="panel-subtitle" style={{ marginTop: 3, marginBottom: 14 }}>
          Each page is chunked independently so citations always map to the exact page number.
        </p>

        <div
          className={`upload-zone ${dragActive ? "drag-active" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
        >
          <input
            ref={inputRef}
            type="file"
            accept="application/pdf"
            hidden
            onChange={(e) => {
              const selected = e.target.files?.[0] ?? null;
              setFile(selected);
              setError(null);
            }}
          />
          <strong>{file ? file.name : "Drop PDF here or click to browse"}</strong>
          <p>{file ? formatBytes(file.size) : "Text-based PDFs up to 25 MB"}</p>
        </div>

        <div className="form-field">
          <label htmlFor="subject-input">Subject Tag</label>
          <input
            id="subject-input"
            className="text-input"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
            placeholder="e.g. Computer Networks, Compiler Design"
          />
        </div>

        <div className="form-field">
          <label htmlFor="doctype-select">Document Type</label>
          <select
            id="doctype-select"
            className="text-input"
            value={docType}
            onChange={(e) => setDocType(e.target.value as DocType)}
          >
            <option value="notes">Lecture Notes</option>
            <option value="pyq">Placement PYQ</option>
            <option value="syllabus">Syllabus / Handout</option>
            <option value="other">Other</option>
          </select>
        </div>

        <button
          type="button"
          className="btn-primary"
          disabled={!file || uploading}
          onClick={() => void handleUpload()}
        >
          {uploading ? "Chunking & Indexing…" : `Index into ${backendLabel}`}
        </button>

        {message && (
          <div
            className="badge grounded"
            style={{ display: "block", marginTop: 12, borderRadius: 8, padding: "8px 11px" }}
          >
            {message}
          </div>
        )}
        {error && (
          <div className="error-banner" style={{ marginTop: 12, marginBottom: 0 }}>
            {error}
          </div>
        )}
      </section>

      <section className="card" style={{ overflow: "hidden" }}>
        <div className="panel-header">
          <div>
            <div className="panel-title">Indexed Knowledge Base</div>
            <div className="panel-subtitle">
              {documents.length} PDFs · {totalPages} pages · {totalChunks} searchable chunks
            </div>
          </div>
          <span className="badge">{backendLabel}</span>
        </div>

        <div style={{ overflowX: "auto" }}>
          <table className="docs-table">
            <thead>
              <tr>
                <th>Document</th>
                <th>Subject</th>
                <th>Pages</th>
                <th>Chunks</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {documents.map((doc) => (
                <tr key={doc.doc_id}>
                  <td>
                    <div className="doc-name">{doc.filename}</div>
                    <div className="doc-meta">
                      {doc.doc_type.toUpperCase()} · {formatBytes(doc.file_size_bytes)}
                      {doc.is_sample ? " · Demo Pack (Read-only)" : ""}
                    </div>
                  </td>
                  <td>
                    <span className="badge">{doc.subject}</span>
                  </td>
                  <td>{doc.page_count}</td>
                  <td>{doc.chunk_count}</td>
                  <td>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      <a
                        className="btn-ghost"
                        href={api.documentFileUrl(doc.doc_id)}
                        target="_blank"
                        rel="noreferrer"
                      >
                        PDF
                      </a>
                      {doc.is_sample ? (
                        <span
                          className="badge"
                          title="Seeded showcase PDFs are protected on the live public demo"
                        >
                          Locked
                        </span>
                      ) : confirmDeleteId === doc.doc_id ? (
                        <>
                          <button
                            type="button"
                            className="btn-danger"
                            onClick={() => void handleDelete(doc)}
                          >
                            Confirm
                          </button>
                          <button
                            type="button"
                            className="btn-ghost"
                            onClick={() => setConfirmDeleteId(null)}
                          >
                            Cancel
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="btn-danger"
                          onClick={() => setConfirmDeleteId(doc.doc_id)}
                        >
                          Delete
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
              {documents.length === 0 && (
                <tr>
                  <td colSpan={5} style={{ textAlign: "center", padding: 32, color: "var(--ink-muted)" }}>
                    No PDFs indexed yet. Upload your first college note or PYQ on the left.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
