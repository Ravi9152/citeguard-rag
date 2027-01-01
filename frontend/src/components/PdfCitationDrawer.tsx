"use client";

import { useEffect, useState } from "react";
import { api, type Citation, type PageDetail } from "@/lib/api";

interface PdfCitationDrawerProps {
  citation: Citation | null;
  onClose: () => void;
}

export function PdfCitationDrawer({ citation, onClose }: PdfCitationDrawerProps) {
  const [loadedKey, setLoadedKey] = useState<string | null>(null);
  const [pageDetail, setPageDetail] = useState<PageDetail | null>(null);

  const currentKey = citation ? `${citation.doc_id}:${citation.page_number}` : null;

  useEffect(() => {
    if (!citation || !currentKey) return;
    let active = true;
    api
      .getPageDetail(citation.doc_id, citation.page_number)
      .then((res) => {
        if (active) {
          setPageDetail(res);
          setLoadedKey(currentKey);
        }
      })
      .catch(() => {
        if (active) {
          setPageDetail(null);
          setLoadedKey(currentKey);
        }
      });
    return () => {
      active = false;
    };
  }, [citation, currentKey]);

  const loading = Boolean(currentKey && loadedKey !== currentKey);

  if (!citation) return null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Citation from ${citation.filename} page ${citation.page_number}`}
      onClick={onClose}
    >
      <div className="drawer-sheet" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-head">
          <div>
            <h3>
              [{citation.index}] {citation.filename}
            </h3>
            <p className="panel-subtitle">
              {citation.subject} · Exact Page {citation.page_number}
              {pageDetail ? ` of ${pageDetail.page_count}` : ""}
            </p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <a
              href={api.documentFileUrl(citation.doc_id)}
              target="_blank"
              rel="noreferrer"
              className="btn-ghost"
            >
              Open PDF ↗
            </a>
            <button type="button" className="btn-ghost" onClick={onClose}>
              Close
            </button>
          </div>
        </div>

        <div className="drawer-body">
          <div className="score-row">
            <div className="mini-stat">
              <div className="mini-stat-label">Relevance</div>
              <div className="mini-stat-val">
                {(citation.relevance_score * 100).toFixed(0)}%
              </div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">RRF</div>
              <div className="mini-stat-val">{citation.rrf_score.toFixed(4)}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Dense</div>
              <div className="mini-stat-val">{citation.dense_score.toFixed(3)}</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">BM25</div>
              <div className="mini-stat-val">{citation.bm25_score.toFixed(2)}</div>
            </div>
          </div>

          <div className="citations-label">Cited Chunk Excerpt</div>
          <div className="excerpt-highlight">{citation.full_text}</div>

          <div className="citations-label">Full Indexed Page {citation.page_number}</div>
          <div className="page-sheet">
            {loading
              ? "Loading full page text…"
              : pageDetail
              ? pageDetail.full_text
              : citation.full_text}
          </div>
        </div>
      </div>
    </div>
  );
}
