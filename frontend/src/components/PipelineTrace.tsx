"use client";

import type { QueryResponse } from "@/lib/api";

interface PipelineTraceProps {
  selected: QueryResponse | null;
}

interface CandidateRow {
  doc: string;
  rrf: number;
  dense: number;
  bm25: number;
}

export function PipelineTrace({ selected }: PipelineTraceProps) {
  return (
    <aside className="card trace-panel" aria-label="LangGraph execution trace">
      <div className="panel-header">
        <div>
          <div className="panel-title">LangGraph Execution Trace</div>
          <div className="panel-subtitle">
            Cache · Hybrid RRF · Grader · Rewrite · Guardrail
          </div>
        </div>
        {selected && (
          <span
            className={`badge ${
              selected.cache_hit
                ? "cache-hit"
                : selected.refused
                ? "refused"
                : selected.retry_count > 0
                ? "rewrite"
                : "grounded"
            }`}
          >
            {selected.cache_hit
              ? "CACHE HIT"
              : selected.refused
              ? "REFUSED"
              : selected.retry_count > 0
              ? `REWRITTEN ×${selected.retry_count}`
              : "VERIFIED"}
          </span>
        )}
      </div>

      {!selected ? (
        <div className="trace-empty">
          Ask any question to inspect the live LangGraph state machine, semantic
          cache score, RRF candidate rankings, query rewrites, and hallucination
          guardrail verdict.
        </div>
      ) : (
        <div className="trace-body">
          <div className="trace-metrics-strip">
            <div className="mini-stat">
              <div className="mini-stat-label">Latency</div>
              <div className="mini-stat-val">{selected.latency_ms.toFixed(1)} ms</div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">
                {selected.cache_hit ? "Tokens Saved" : "Tokens"}
              </div>
              <div className="mini-stat-val">
                {selected.cache_hit
                  ? selected.tokens_saved
                  : selected.input_tokens + selected.output_tokens}
              </div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Faithfulness</div>
              <div className="mini-stat-val">
                {selected.refused ? "—" : `${Math.round(selected.grounding_score * 100)}%`}
              </div>
            </div>
          </div>

          {selected.cache_hit && selected.matched_cached_query && (
            <div className="trace-step status-hit">
              <div className="trace-step-head">
                <span className="trace-step-name">Semantic Match Found</span>
                <span className="trace-step-ms">
                  sim {(selected.cache_similarity ?? 0).toFixed(3)}
                </span>
              </div>
              <div className="trace-step-summary">
                Matched cached query: “{selected.matched_cached_query}”
                {selected.baseline_latency_saved_ms > 0
                  ? ` · Saved ~${selected.baseline_latency_saved_ms.toFixed(0)} ms`
                  : ""}
              </div>
            </div>
          )}

          <div className="trace-timeline">
            {selected.trace.map((step, idx) => {
              const candidates = Array.isArray(step.details?.candidates)
                ? (step.details.candidates as CandidateRow[])
                : null;
              const toQuery =
                typeof step.details?.to_query === "string"
                  ? step.details.to_query
                  : null;

              return (
                <div key={`${step.node}-${idx}`} className={`trace-step status-${step.status}`}>
                  <div className="trace-step-head">
                    <span className="trace-step-name">
                      {idx + 1}. {step.label}
                    </span>
                    <span className="trace-step-ms">{step.duration_ms.toFixed(1)} ms</span>
                  </div>
                  <div className="trace-step-summary">{step.summary}</div>

                  {toQuery && (
                    <div className="rewrite-box">→ {toQuery}</div>
                  )}

                  {candidates && candidates.length > 0 && (() => {
                    const stepMode = String(step.details?.mode || "hybrid");
                    const isHybrid = stepMode === "hybrid";
                    return (
                      <table className="candidates-table">
                        <thead>
                          <tr>
                            <th>Page</th>
                            {isHybrid && <th>RRF</th>}
                            {stepMode !== "bm25" && <th>Vec</th>}
                            {stepMode !== "vector" && <th>BM25</th>}
                          </tr>
                        </thead>
                        <tbody>
                          {candidates.map((row, rIdx) => (
                            <tr key={`${row.doc}-${rIdx}`}>
                              <td title={row.doc}>
                                {row.doc.replace(/\.pdf/i, "").length > 22
                                  ? `${row.doc.replace(/\.pdf/i, "").slice(0, 15)}… ${row.doc.split(" ").pop()}`
                                  : row.doc.replace(/\.pdf/i, "")}
                              </td>
                              {isHybrid && <td>{row.rrf.toFixed(4)}</td>}
                              {stepMode !== "bm25" && <td>{row.dense.toFixed(2)}</td>}
                              {stepMode !== "vector" && <td>{row.bm25.toFixed(2)}</td>}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    );
                  })()}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
}
