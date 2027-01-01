"use client";

import { useState, type FormEvent, type ReactNode } from "react";
import {
  api,
  type Citation,
  type DocumentInfo,
  type QueryResponse,
  type RetrievalMode,
} from "@/lib/api";
import { PipelineTrace } from "./PipelineTrace";

interface AskWorkspaceProps {
  documents: DocumentInfo[];
  history: QueryResponse[];
  selected: QueryResponse | null;
  onNewResult: (res: QueryResponse) => void;
  onSelect: (res: QueryResponse) => void;
  onInspectCitation: (citation: Citation) => void;
}

const STARTER_PROMPTS = [
  {
    tag: "Exact Citation",
    cls: "",
    text: "What is the time complexity of Banker's Algorithm safety check and its data structures?",
  },
  {
    tag: "Self-Corrective Rewrite",
    cls: "rewrite",
    text: "How do I stop processes from getting stuck waiting forever?",
  },
  {
    tag: "Semantic Cache Demo",
    cls: "cache",
    text: "Why do databases prefer B+ Trees over B-Trees for range queries?",
  },
  {
    tag: "Guardrail Refusal",
    cls: "refuse",
    text: "Who won the 2026 IPL final and give me a butter chicken recipe?",
  },
];

function renderFormattedAnswer(
  text: string,
  citations: Citation[],
  onInspectCitation: (c: Citation) => void
): ReactNode {
  const citationMap = new Map<number, Citation>();
  citations.forEach((c) => citationMap.set(c.index, c));

  const renderInline = (line: string, keyPrefix: string) => {
    const parts = line.split(/(\[\d+\]|\*\*[^*]+\*\*|\*[^*]+\*)/g);
    return parts.map((part, i) => {
      const citeMatch = part.match(/^\[(\d+)\]$/);
      if (citeMatch) {
        const idx = Number(citeMatch[1]);
        const target = citationMap.get(idx);
        if (target) {
          return (
            <button
              key={`${keyPrefix}-c-${i}`}
              type="button"
              className="inline-cite"
              title={`${target.filename} (Page ${target.page_number})`}
              onClick={(e) => {
                e.stopPropagation();
                onInspectCitation(target);
              }}
            >
              [{idx}]
            </button>
          );
        }
      }
      if (part.startsWith("**") && part.endsWith("**")) {
        return <strong key={`${keyPrefix}-b-${i}`}>{part.slice(2, -2)}</strong>;
      }
      if (part.startsWith("*") && part.endsWith("*")) {
        return <em key={`${keyPrefix}-e-${i}`}>{part.slice(1, -1)}</em>;
      }
      return <span key={`${keyPrefix}-t-${i}`}>{part}</span>;
    });
  };

  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  let bulletBuffer: string[] = [];

  const flushBullets = (idx: number) => {
    if (bulletBuffer.length === 0) return;
    blocks.push(
      <ul key={`ul-${idx}`}>
        {bulletBuffer.map((b, bi) => (
          <li key={`li-${idx}-${bi}`}>{renderInline(b, `li-${idx}-${bi}`)}</li>
        ))}
      </ul>
    );
    bulletBuffer = [];
  };

  lines.forEach((raw, idx) => {
    const line = raw.trim();
    if (!line) {
      flushBullets(idx);
      return;
    }
    if (line.startsWith("- ") || line.startsWith("• ")) {
      bulletBuffer.push(line.slice(2));
    } else {
      flushBullets(idx);
      blocks.push(<p key={`p-${idx}`}>{renderInline(line, `p-${idx}`)}</p>);
    }
  });
  flushBullets(lines.length);
  return blocks;
}

export function AskWorkspace({
  documents,
  history,
  selected,
  onNewResult,
  onSelect,
  onInspectCitation,
}: AskWorkspaceProps) {
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [subject, setSubject] = useState("All");
  const [useCache, setUseCache] = useState(true);
  const [useSelfCorrection, setUseSelfCorrection] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const subjects = Array.from(new Set(documents.map((d) => d.subject))).sort();

  const submitQuery = async (textToAsk: string) => {
    const cleaned = textToAsk.trim();
    if (!cleaned || loading) return;
    setError(null);
    setLoading(true);
    try {
      const res = await api.query({
        question: cleaned,
        subject_filter: subject === "All" ? null : subject,
        retrieval_mode: mode,
        use_cache: useCache,
        use_self_correction: useSelfCorrection,
      });
      onNewResult(res);
      setQuestion("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuery(question);
  };

  return (
    <div className="workspace-grid">
      <div>
        <section className="card composer-card">
          <div className="composer-label">
            <h2>Ask your notes &amp; PYQs</h2>
            <span>Every claim is cited to an exact PDF page — or refused.</span>
          </div>

          <form className="query-form" onSubmit={handleSubmit}>
            <div className="query-input-wrap">
              <textarea
                id="rag-query-input"
                className="query-input"
                placeholder="Ask about deadlocks, B+ trees, ACID, Banker's algorithm, system design PYQs…"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void submitQuery(question);
                  }
                }}
              />
              <button
                id="rag-query-submit"
                type="submit"
                className="query-submit"
                disabled={loading || !question.trim()}
              >
                {loading ? "Tracing…" : "Ask Cited"}
              </button>
            </div>

            <div className="controls-row">
              <div className="controls-left">
                <select
                  aria-label="Retrieval mode"
                  className="select-pill"
                  value={mode}
                  onChange={(e) => setMode(e.target.value as RetrievalMode)}
                >
                  <option value="hybrid">Hybrid (BM25 + Vector RRF)</option>
                  <option value="vector">Dense Vector Only</option>
                  <option value="bm25">BM25 Keyword Only</option>
                </select>

                <select
                  aria-label="Subject filter"
                  className="select-pill"
                  value={subject}
                  onChange={(e) => setSubject(e.target.value)}
                >
                  <option value="All">All Subjects</option>
                  {subjects.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </div>

              <div className="controls-left">
                <button
                  type="button"
                  className={`toggle-pill ${useSelfCorrection ? "on" : ""}`}
                  onClick={() => setUseSelfCorrection((v) => !v)}
                >
                  <span className="toggle-dot" />
                  Self-Correct
                </button>
                <button
                  type="button"
                  className={`toggle-pill ${useCache ? "on" : ""}`}
                  onClick={() => setUseCache((v) => !v)}
                >
                  <span className="toggle-dot" />
                  Semantic Cache
                </button>
              </div>
            </div>
          </form>

          <div className="prompts-row">
            {STARTER_PROMPTS.map((p) => (
              <button
                key={p.text}
                type="button"
                className="prompt-chip"
                onClick={() => void submitQuery(p.text)}
                disabled={loading}
              >
                <span className={`prompt-tag ${p.cls}`}>{p.tag}</span>
                <span className="prompt-text">{p.text}</span>
              </button>
            ))}
          </div>
        </section>

        {error && <div className="error-banner">{error}</div>}

        {loading && (
          <div className="card card-pad" style={{ marginBottom: 16 }}>
            <span className="pulse-dot" />
            <span className="panel-subtitle">
              Running LangGraph state machine (cache → retrieve → grade → verify)…
            </span>
          </div>
        )}

        <div className="feed-list">
          {history.length === 0 && !loading ? (
            <div className="empty-feed">
              <h3>Ready to revise with zero hallucinations</h3>
              <p>
                Click any starter prompt above to watch exact page citations,
                self-corrective query rewriting, semantic cache hits, and
                guardrail refusals in real time.
              </p>
            </div>
          ) : (
            history.map((item) => (
              <article
                key={item.query_id}
                className={`card answer-card ${
                  selected?.query_id === item.query_id ? "selected" : ""
                }`}
                onClick={() => onSelect(item)}
              >
                <h3 className="answer-question">{item.question}</h3>

                <div className="answer-badges">
                  {item.refused ? (
                    <span className="badge refused">Guardrail Refused</span>
                  ) : (
                    <span className="badge grounded">
                      Faithfulness {Math.round(item.grounding_score * 100)}%
                    </span>
                  )}

                  {item.cache_hit && (
                    <span className="badge cache-hit">
                      Cache Hit · {(item.cache_similarity ?? 1).toFixed(2)} sim · saved{" "}
                      {item.tokens_saved} tok
                    </span>
                  )}

                  {item.retry_count > 0 && (
                    <span className="badge rewrite">
                      Query Rewritten ×{item.retry_count}
                    </span>
                  )}

                  <span className="badge">{item.retrieval_mode.toUpperCase()}</span>
                  <span className="badge">{item.latency_ms.toFixed(1)} ms</span>
                </div>

                <div className="answer-body">
                  {renderFormattedAnswer(
                    item.answer,
                    item.citations,
                    onInspectCitation
                  )}
                </div>

                {item.citations.length > 0 && (
                  <div className="citations-strip">
                    <div className="citations-label">Verified Source Pages</div>
                    <div className="citations-grid">
                      {item.citations.map((c) => (
                        <button
                          key={c.chunk_id}
                          type="button"
                          className="citation-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            onInspectCitation(c);
                          }}
                        >
                          <span className="cite-num">[{c.index}]</span>
                          <span>{c.filename}</span>
                          <span className="cite-page">p.{c.page_number}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </article>
            ))
          )}
        </div>
      </div>

      <PipelineTrace selected={selected} />
    </div>
  );
}
