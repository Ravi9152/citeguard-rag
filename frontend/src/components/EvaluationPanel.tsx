"use client";

import { useState } from "react";
import {
  api,
  type EvalResultsPayload,
  type SystemMetrics,
} from "@/lib/api";

interface EvaluationPanelProps {
  metrics: SystemMetrics | null;
  evalData: EvalResultsPayload | null;
  onRefresh: () => Promise<void>;
}

const METRIC_SERIES = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "context_precision", label: "Context Precision" },
  { key: "context_recall", label: "Context Recall" },
  { key: "citation_accuracy", label: "Exact Page Citation" },
  { key: "refusal_accuracy", label: "OOS Refusal Accuracy" },
] as const;

const SERIES_COLORS = ["#9ca3af", "#1e40af", "#14532d"];

export function EvaluationPanel({
  metrics,
  evalData,
  onRefresh,
}: EvaluationPanelProps) {
  const [clearing, setClearing] = useState(false);

  const handleClearCache = async () => {
    setClearing(true);
    try {
      await api.clearCache();
      await onRefresh();
    } finally {
      setClearing(false);
    }
  };

  return (
    <div>
      <section className="metrics-kpi-grid">
        <div className="card kpi-card">
          <div className="kpi-label">Semantic Cache Hit Rate</div>
          <div className="kpi-value">
            {metrics ? `${metrics.cache.hit_rate_pct.toFixed(1)}%` : "—"}
          </div>
          <div className="kpi-sub">
            {metrics
              ? `${metrics.cache.hits} hits / ${metrics.cache.misses} misses (${metrics.cache.backend})`
              : "No telemetry yet"}
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">
            Tokens Saved ({metrics?.cache.backend === "redis" ? "Redis" : "Cache"})
          </div>
          <div className="kpi-value">
            {metrics ? metrics.cache.total_tokens_saved.toLocaleString() : "—"}
          </div>
          <div className="kpi-sub">
            {metrics
              ? `Est. $${metrics.cache.total_cost_saved_usd.toFixed(5)} saved`
              : "—"}
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">Avg Faithfulness</div>
          <div className="kpi-value">
            {metrics && metrics.total_queries > 0
              ? `${(metrics.avg_grounding_score * 100).toFixed(1)}%`
              : "—"}
          </div>
          <div className="kpi-sub">
            {metrics
              ? `${metrics.refusal_count} refusals (${metrics.refusal_rate_pct}%)`
              : "—"}
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-label">Self-Correction Rate</div>
          <div className="kpi-value">
            {metrics && metrics.total_queries > 0
              ? `${metrics.rewrite_rate_pct.toFixed(1)}%`
              : "—"}
          </div>
          <div className="kpi-sub">
            {metrics
              ? `${metrics.rewrite_count} rewritten · corpus v${metrics.corpus_version}`
              : "—"}
          </div>
        </div>
      </section>

      <div className="eval-grid">
        <section className="card" style={{ overflow: "hidden" }}>
          <div className="panel-header">
            <div>
              <div className="panel-title">Ragas Ablation Benchmark</div>
              <div className="panel-subtitle">
                {evalData?.available
                  ? `${evalData.dataset_size} golden queries (${evalData.in_scope_queries} in-scope, ${evalData.out_of_scope_queries} out-of-scope)`
                  : "Run eval/run_eval.py to populate results"}
              </div>
            </div>
            {evalData?.available && (
              <span className="badge grounded">Measured Locally</span>
            )}
          </div>

          <div className="card-pad">
            {!evalData?.available || !evalData.configurations ? (
              <p className="panel-subtitle">
                No benchmark JSON found yet. Execute <code>python eval/run_eval.py</code>.
              </p>
            ) : (
              <>
                <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginBottom: 18, fontSize: 12 }}>
                  {evalData.configurations.map((cfg, i) => (
                    <span key={cfg.name} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                      <span
                        style={{
                          width: 10,
                          height: 10,
                          borderRadius: 3,
                          background: SERIES_COLORS[i] ?? "#14532d",
                        }}
                      />
                      {cfg.name}
                    </span>
                  ))}
                </div>

                {METRIC_SERIES.map((metric) => (
                  <div key={metric.key} className="bar-group">
                    <div className="bar-group-head">
                      <span>{metric.label}</span>
                    </div>
                    {evalData.configurations!.map((cfg, idx) => {
                      const val = cfg.metrics[metric.key];
                      const pct = Math.round(val * 1000) / 10;
                      return (
                        <div key={`${metric.key}-${cfg.name}`} className="bar-row">
                          <span>
                            {idx === 0 ? "Naive Vector" : idx === 1 ? "Hybrid RRF" : "CiteGuard"}
                          </span>
                          <div className="bar-track">
                            <div
                              className="bar-fill"
                              style={{
                                width: `${Math.max(2, pct)}%`,
                                background: SERIES_COLORS[idx] ?? "#14532d",
                              }}
                            />
                          </div>
                          <span style={{ fontFamily: "var(--font-code)", textAlign: "right" }}>
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                      );
                    })}
                  </div>
                ))}

                <div style={{ overflowX: "auto", marginTop: 18 }}>
                  <table className="docs-table">
                    <thead>
                      <tr>
                        <th>Pipeline</th>
                        <th>Faith</th>
                        <th>Prec</th>
                        <th>CiteAcc</th>
                        <th>Refusal</th>
                        <th>Avg ms</th>
                      </tr>
                    </thead>
                    <tbody>
                      {evalData.configurations.map((cfg) => (
                        <tr key={cfg.name}>
                          <td style={{ fontWeight: 600 }}>{cfg.name}</td>
                          <td style={{ fontFamily: "var(--font-code)" }}>
                            {cfg.metrics.faithfulness.toFixed(3)}
                          </td>
                          <td style={{ fontFamily: "var(--font-code)" }}>
                            {cfg.metrics.context_precision.toFixed(3)}
                          </td>
                          <td style={{ fontFamily: "var(--font-code)" }}>
                            {cfg.metrics.citation_accuracy.toFixed(3)}
                          </td>
                          <td style={{ fontFamily: "var(--font-code)" }}>
                            {cfg.metrics.refusal_accuracy.toFixed(3)}
                          </td>
                          <td style={{ fontFamily: "var(--font-code)" }}>
                            {cfg.metrics.avg_latency_ms.toFixed(1)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </section>

        <section className="card">
          <div className="panel-header">
            <div>
              <div className="panel-title">Cache Telemetry &amp; Controls</div>
              <div className="panel-subtitle">
                Live cosine-similarity cache metrics
              </div>
            </div>
            <button
              type="button"
              className="btn-ghost"
              disabled={clearing}
              onClick={() => void handleClearCache()}
            >
              {clearing ? "Clearing…" : "Clear Cache"}
            </button>
          </div>

          <div className="card-pad" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="mini-stat">
              <div className="mini-stat-label">Cached Entries</div>
              <div className="mini-stat-val">
                {metrics?.cache.cached_entries ?? 0} (threshold{" "}
                {metrics?.cache.similarity_threshold.toFixed(2) ?? "0.78"})
              </div>
            </div>
            <div className="mini-stat">
              <div className="mini-stat-label">Avg Hit vs Miss Latency</div>
              <div className="mini-stat-val">
                {metrics?.cache.avg_hit_latency_ms.toFixed(1) ?? "0.0"} ms vs{" "}
                {metrics?.cache.avg_miss_latency_ms.toFixed(1) ?? "0.0"} ms
              </div>
            </div>
            {evalData?.semantic_cache_benchmark && (
              <div className="trace-step status-hit">
                <div className="trace-step-head">
                  <span className="trace-step-name">Paraphrase Benchmark</span>
                  <span className="trace-step-ms">
                    {evalData.semantic_cache_benchmark.latency_speedup_x}× faster
                  </span>
                </div>
                <div className="trace-step-summary">
                  {evalData.semantic_cache_benchmark.cache_hits}/
                  {evalData.semantic_cache_benchmark.paraphrase_pairs_tested}{" "}
                  paraphrased queries hit Redis semantic cache (
                  {evalData.semantic_cache_benchmark.hit_rate_pct}% hit rate,{" "}
                  {evalData.semantic_cache_benchmark.tokens_saved} tokens saved).
                </div>
              </div>
            )}
            <p className="panel-subtitle" style={{ lineHeight: 1.55 }}>
              <strong>Tip:</strong> In <code>eval/run_eval.py</code>, pass{" "}
              <code>--use-ragas</code> with an <code>OPENAI_API_KEY</code> to
              also record official LLM-judge Ragas scores directly into{" "}
              <code>eval/latest_results.json</code>.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
