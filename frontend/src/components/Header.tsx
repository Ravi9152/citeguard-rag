"use client";

import type { HealthResponse } from "@/lib/api";

export type ActiveTab = "ask" | "library" | "benchmarks";

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthResponse | null;
  offline: boolean;
}

export function Header({ activeTab, onTabChange, health, offline }: HeaderProps) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            C
          </div>
          <div className="brand-text">
            <h1>CiteGuard RAG</h1>
            <span>Self-Corrective Notes &amp; Placement Prep</span>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          <button
            id="tab-ask"
            type="button"
            className={`nav-tab ${activeTab === "ask" ? "active" : ""}`}
            onClick={() => onTabChange("ask")}
          >
            Ask Notes
          </button>
          <button
            id="tab-library"
            type="button"
            className={`nav-tab ${activeTab === "library" ? "active" : ""}`}
            onClick={() => onTabChange("library")}
          >
            Library{health ? ` (${health.documents_indexed})` : ""}
          </button>
          <button
            id="tab-benchmarks"
            type="button"
            className={`nav-tab ${activeTab === "benchmarks" ? "active" : ""}`}
            onClick={() => onTabChange("benchmarks")}
          >
            Benchmarks
          </button>
        </nav>

        <div className="status-group">
          {offline ? (
            <span className="status-chip offline">API Offline</span>
          ) : health ? (
            <>
              <span className="status-chip online">
                {health.chunks_indexed} chunks
              </span>
              <span className="status-chip" title={`Vector: ${health.vector_backend}`}>
                {health.vector_backend.includes("numpy")
                  ? "Vector (mem)"
                  : health.vector_backend.includes("memory")
                  ? "Qdrant (mem)"
                  : "Qdrant"}
              </span>
              <span className="status-chip" title={`Cache: ${health.cache_backend}`}>
                {health.cache_backend === "redis" ? "Redis" : "Cache (mem)"}
              </span>
              <span className="status-chip" title={`LLM provider: ${health.llm_provider}`}>
                LLM: {health.llm_provider}
              </span>
            </>
          ) : (
            <span className="status-chip">Connecting…</span>
          )}
          {process.env.NEXT_PUBLIC_GITHUB_URL && (
            <a
              href={process.env.NEXT_PUBLIC_GITHUB_URL}
              target="_blank"
              rel="noreferrer"
              className="status-chip"
              style={{ fontWeight: 600, textDecoration: "none" }}
            >
              GitHub ↗
            </a>
          )}
        </div>
      </div>
    </header>
  );
}
