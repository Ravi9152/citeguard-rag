"use client";

import { useCallback, useEffect, useState } from "react";
import {
  api,
  type Citation,
  type DocumentInfo,
  type EvalResultsPayload,
  type HealthResponse,
  type QueryResponse,
  type SystemMetrics,
} from "@/lib/api";
import { AskWorkspace } from "@/components/AskWorkspace";
import { DocumentLibrary } from "@/components/DocumentLibrary";
import { EvaluationPanel } from "@/components/EvaluationPanel";
import { Header, type ActiveTab } from "@/components/Header";
import { PdfCitationDrawer } from "@/components/PdfCitationDrawer";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("ask");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null);
  const [evalData, setEvalData] = useState<EvalResultsPayload | null>(null);

  const [history, setHistory] = useState<QueryResponse[]>([]);
  const [selected, setSelected] = useState<QueryResponse | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, docs, m, ev] = await Promise.all([
        api.health(),
        api.listDocuments(),
        api.metrics(),
        api.evalResults(),
      ]);
      setHealth(h);
      setDocuments(docs);
      setMetrics(m);
      setEvalData(ev);
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([api.health(), api.listDocuments(), api.metrics(), api.evalResults()])
      .then(([h, docs, m, ev]) => {
        if (!active) return;
        setHealth(h);
        setDocuments(docs);
        setMetrics(m);
        setEvalData(ev);
        setOffline(false);
      })
      .catch(() => {
        if (active) setOffline(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleNewResult = (res: QueryResponse) => {
    setHistory((prev) => [res, ...prev]);
    setSelected(res);
    void refreshAll();
  };

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        offline={offline}
      />

      <main className="main-container">
        {offline && (
          <div className="error-banner">
            Unable to reach the FastAPI backend at{" "}
            <code>{process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"}</code>.
            Start the stack with <code>docker compose up --build</code> or run uvicorn locally.
          </div>
        )}

        {activeTab === "ask" && (
          <AskWorkspace
            documents={documents}
            history={history}
            selected={selected}
            onNewResult={handleNewResult}
            onSelect={setSelected}
            onInspectCitation={setActiveCitation}
          />
        )}

        {activeTab === "library" && (
          <DocumentLibrary documents={documents} onRefresh={refreshAll} />
        )}

        {activeTab === "benchmarks" && (
          <EvaluationPanel
            metrics={metrics}
            evalData={evalData}
            onRefresh={refreshAll}
          />
        )}
      </main>

      <PdfCitationDrawer
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
