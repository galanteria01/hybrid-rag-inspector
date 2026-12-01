import { useEffect, useState } from "react";
import {
  Activity,
  Command,
  Database,
  FlaskConical,
  FileSearch,
  Network,
  Sparkles,
  Upload,
} from "lucide-react";
import { useGraphRagInspector } from "@/hooks/useGraphRagInspector";
import { ChatPane } from "@/components/ChatPane";
import { RetrievalTrace } from "@/components/RetrievalTrace";
import { EvidenceInspector } from "@/components/EvidenceInspector";
import { SubgraphViewer } from "@/components/SubgraphViewer";
import { EvalBenchmarkView } from "@/components/EvalBenchmarkView";
import { IngestPanel } from "@/components/IngestPanel";
import { Badge } from "@/components/ui/badge";

type RightTab = "evidence" | "graph" | "evals";

const TABS: { id: RightTab; label: string; icon: React.ElementType }[] = [
  { id: "evidence", label: "Evidence", icon: FileSearch },
  { id: "graph", label: "Graph", icon: Network },
  { id: "evals", label: "Benchmark", icon: FlaskConical },
];

export default function App() {
  const inspector = useGraphRagInspector();
  const [rightTab, setRightTab] = useState<RightTab>("evidence");
  const [showIngest, setShowIngest] = useState(false);

  useEffect(() => {
    inspector.fetchHealth();
    const id = setInterval(() => inspector.fetchHealth(), 15_000);
    return () => clearInterval(id);
  }, [inspector.fetchHealth]);

  const health = inspector.healthModels;
  const online = !!health;

  return (
    <div className="flex min-h-screen flex-col bg-background selection:bg-primary/20">
      {/* Top nav — glass, compact */}
      <header className="sticky top-0 z-20 border-b bg-card/80 backdrop-blur-xl supports-[backdrop-filter]:bg-card/70">
        <div className="mx-auto flex h-[56px] max-w-[1600px] items-center gap-3 px-4 lg:px-6">
          {/* Brand */}
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-sm shadow-primary/20">
              <Command className="h-[18px] w-[18px]" />
            </div>
            <div className="leading-none">
              <div className="flex items-center gap-1.5">
                <span className="text-[14px] font-semibold tracking-tight">GraphRAG</span>
                <span className="hidden rounded-md bg-muted px-1.5 py-0.5 text-[10px] font-medium tracking-widest text-muted-foreground sm:inline">INSPECTOR</span>
              </div>
              <span className="text-[11px] text-muted-foreground">Hybrid retrieval · explainable</span>
            </div>
          </div>

          <div className="mx-3 hidden h-7 w-px bg-border lg:block" />

          {/* Status */}
          <div className="hidden items-center gap-2 lg:flex">
            <span className={`h-2 w-2 rounded-full ${online ? "bg-emerald-500 shadow-sm shadow-emerald-500/40" : "bg-zinc-300"}`} />
            <span className="text-xs font-medium text-muted-foreground">
              {online ? "API online" : "Offline"}
            </span>
            {health && (
              <span className="hidden items-center gap-2 xl:flex">
                <span className="h-3 w-px bg-border" />
                <span className="font-mono text-[11px] text-muted-foreground">{health.embedding_model}</span>
                <span className="text-muted-foreground/40">·</span>
                <span className="font-mono text-[11px] text-muted-foreground">{health.synthesis_model}</span>
                <span className="rounded-md bg-muted px-2 py-1 font-mono text-[11px] text-muted-foreground">
                  qdrant: {health.qdrant_mode}
                </span>
              </span>
            )}
          </div>

          {/* Right */}
          <div className="ml-auto flex items-center gap-2">
            <div className="hidden items-center gap-1.5 rounded-full border bg-card px-3 py-1.5 text-xs text-muted-foreground sm:flex">
              <Database className="h-3.5 w-3.5" />
              <span className="tabular-nums font-medium text-foreground">{inspector.graphNodes}</span> nodes
              <span className="text-border">·</span>
              <span className="tabular-nums font-medium text-foreground">{inspector.graphEdges}</span> edges
            </div>
            <button
              onClick={() => setShowIngest((v) => !v)}
              className={`inline-flex items-center gap-2 rounded-full border px-4 py-2 text-xs font-medium transition-colors ${showIngest ? "bg-foreground text-background border-foreground" : "bg-card hover:bg-accent"}`}
            >
              <Upload className="h-3.5 w-3.5" />
              Ingest
            </button>
          </div>
        </div>
        {/* Online accent line */}
        <div className={`h-px w-full ${online ? "bg-gradient-to-r from-primary/50 via-primary/20 to-transparent" : "bg-transparent"}`} />
      </header>

      {/* Ingest drawer */}
      {showIngest && (
        <div className="border-b bg-card animate-fadeIn">
          <div className="mx-auto max-w-[1600px] px-4 py-4 lg:px-6">
            <IngestPanel onDone={() => { inspector.fetchHealth(); }} />
          </div>
        </div>
      )}

      {/* Hero strip — subtle */}
      <div className="border-b bg-gradient-to-b from-card to-background">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-3 px-4 py-4 lg:px-6">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold tracking-tight">Ask your documents</h2>
            <Badge variant="secondary" className="gap-1 text-[11px]">
              <Sparkles className="h-3 w-3" /> Streaming
            </Badge>
          </div>
          <span className="hidden text-xs text-muted-foreground sm:inline">
            Hybrid dense · sparse · graph retrieval with reranking and cited synthesis.
          </span>
          <span className="ml-auto flex items-center gap-2 text-xs text-muted-foreground">
            <Activity className="h-3.5 w-3.5" />
            {health ? `${health.reranker_model} · reranker` : "Loading…"}
          </span>
        </div>
      </div>

      {/* Main */}
      <main className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-4 px-4 py-4 lg:px-6">
        <div className="grid flex-1 grid-cols-1 gap-4 xl:grid-cols-[1.2fr_0.95fr]">
          {/* Left column */}
          <div className="flex min-h-0 flex-col gap-4">
            <div className="flex-1 min-h-[460px]">
              <ChatPane
                messages={inspector.messages}
                query={inspector.query}
                onQueryChange={inspector.setQuery}
                onSend={inspector.sendQuery}
                onClear={inspector.clearChat}
                isLoading={inspector.isLoading}
                topK={inspector.topK}
                onTopKChange={inspector.setTopK}
                rrfWeights={inspector.rrfWeights}
                onRrfWeightsChange={inspector.setRrfWeights}
                onApplyPreset={inspector.applyPreset}
              />
            </div>
            <RetrievalTrace
              isLoading={inspector.isLoading}
              diagnostics={inspector.diagnostics}
              latency={inspector.latency}
              abstained={inspector.abstained}
              evidenceCount={inspector.evidence.length}
            />
            {inspector.error && (
              <div className="rounded-2xl border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-destructive">
                {inspector.error}
              </div>
            )}
          </div>

          {/* Right column */}
          <div className="flex min-h-0 flex-col gap-3">
            {/* Segmented tabs */}
            <div className="flex gap-1 rounded-full border bg-muted p-1">
              {TABS.map((t) => {
                const active = rightTab === t.id;
                const Icon = t.icon;
                return (
                  <button
                    key={t.id}
                    onClick={() => setRightTab(t.id)}
                    className={`flex flex-1 items-center justify-center gap-1.5 rounded-full px-3 py-2 text-xs font-medium transition-all ${active ? "bg-foreground text-background shadow-sm" : "text-muted-foreground hover:text-foreground"}`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    {t.label}
                    {t.id === "evidence" && inspector.evidence.length > 0 && (
                      <span className={`ml-1 rounded-full px-1.5 py-0 text-[11px] font-semibold ${active ? "bg-white/20 text-white" : "bg-primary text-primary-foreground"}`}>
                        {inspector.evidence.length}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-1 flex-col overflow-hidden">
              {rightTab === "evidence" && <EvidenceInspector evidence={inspector.evidence} />}
              {rightTab === "graph" && <SubgraphViewer subgraph={inspector.subgraph} />}
              {rightTab === "evals" && <EvalBenchmarkView />}
            </div>

            {inspector.latency?.total != null && (
              <div className="rounded-2xl border bg-card px-4 py-3 text-xs text-muted-foreground">
                <span className="font-medium text-foreground tabular-nums">{inspector.latency.total.toFixed(0)} ms</span>
                <span className="mx-2 text-border">·</span>
                {inspector.latency.retrieval != null && <span>retrieval {inspector.latency.retrieval.toFixed(0)} ms</span>}
                {inspector.latency.rerank != null && <><span className="mx-1.5 text-border">·</span> rerank {inspector.latency.rerank.toFixed(0)} ms</>}
                {inspector.latency.synthesis != null && <><span className="mx-1.5 text-border">·</span> synthesis {inspector.latency.synthesis.toFixed(0)} ms</>}
              </div>
            )}
          </div>
        </div>

        <footer className="py-2 text-center text-[11px] text-muted-foreground">
          Hybrid GraphRAG Engine · local-first · vLLM-ready
        </footer>
      </main>
    </div>
  );
}
