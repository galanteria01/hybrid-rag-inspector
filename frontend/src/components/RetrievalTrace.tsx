import { AlertTriangle, CheckCircle2, Info, XCircle, ShieldAlert, Timer } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import type { FailureDiagnostic, FailureType } from "@/lib/types";

const DIAG_STYLE: Record<FailureType, { icon: React.ElementType; cls: string; label: string }> = {
  LOW_CONFIDENCE_RETRIEVAL: { icon: ShieldAlert, cls: "border-amber-200 bg-amber-50 text-amber-900 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200", label: "Low confidence" },
  CHUNK_BOUNDARY_TRUNCATION: { icon: Info, cls: "border-sky-200 bg-sky-50 text-sky-900 dark:border-sky-900 dark:bg-sky-950/40 dark:text-sky-200", label: "Boundary truncation" },
  UNSUPPORTED_CITATION: { icon: AlertTriangle, cls: "border-orange-200 bg-orange-50 text-orange-900 dark:border-orange-900 dark:bg-orange-950/40 dark:text-orange-200", label: "Unsupported citation" },
  GRAPH_DISCONNECTED: { icon: AlertTriangle, cls: "border-zinc-200 bg-zinc-50 text-zinc-700 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300", label: "Graph disconnected" },
  PROVIDER_SCHEMA_FALLBACK: { icon: Info, cls: "border-violet-200 bg-violet-50 text-violet-900 dark:border-violet-900 dark:bg-violet-950/40 dark:text-violet-200", label: "Provider fallback" },
};

const STAGES = ["dense", "sparse", "graph", "rrf", "rerank", "synthesis"] as const;

interface RetrievalTraceProps {
  isLoading: boolean;
  diagnostics: FailureDiagnostic[];
  latency: Record<string, number> | null;
  abstained: boolean;
  evidenceCount: number;
}

export function RetrievalTrace({ isLoading, diagnostics, latency, abstained, evidenceCount }: RetrievalTraceProps) {
  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between space-y-0 border-b py-3">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-muted">
            <Timer className="h-3.5 w-3.5 text-muted-foreground" />
          </div>
          <CardTitle>Retrieval Trace</CardTitle>
        </div>
        {abstained && <Badge variant="destructive" className="rounded-full">Abstained</Badge>}
        {!abstained && evidenceCount > 0 && <Badge variant="secondary" className="rounded-full">{evidenceCount} evidence</Badge>}
      </CardHeader>
      <CardContent className="space-y-3 pt-4">
        {/* Stage tracker */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
          {STAGES.map((stage, i) => {
            const ms = latency?.[stage];
            const done = latency != null && ms != null;
            return (
              <div key={stage} className="flex items-center gap-1.5">
                <div
                  className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
                    done
                      ? "border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200"
                      : "border-border bg-muted text-muted-foreground"
                  }`}
                >
                  {done ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                  ) : isLoading ? (
                    <span className="h-2 w-2 animate-pulse rounded-full bg-primary" />
                  ) : null}
                  <span className="capitalize">{stage}</span>
                  {ms != null && <span className="rounded-full bg-foreground px-1.5 py-0.5 text-[11px] font-semibold tabular-nums text-background">{ms.toFixed(0)}ms</span>}
                </div>
                {i < STAGES.length - 1 && <span className="text-muted-foreground/30">·</span>}
              </div>
            );
          })}
        </div>

        {latency?.total != null && (
          <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
            <span className="rounded-full border bg-card px-3 py-1">
              Total <strong className="text-foreground tabular-nums">{latency.total.toFixed(0)} ms</strong>
            </span>
            {latency.retrieval != null && <span className="rounded-full border bg-card px-3 py-1">Retrieval {latency.retrieval.toFixed(0)} ms</span>}
            {latency.rerank != null && <span className="rounded-full border bg-card px-3 py-1">Rerank {latency.rerank.toFixed(0)} ms</span>}
            {latency.synthesis != null && <span className="rounded-full border bg-card px-3 py-1">Synthesis {latency.synthesis.toFixed(0)} ms</span>}
          </div>
        )}

        {diagnostics.length > 0 ? (
          <div className="space-y-2">
            {diagnostics.map((d, i) => {
              const style = DIAG_STYLE[d.type] ?? { icon: Info, cls: "border-border bg-muted", label: d.type };
              const Icon = style.icon;
              return (
                <div key={i} className={`flex gap-2.5 rounded-2xl border px-4 py-3 text-xs ${style.cls}`}>
                  <Icon className="mt-0.5 h-4 w-4 shrink-0" />
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-semibold">{style.label}</div>
                    <div className="mt-0.5 opacity-80">{d.message}</div>
                    {d.details && (
                      <pre className="mt-2 max-w-full overflow-x-auto rounded-xl bg-black/5 p-2 text-[11px] opacity-70 dark:bg-white/5">
                        {JSON.stringify(d.details, null, 2)}
                      </pre>
                    )}
                  </div>
                  <span className="h-fit shrink-0 rounded-full border bg-card px-2 py-1 font-mono text-[10px]">{d.type}</span>
                </div>
              );
            })}
          </div>
        ) : (
          !isLoading &&
          evidenceCount > 0 && (
            <div className="rounded-2xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200">
              No diagnostics — retrieval healthy.
            </div>
          )
        )}
      </CardContent>
    </Card>
  );
}
