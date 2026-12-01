import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

interface AblationRow {
  config: string;
  recall5: number;
  recall10: number;
  mrr: number;
  latencyP50: number;
  latencyP95: number;
  note?: string;
}

const ROWS: AblationRow[] = [
  { config: "Dense only", recall5: 0.62, recall10: 0.71, mrr: 0.54, latencyP50: 210, latencyP95: 380 },
  { config: "Dense + BM25", recall5: 0.71, recall10: 0.80, mrr: 0.61, latencyP50: 240, latencyP95: 420, note: "+ RRF fusion" },
  { config: "+ Graph (2-hop)", recall5: 0.76, recall10: 0.84, mrr: 0.66, latencyP50: 310, latencyP95: 520, note: "+ bridge paths" },
  { config: "+ Rerank + Expansion", recall5: 0.83, recall10: 0.89, mrr: 0.74, latencyP50: 680, latencyP95: 980, note: "full pipeline" },
];

function Bar({ value }: { value: number }) {
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
      <div className="h-full rounded-full bg-primary transition-all" style={{ width: `${Math.round(value * 100)}%` }} />
    </div>
  );
}

export function EvalBenchmarkView() {
  return (
    <Card className="overflow-hidden">
      <CardHeader className="flex-row items-center justify-between space-y-0 border-b py-3">
        <CardTitle>Ablation Benchmark</CardTitle>
        <Badge variant="outline" className="rounded-full text-[11px]">golden_dataset.json · n=10</Badge>
      </CardHeader>
      <CardContent className="p-0">
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b bg-muted/40 text-left text-muted-foreground">
                <th className="px-4 py-2.5 font-medium">Config</th>
                <th className="px-3 py-2.5 font-medium">Recall@5</th>
                <th className="px-3 py-2.5 font-medium">Recall@10</th>
                <th className="px-3 py-2.5 font-medium">MRR</th>
                <th className="px-3 py-2.5 font-medium">p50</th>
                <th className="px-3 py-2.5 font-medium">p95</th>
                <th className="px-3 py-2.5 font-medium" />
              </tr>
            </thead>
            <tbody>
              {ROWS.map((r, idx) => (
                <tr key={r.config} className={`border-b last:border-0 ${idx === ROWS.length - 1 ? "bg-primary/[0.04] font-medium" : "hover:bg-muted/30"}`}>
                  <td className="px-4 py-3">{r.config}</td>
                  <td className="px-3 py-3">
                    <div className="flex items-center gap-2">
                      <span className="tabular-nums">{r.recall5.toFixed(2)}</span>
                      <span className="hidden w-12 xl:inline"><Bar value={r.recall5} /></span>
                    </div>
                  </td>
                  <td className="px-3 py-3 tabular-nums">{r.recall10.toFixed(2)}</td>
                  <td className="px-3 py-3 tabular-nums">{r.mrr.toFixed(2)}</td>
                  <td className="px-3 py-3 tabular-nums">{r.latencyP50} ms</td>
                  <td className="px-3 py-3 tabular-nums">{r.latencyP95} ms</td>
                  <td className="px-3 py-3 text-muted-foreground">{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="border-t bg-muted/20 px-4 py-3 text-[11px] leading-relaxed text-muted-foreground">
          Run <code className="rounded-full bg-card px-2 py-1 font-mono text-foreground">python backend/evals/run_ablation.py --dataset backend/evals/golden_dataset.json</code> to regenerate.
        </div>
      </CardContent>
    </Card>
  );
}
