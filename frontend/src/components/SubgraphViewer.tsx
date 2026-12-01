import { useMemo } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

import type { GraphEdgeTrace } from "@/lib/types";

interface GraphData {
  nodes: { id: string }[];
  links: { source: string; target: string; relation: string }[];
}

export function SubgraphViewer({ subgraph }: { subgraph: GraphEdgeTrace[] }) {
  const data: GraphData = useMemo(() => {
    if (subgraph.length === 0) return { nodes: [], links: [] };
    const ids = new Set<string>();
    for (const e of subgraph) {
      ids.add(e.source);
      ids.add(e.target);
    }
    return {
      nodes: Array.from(ids, (id) => ({ id })),
      links: subgraph.map((e) => ({ source: e.source, target: e.target, relation: e.relation })),
    };
  }, [subgraph]);

  return (
    <Card className="flex min-h-0 flex-col overflow-hidden">
      <CardHeader className="shrink-0 border-b py-3">
        <div className="flex items-center justify-between">
          <CardTitle>Traversed Subgraph</CardTitle>
          <span className="rounded-full bg-muted px-3 py-1 text-xs tabular-nums text-muted-foreground">
            {data.nodes.length} nodes · {data.links.length} edges
          </span>
        </div>
      </CardHeader>
      <CardContent className="flex-1 p-0">
        {data.nodes.length === 0 ? (
          <div className="flex h-[380px] flex-col items-center justify-center gap-2 p-8 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-muted text-lg text-muted-foreground">⬡</div>
            <p className="text-sm font-medium">No graph traversal for this query</p>
            <p className="max-w-[32ch] text-xs leading-relaxed text-muted-foreground">
              Ingest documents with entities to see the knowledge graph. Dense + BM25 still retrieve without it.
            </p>
          </div>
        ) : (
          <div className="h-[420px] w-full overflow-hidden bg-[radial-gradient(circle_at_1px_1px,hsl(var(--border))_1px,transparent_0)] bg-[size:20px_20px]">
            <ForceGraph2D
              graphData={data as never}
              width={560}
              height={420}
              nodeRelSize={6}
              nodeColor={() => "hsl(262 83% 58%)"}
              linkColor={() => "hsl(240 5.9% 85%)"}
              linkWidth={1.3}
              linkDirectionalArrowLength={5}
              linkDirectionalArrowRelPos={1}
              backgroundColor="transparent"
              d3AlphaDecay={0.02}
              d3VelocityDecay={0.3}
              nodeCanvasObject={(node: unknown, ctx: CanvasRenderingContext2D, globalScale: number) => {
                const n = node as { id: string; x?: number; y?: number };
                if (n.x == null || n.y == null) return;
                const r = Math.max(5, 6 / Math.sqrt(globalScale));
                // glow
                ctx.beginPath();
                ctx.arc(n.x, n.y, r + 4, 0, 2 * Math.PI);
                ctx.fillStyle = "hsla(262, 83%, 58%, 0.18)";
                ctx.fill();
                ctx.beginPath();
                ctx.arc(n.x, n.y, r, 0, 2 * Math.PI);
                ctx.fillStyle = "hsl(262 83% 58%)";
                ctx.fill();
                ctx.strokeStyle = "white";
                ctx.lineWidth = 1.5 / globalScale;
                ctx.stroke();
                if (globalScale > 0.7) {
                  const fontSize = 11 / globalScale;
                  ctx.font = `500 ${fontSize}px Inter, sans-serif`;
                  ctx.fillStyle = "hsl(240 10% 3.9%)";
                  ctx.textAlign = "center";
                  ctx.textBaseline = "middle";
                  ctx.fillText(n.id, n.x, n.y + r + 10 / globalScale);
                }
              }}
              linkCanvasObjectMode={() => "after"}
              linkCanvasObject={(link: unknown, ctx: CanvasRenderingContext2D) => {
                const l = link as { source: { x: number; y: number }; target: { x: number; y: number }; relation: string };
                if (!l.source?.x || !l.target?.x) return;
                const mx = (l.source.x + l.target.x) / 2;
                const my = (l.source.y + l.target.y) / 2;
                ctx.font = "500 9px Inter, sans-serif";
                ctx.fillStyle = "hsl(240 3.8% 46%)";
                ctx.textAlign = "center";
                const bg = l.relation;
                const pad = 3;
                const w = ctx.measureText(bg).width + pad * 2;
                ctx.fillStyle = "hsla(0, 0%, 100%, 0.9)";
                ctx.beginPath();
                ctx.roundRect(mx - w / 2, my - 7, w, 10, 6);
                ctx.fill();
                ctx.fillStyle = "hsl(240 5.9% 30%)";
                ctx.fillText(bg, mx, my - 2);
              }}
            />
          </div>
        )}
      </CardContent>
    </Card>
  );
}
