import { useState } from "react";
import { ChevronDown, ChevronUp, FileText, Layers, Hash, Timer } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import type { EvidenceChunk } from "@/lib/types";

function EvidenceCard({ chunk, index }: { chunk: EvidenceChunk; index: number }) {
  const [expanded, setExpanded] = useState(false);
  const displayText = expanded ? chunk.text : chunk.text.slice(0, 340);
  const truncated = chunk.text.length > 340;
  const rankBadge =
    index === 0 ? "bg-amber-500 text-white border-transparent" :
    index === 1 ? "bg-zinc-500 text-white border-transparent" :
    index === 2 ? "bg-amber-700/80 text-white border-transparent" :
    "bg-secondary text-secondary-foreground border-transparent";

  return (
    <div className="group rounded-2xl border bg-card p-4 transition-shadow hover:shadow-sm">
      <div className="mb-2 flex flex-wrap items-center gap-1.5">
        <span className={`inline-flex h-6 min-w-6 items-center justify-center rounded-full border px-2 text-[11px] font-semibold ${rankBadge}`}>
          #{index + 1}
        </span>
        <span className="rounded-full border bg-muted px-2.5 py-0.5 font-mono text-[11px]">{chunk.chunk_id}</span>
        <span className="inline-flex items-center gap-1 rounded-full bg-muted px-2.5 py-1 text-[11px] text-muted-foreground">
          <FileText className="h-3 w-3" />
          {chunk.doc_id} · p{chunk.page_number}
        </span>
        {chunk.expanded_to_parent && (
          <Badge variant="warning" className="gap-1 text-[10px]"><Layers className="h-3 w-3" /> parent</Badge>
        )}
      </div>

      <p className="whitespace-pre-wrap break-words text-[13px] leading-relaxed text-foreground/90">
        {displayText}{!expanded && truncated ? "…" : ""}
      </p>
      {truncated && (
        <button
          onClick={() => setExpanded((v) => !v)}
          className="mt-2 inline-flex items-center gap-1 rounded-full border bg-card px-3 py-1 text-xs font-medium hover:bg-accent"
        >
          {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
          {expanded ? "Show less" : "Show more"}
        </button>
      )}

      <div className="mt-3 flex flex-wrap gap-1.5">
        {chunk.rerank_score != null && (
          <span className="inline-flex items-center gap-1 rounded-full bg-foreground px-2.5 py-1 text-[11px] font-medium text-background tabular-nums">
            rerank {chunk.rerank_score.toFixed(3)}
          </span>
        )}
        {chunk.rrf_score != null && (
          <span className="inline-flex items-center gap-1 rounded-full border bg-card px-2.5 py-1 text-[11px] tabular-nums">
            <Hash className="h-3 w-3 text-muted-foreground" /> rrf {chunk.rrf_score.toFixed(4)}
          </span>
        )}
        {chunk.retriever_ranks &&
          Object.entries(chunk.retriever_ranks).map(([retriever, rank]) => (
            <span key={retriever} className="rounded-full border bg-muted px-2.5 py-1 text-[11px]">
              {retriever} <span className="font-semibold">#{rank}</span>
            </span>
          ))}
        {chunk.token_count != null && (
          <span className="inline-flex items-center gap-1 rounded-full bg-muted px-2.5 py-1 text-[11px]">
            <Timer className="h-3 w-3" /> {chunk.token_count} tok
          </span>
        )}
      </div>
    </div>
  );
}

export function EvidenceInspector({ evidence }: { evidence: EvidenceChunk[] }) {
  return (
    <Card className="flex min-h-0 flex-col overflow-hidden">
      <CardHeader className="shrink-0 border-b py-3">
        <div className="flex items-center justify-between">
          <CardTitle>Evidence</CardTitle>
          <span className="rounded-full bg-foreground px-2.5 py-1 text-xs font-semibold text-background tabular-nums">
            {evidence.length}
          </span>
        </div>
      </CardHeader>
      <CardContent className="flex-1 overflow-y-auto space-y-3 bg-muted/20 pt-4">
        {evidence.length === 0 ? (
          <div className="flex flex-col items-center gap-2 py-10 text-center">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-muted text-muted-foreground">◐</div>
            <p className="text-xs text-muted-foreground">No evidence yet. Run a query to see retrieved chunks.</p>
          </div>
        ) : (
          evidence.map((chunk, i) => <EvidenceCard key={chunk.chunk_id} chunk={chunk} index={i} />)
        )}
      </CardContent>
    </Card>
  );
}
