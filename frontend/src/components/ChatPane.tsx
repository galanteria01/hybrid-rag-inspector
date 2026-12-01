import { useEffect, useRef } from "react";
import { Send, Trash2, Sparkles, User, Bot, SlidersHorizontal } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import type { ChatMessage } from "@/lib/types";

function CitationPills({ text }: { text: string }) {
  const parts: React.ReactNode[] = [];
  const re = /\[([a-zA-Z0-9_.-]+)\]/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let key = 0;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push(<span key={key++}>{text.slice(last, m.index)}</span>);
    parts.push(
      <span
        key={key++}
        className="inline-flex items-center rounded-full bg-primary/10 px-2 py-0.5 text-[11px] font-medium tracking-wide text-primary ring-1 ring-primary/20"
      >
        [{m[1]}]
      </span>
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(<span key={key++}>{text.slice(last)}</span>);
  return <>{parts}</>;
}

function MessageBubble({ msg }: { msg: ChatMessage }) {
  const isUser = msg.role === "user";
  if (isUser) {
    return (
      <div className="flex justify-end gap-2">
        <div className="max-w-[78%] rounded-[18px] rounded-br-md bg-foreground px-4 py-3 text-sm leading-relaxed text-background shadow-sm">
          {msg.content}
        </div>
        <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted text-muted-foreground">
          <User className="h-3.5 w-3.5" />
        </div>
      </div>
    );
  }
  return (
    <div className="flex justify-start gap-2">
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
        <Bot className="h-3.5 w-3.5" />
      </div>
      <div className="max-w-[82%] rounded-[18px] rounded-bl-md border bg-card px-4 py-3 text-sm leading-relaxed shadow-sm">
        <CitationPills text={msg.content} />
        {msg.streaming && <span className="ml-1 inline-block h-3 w-1 animate-pulse rounded bg-foreground/30 align-middle" />}
      </div>
    </div>
  );
}

const PRESET_LABELS: Record<string, string> = {
  Balanced: "Balanced",
  "Dense-heavy": "Dense",
  "Sparse-heavy": "Sparse",
  "Graph-heavy": "Graph",
};

interface ChatPaneProps {
  messages: ChatMessage[];
  query: string;
  onQueryChange: (v: string) => void;
  onSend: () => void;
  onClear: () => void;
  isLoading: boolean;
  topK: number;
  onTopKChange: (v: number) => void;
  rrfWeights: Record<string, number>;
  onRrfWeightsChange: (w: Record<string, number>) => void;
  onApplyPreset: (name: string) => void;
}

export function ChatPane({
  messages,
  query,
  onQueryChange,
  onSend,
  onClear,
  isLoading,
  topK,
  onTopKChange,
  rrfWeights,
  onRrfWeightsChange,
  onApplyPreset,
}: ChatPaneProps) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const activePreset =
    Object.entries({ dense: rrfWeights.dense, sparse: rrfWeights.sparse, graph: rrfWeights.graph } as Record<string, number>).join(",") ===
    "1,1,1"
      ? "Balanced"
      : null;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  return (
    <Card className="flex flex-col overflow-hidden">
      <CardHeader className="flex-row items-center justify-between space-y-0 border-b bg-card py-3">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-primary/10 text-primary">
            <Sparkles className="h-3.5 w-3.5" />
          </div>
          <CardTitle>Chat</CardTitle>
          {messages.length > 0 && <Badge variant="secondary" className="ml-1 text-[11px]">{messages.length} msgs</Badge>}
        </div>
        <Button variant="ghost" size="sm" onClick={onClear} disabled={messages.length === 0} className="rounded-full">
          <Trash2 className="h-3.5 w-3.5" /> Clear
        </Button>
      </CardHeader>

      <CardContent className="flex flex-1 flex-col gap-3 overflow-hidden p-4 pt-3">
        {/* Messages */}
        <div className="flex-1 space-y-4 overflow-y-auto rounded-2xl border bg-muted/20 p-4">
          {messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-3 py-10 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                <Sparkles className="h-6 w-6" />
              </div>
              <div>
                <p className="text-sm font-medium">Start a conversation</p>
                <p className="mx-auto mt-1 max-w-[36ch] text-xs leading-relaxed text-muted-foreground">
                  Ask anything about your ingested documents. Evidence and graph traces will appear on the right.
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-1.5 pt-2">
                {[
                  "Summarize the key findings",
                  "What entities are mentioned?",
                  "Compare the two documents",
                ].map((s) => (
                  <button
                    key={s}
                    onClick={() => onQueryChange(s)}
                    className="rounded-full border bg-card px-3 py-1.5 text-xs hover:bg-accent"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((m) => <MessageBubble key={m.id} msg={m} />)
          )}
          <div ref={bottomRef} />
        </div>

        {/* Controls */}
        <div className="rounded-2xl border bg-card p-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-3.5 w-3.5 text-muted-foreground" />
              <span className="text-xs font-medium text-muted-foreground">top_k</span>
              <input
                type="range"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                className="h-1.5 w-24 accent-primary"
              />
              <span className="min-w-6 rounded-full bg-foreground px-2 py-0.5 text-center text-xs font-semibold text-background tabular-nums">
                {topK}
              </span>
            </div>
            <div className="ml-auto flex flex-wrap items-center gap-1">
              {Object.entries(PRESET_LABELS).map(([preset, label]) => {
                const isActive =
                  (preset === "Balanced" && rrfWeights.dense === 1 && rrfWeights.sparse === 1 && rrfWeights.graph === 1) ||
                  (preset === "Dense-heavy" && rrfWeights.dense === 2) ||
                  (preset === "Sparse-heavy" && rrfWeights.sparse === 2) ||
                  (preset === "Graph-heavy" && rrfWeights.graph === 2);
                return (
                  <button
                    key={preset}
                    onClick={() => onApplyPreset(preset)}
                    className={`rounded-full px-3 py-1.5 text-xs font-medium transition-colors ${isActive ? "bg-foreground text-background" : "border bg-card hover:bg-accent"}`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            {Object.entries(rrfWeights).map(([key, val]) => (
              <label key={key} className="flex items-center gap-1.5 rounded-full border bg-muted/40 px-3 py-1.5 text-xs">
                <span className="font-medium capitalize">{key}</span>
                <input
                  type="number"
                  min={0}
                  max={5}
                  step={0.1}
                  value={val}
                  onChange={(e) => onRrfWeightsChange({ ...rrfWeights, [key]: Number(e.target.value) })}
                  className="h-6 w-14 rounded-full border border-input bg-card px-2 text-center text-xs tabular-nums"
                />
              </label>
            ))}
          </div>
        </div>

        {/* Composer */}
        <div className="flex items-end gap-2">
          <div className="relative flex-1">
            <Textarea
              placeholder="Ask a question…  (Shift+Enter for new line)"
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  onSend();
                }
              }}
              rows={2}
              className="min-h-[52px] resize-none pr-12"
            />
            <span className="pointer-events-none absolute bottom-2 right-3 text-[11px] text-muted-foreground">↵ send</span>
          </div>
          <Button onClick={onSend} disabled={!query.trim() || isLoading} size="icon" className="h-[52px] w-[52px] shrink-0 rounded-2xl">
            <Send className="h-4 w-4" />
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}
