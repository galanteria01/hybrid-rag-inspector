import { useCallback, useRef, useState } from "react";
import { FileUp, Loader2, Check, X, FileText } from "lucide-react";
import { API_BASE } from "@/lib/utils";
import type { IngestResponse } from "@/lib/types";

export function IngestPanel({ onDone }: { onDone?: () => void }) {
  const [files, setFiles] = useState<File[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<IngestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = useCallback((list: FileList | File[]) => {
    setFiles((prev) => [...prev, ...Array.from(list)]);
    setResult(null);
    setError(null);
  }, []);

  const removeAt = (idx: number) => setFiles((f) => f.filter((_, i) => i !== idx));

  const doIngest = async () => {
    if (files.length === 0) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      for (const f of files) fd.append("files", f, f.name);
      const res = await fetch(`${API_BASE}/ingest`, { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text() || `HTTP ${res.status}`);
      const data: IngestResponse = await res.json();
      setResult(data);
      onDone?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-2xl border bg-card p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold">Ingest documents</h3>
        <span className="text-xs text-muted-foreground">PDF · TXT · MD</span>
      </div>

      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); if (e.dataTransfer.files.length) addFiles(e.dataTransfer.files); }}
        onClick={() => inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center gap-2 rounded-2xl border-2 border-dashed px-6 py-8 text-center transition-colors ${dragOver ? "border-primary bg-primary/5" : "border-border bg-muted/30 hover:bg-muted/50"}`}
      >
        <div className="flex h-10 w-10 items-center justify-center rounded-full bg-primary/10 text-primary">
          <FileUp className="h-5 w-5" />
        </div>
        <p className="text-sm font-medium">Drop files here or click to browse</p>
        <p className="text-xs text-muted-foreground">Documents are chunked, embedded, and indexed into the knowledge graph.</p>
        <input ref={inputRef} type="file" multiple accept=".pdf,.txt,.md,.markdown" className="hidden" onChange={(e) => { if (e.target.files?.length) addFiles(e.target.files); e.target.value = ""; }} />
      </div>

      {files.length > 0 && (
        <div className="mt-3 space-y-2">
          {files.map((f, i) => (
            <div key={`${f.name}-${i}`} className="flex items-center gap-2 rounded-xl border bg-background px-3 py-2 text-xs">
              <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
              <span className="min-w-0 flex-1 truncate font-medium">{f.name}</span>
              <span className="text-muted-foreground">{(f.size / 1024).toFixed(0)} KB</span>
              <button onClick={(e) => { e.stopPropagation(); removeAt(i); }} className="rounded-full p-1 hover:bg-muted"><X className="h-3.5 w-3.5" /></button>
            </div>
          ))}
          <div className="flex gap-2 pt-1">
            <button
              onClick={doIngest}
              disabled={loading}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-full bg-primary px-5 py-2.5 text-sm font-medium text-primary-foreground shadow-sm hover:bg-primary/90 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />}
              {loading ? "Indexing…" : `Ingest ${files.length} file${files.length > 1 ? "s" : ""}`}
            </button>
            <button onClick={() => { setFiles([]); setResult(null); setError(null); }} className="rounded-full border bg-card px-5 py-2.5 text-sm font-medium hover:bg-accent">Clear</button>
          </div>
        </div>
      )}

      {result && (
        <div className="mt-3 flex flex-wrap items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2.5 text-xs text-emerald-800 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-200">
          <Check className="h-4 w-4" />
          <span className="font-medium">Ingested {result.doc_ids.join(", ") || "—"}</span>
          <span className="text-emerald-600 dark:text-emerald-300">· {result.chunk_count} chunks · {result.node_count} nodes · {result.edge_count} edges</span>
        </div>
      )}
      {error && <div className="mt-3 rounded-xl border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-destructive">{error}</div>}
    </div>
  );
}
