import { useCallback, useRef, useState } from "react";
import { API_BASE } from "@/lib/utils";
import type {
  ActiveModelsMeta,
  ChatMessage,
  EvidenceChunk,
  FailureDiagnostic,
  GraphEdgeTrace,
  QueryResponse,
  RrfWeights,
  RRF_PRESETS,
} from "@/lib/types";
import { RRF_PRESETS as PRESETS } from "@/lib/types";

export { PRESETS as RRF_PRESETS };

interface InspectorState {
  query: string;
  topK: number;
  rrfWeights: RrfWeights;
  messages: ChatMessage[];
  streamingAnswer: string;
  evidence: EvidenceChunk[];
  subgraph: GraphEdgeTrace[];
  diagnostics: FailureDiagnostic[];
  latency: Record<string, number> | null;
  models: ActiveModelsMeta | null;
  abstained: boolean;
  isLoading: boolean;
  error: string | null;
  healthModels: ActiveModelsMeta | null;
  graphNodes: number;
  graphEdges: number;
}

function makeId() {
  return Math.random().toString(36).slice(2, 9);
}

export function useGraphRagInspector() {
  const [state, setState] = useState<InspectorState>({
    query: "",
    topK: 5,
    rrfWeights: { ...PRESETS.Balanced },
    messages: [],
    streamingAnswer: "",
    evidence: [],
    subgraph: [],
    diagnostics: [],
    latency: null,
    models: null,
    abstained: false,
    isLoading: false,
    error: null,
    healthModels: null,
    graphNodes: 0,
    graphEdges: 0,
  });

  const abortRef = useRef<AbortController | null>(null);

  const setQuery = useCallback((query: string) => {
    setState((s) => ({ ...s, query }));
  }, []);

  const setTopK = useCallback((topK: number) => {
    setState((s) => ({ ...s, topK }));
  }, []);

  const setRrfWeights = useCallback((rrfWeights: RrfWeights) => {
    setState((s) => ({ ...s, rrfWeights }));
  }, []);

  const applyPreset = useCallback((name: string) => {
    const preset = PRESETS[name];
    if (preset) setState((s) => ({ ...s, rrfWeights: { ...preset } }));
  }, []);

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (!res.ok) return;
      const data = await res.json();
      setState((s) => ({
        ...s,
        healthModels: data.models ?? null,
        graphNodes: data.graph_nodes ?? 0,
        graphEdges: data.graph_edges ?? 0,
      }));
    } catch {
      // ignore
    }
  }, []);

  const sendQuery = useCallback(async () => {
    const q = state.query.trim();
    if (!q) return;

    // Cancel previous request
    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;

    const userMsg: ChatMessage = { id: makeId(), role: "user", content: q };
    const assistantId = makeId();

    setState((s) => ({
      ...s,
      messages: [...s.messages, userMsg, { id: assistantId, role: "assistant", content: "", streaming: true }],
      streamingAnswer: "",
      evidence: [],
      subgraph: [],
      diagnostics: [],
      latency: null,
      models: null,
      abstained: false,
      isLoading: true,
      error: null,
      query: "",
    }));

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          top_k: state.topK,
          rrf_weights: state.rrfWeights,
          stream: true,
        }),
        signal: controller.signal,
      });

      if (!res.ok) {
        const text = await res.text();
        throw new Error(text || `HTTP ${res.status}`);
      }

      // SSE streaming via ReadableStream
      const contentType = res.headers.get("content-type") ?? "";
      if (contentType.includes("text/event-stream") || contentType.includes("event-stream")) {
        const reader = res.body?.getReader();
        if (!reader) throw new Error("No response body");

        const decoder = new TextDecoder();
        let buffer = "";
        let fullAnswer = "";
        let telemetryHandled = false;

        const handleTelemetry = (data: string) => {
          try {
            const payload: QueryResponse = JSON.parse(data);
            setState((s) => ({
              ...s,
              evidence: payload.evidence ?? [],
              subgraph: payload.traversed_subgraph ?? [],
              diagnostics: payload.diagnostics ?? [],
              latency: payload.latency_ms ?? null,
              models: payload.models_used ?? null,
              abstained: payload.abstained ?? false,
              // If answer in telemetry is fuller, use it
              messages: s.messages.map((m) =>
                m.id === assistantId ? { ...m, content: payload.answer || fullAnswer, streaming: false } : m
              ),
            }));
            telemetryHandled = true;
          } catch {
            // ignore parse errors
          }
        };

        const handleToken = (data: string) => {
          // Data may be JSON string or raw token
          let token = data;
          try {
            const parsed = JSON.parse(data);
            if (typeof parsed === "string") token = parsed;
            else if (parsed.token) token = parsed.token;
            else if (parsed.text) token = parsed.text;
            else if (parsed.content) token = parsed.content;
          } catch {
            // raw
          }
          fullAnswer += token;
          setState((s) => ({
            ...s,
            streamingAnswer: fullAnswer,
            messages: s.messages.map((m) =>
              m.id === assistantId ? { ...m, content: fullAnswer } : m
            ),
          }));
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          // Parse SSE events: lines starting with "event:" and "data:"
          const lines = buffer.split("\n");
          // Keep incomplete last line in buffer
          buffer = lines.pop() ?? "";

          let currentEvent = "";
          for (const line of lines) {
            if (line.startsWith("event:")) {
              currentEvent = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              const data = line.slice(5).trim();
              if (!data || data === "[DONE]") continue;
              if (currentEvent === "telemetry") {
                handleTelemetry(data);
              } else if (currentEvent === "token") {
                handleToken(data);
              } else {
                // Heuristic: try telemetry if looks like JSON with evidence
                if (data.startsWith("{") && (data.includes("evidence") || data.includes("traversed_subgraph"))) {
                  handleTelemetry(data);
                } else {
                  handleToken(data);
                }
              }
            } else if (line.trim() === "" ) {
              currentEvent = "";
            } else if (line.startsWith(":")) {
              // SSE comment, ignore
            } else if (line.startsWith("data:") === false && line.trim().startsWith("{")) {
              // Fallback: raw JSON line
              if (line.includes("evidence") || line.includes("traversed_subgraph")) {
                handleTelemetry(line.trim());
              }
            }
          }
        }

        // Handle any remaining buffer
        if (buffer.trim()) {
          const b = buffer.trim();
          if (b.startsWith("data:")) {
            const data = b.slice(5).trim();
            if (data && data !== "[DONE]") {
              if (data.includes("evidence") || data.includes("traversed_subgraph")) {
                handleTelemetry(data);
              }
            }
          }
        }

        // If no telemetry was received, try non-streaming fallback
        if (!telemetryHandled) {
          setState((s) => ({
            ...s,
            messages: s.messages.map((m) =>
              m.id === assistantId ? { ...m, streaming: false } : m
            ),
          }));
        } else {
          setState((s) => ({
            ...s,
            streamingAnswer: "",
            messages: s.messages.map((m) =>
              m.id === assistantId ? { ...m, streaming: false } : m
            ),
          }));
        }
      } else {
        // Non-SSE JSON response
        const payload: QueryResponse = await res.json();
        setState((s) => ({
          ...s,
          evidence: payload.evidence ?? [],
          subgraph: payload.traversed_subgraph ?? [],
          diagnostics: payload.diagnostics ?? [],
          latency: payload.latency_ms ?? null,
          models: payload.models_used ?? null,
          abstained: payload.abstained ?? false,
          messages: s.messages.map((m) =>
            m.id === assistantId ? { ...m, content: payload.answer, streaming: false } : m
          ),
        }));
      }
    } catch (err: unknown) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      const msg = err instanceof Error ? err.message : String(err);
      setState((s) => ({
        ...s,
        error: msg,
        messages: s.messages.map((m) =>
          m.id === assistantId ? { ...m, content: `Error: ${msg}`, streaming: false } : m
        ),
      }));
    } finally {
      setState((s) => ({ ...s, isLoading: false, streamingAnswer: "" }));
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
    }
  }, [state.query, state.topK, state.rrfWeights]);

  const clearChat = useCallback(() => {
    if (abortRef.current) abortRef.current.abort();
    setState((s) => ({
      ...s,
      messages: [],
      streamingAnswer: "",
      evidence: [],
      subgraph: [],
      diagnostics: [],
      latency: null,
      error: null,
      abstained: false,
    }));
  }, []);

  return {
    ...state,
    setQuery,
    setTopK,
    setRrfWeights,
    applyPreset,
    sendQuery,
    clearChat,
    fetchHealth,
  };
}
