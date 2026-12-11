export type DocumentChunkCitation = {
  chunk_id: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  score: number;
  retrieval_mode: string;
  excerpt: string;
};

export type ToolCallRecord = {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  result?: string;
  duration_ms?: number;
  status: "running" | "ok" | "error";
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  thinking?: string;
  model?: string;
  stats?: string;
  citations?: DocumentChunkCitation[];
  tool_calls?: ToolCallRecord[];
  created_at?: string;
};

export type Conversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
};

export type ConversationDetail = Conversation & {
  messages: Array<{
    id: string;
    role: "user" | "assistant";
    content: string;
    thinking?: string | null;
    model?: string | null;
    stats?: GenerationStats | null;
    citations?: DocumentChunkCitation[] | null;
    tool_calls?: ToolCallRecord[] | null;
    created_at: string;
  }>;
};

export type InferenceOptions = {
  temperature: number;
  top_p: number;
  top_k: number;
  repeat_penalty: number;
  num_ctx: number;
  num_predict: number;
};

export type LocalModel = {
  name: string;
  size: number | null;
  parameter_size: string | null;
  quantization: string | null;
};

export type HealthStatus = {
  status: "ok" | "degraded";
  database: "ok" | "error";
  ollama: "ok" | "unavailable";
  default_model: string;
};

export type GenerationStats = {
  eval_count?: number;
  eval_duration?: number;
  prompt_eval_count?: number;
  prompt_eval_duration?: number;
  load_duration?: number;
  total_duration?: number;
  telemetry?: {
    ttft_ms?: number | null;
    total_duration_ms?: number;
    rag_mode?: string;
    rag_chunks_used?: number;
    tool_calls_count?: number;
  };
};

export type IndexedDocument = {
  id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  chunk_count: number;
  embedding_model: string | null;
  created_at: string;
};

export type ToolDefinitionInfo = {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
};

export type TelemetryEvent = {
  id: string;
  conversation_id: string;
  model: string;
  status: string;
  ttft_ms: number | null;
  total_duration_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  tokens_per_second: number | null;
  rag_enabled: boolean;
  rag_chunks_used: number;
  rag_mode: string;
  tools_enabled: boolean;
  tool_calls_count: number;
  error_message: string | null;
  created_at: string;
};

export type ModelTelemetryStats = {
  model: string;
  requests: number;
  avg_tokens_per_second: number | null;
  avg_ttft_ms: number | null;
  total_tokens: number;
};

export type TelemetrySummary = {
  total_requests: number;
  completed_requests: number;
  error_requests: number;
  cancelled_requests: number;
  success_rate: number;
  avg_ttft_ms: number | null;
  avg_tokens_per_second: number | null;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  rag_requests: number;
  tool_invocations: number;
  indexed_documents: number;
  indexed_chunks: number;
  by_model: ModelTelemetryStats[];
  recent_events: TelemetryEvent[];
};

export type StreamCallbacks = {
  onChunk: (content: string) => void;
  onThinking?: (content: string) => void;
  onCitations?: (citations: DocumentChunkCitation[]) => void;
  onToolCall?: (toolCall: ToolCallRecord) => void;
  onToolResult?: (toolResult: ToolCallRecord) => void;
  onDone?: (stats: GenerationStats) => void;
};

export const DEFAULT_SYSTEM_PROMPT =
  "You are a helpful AI assistant. Answer clearly and accurately. Use examples when helpful.";

export const SYSTEM_PROMPT_PRESETS: Array<{ label: string; prompt: string }> = [
  {
    label: "Balanced",
    prompt: DEFAULT_SYSTEM_PROMPT,
  },
  {
    label: "Concise",
    prompt:
      "You are a concise, direct technical assistant. Give accurate answers with minimal fluff.",
  },
  {
    label: "Code Reviewer",
    prompt:
      "You are a senior software engineer reviewing code. Identify bugs, edge cases, performance issues, and concrete improvements.",
  },
  {
    label: "Tutor",
    prompt:
      "You are a patient technical tutor. Break concepts down step-by-step with clear analogies and small code examples.",
  },
];

export const DEFAULT_OPTIONS: InferenceOptions = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  repeat_penalty: 1.1,
  num_ctx: 4096,
  num_predict: 512,
};

const API = "/api";

async function extractErrorMessage(
  response: Response,
  fallback: string
): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown; error?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
    if (typeof body.error === "string" && body.error.trim()) {
      return body.error;
    }
  } catch {
    // Ignore non-JSON error responses.
  }
  return `${fallback} (${response.status})`;
}

export async function getHealth(): Promise<HealthStatus> {
  const response = await fetch("/health");
  if (!response.ok) {
    throw new Error("Health check failed");
  }
  return response.json();
}

export async function listModels(): Promise<LocalModel[]> {
  const response = await fetch(`${API}/models`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not retrieve installed models")
    );
  }
  return response.json();
}

export async function listConversations(): Promise<Conversation[]> {
  const response = await fetch(`${API}/conversations`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not load conversations")
    );
  }
  return response.json();
}

export async function createConversation(
  title = "New conversation"
): Promise<Conversation> {
  const response = await fetch(`${API}/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not create conversation")
    );
  }
  return response.json();
}

export async function getConversation(
  id: string
): Promise<ConversationDetail> {
  const response = await fetch(`${API}/conversations/${id}`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not load conversation")
    );
  }
  return response.json();
}

export async function renameConversation(
  id: string,
  title: string
): Promise<Conversation> {
  const response = await fetch(`${API}/conversations/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not rename conversation")
    );
  }
  return response.json();
}

export async function deleteConversation(id: string): Promise<void> {
  const response = await fetch(`${API}/conversations/${id}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not delete conversation")
    );
  }
}

async function consumeSseStream(
  response: Response,
  callbacks: StreamCallbacks
): Promise<void> {
  if (!response.ok) {
    throw new Error(await extractErrorMessage(response, "Request failed"));
  }

  if (!response.body) {
    throw new Error("Streaming response body is unavailable");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  function processFrame(frame: string) {
    let event = "message";
    const data: string[] = [];

    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        event = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        data.push(line.slice(5).trimStart());
      }
    }

    if (!data.length) return;

    const payload = JSON.parse(data.join("\n")) as {
      content?: string;
      error?: string;
      citations?: DocumentChunkCitation[];
      id?: string;
      name?: string;
      arguments?: Record<string, unknown>;
      result?: string;
      duration_ms?: number;
      status?: "ok" | "error";
    } & GenerationStats;

    if (event === "error") {
      throw new Error(payload.error ?? "Streaming failed");
    }

    if (event === "citations" && payload.citations) {
      callbacks.onCitations?.(payload.citations);
    }

    if (event === "tool_call" && payload.id && payload.name) {
      callbacks.onToolCall?.({
        id: payload.id,
        name: payload.name,
        arguments: payload.arguments ?? {},
        status: "running",
      });
    }

    if (event === "tool_result" && payload.id && payload.name) {
      callbacks.onToolResult?.({
        id: payload.id,
        name: payload.name,
        arguments: payload.arguments ?? {},
        result: payload.result,
        duration_ms: payload.duration_ms,
        status: payload.status ?? "ok",
      });
    }

    if (event === "thinking" && payload.content) {
      callbacks.onThinking?.(payload.content);
    }

    if (event === "message" && payload.content) {
      callbacks.onChunk(payload.content);
    }

    if (event === "done") {
      callbacks.onDone?.(payload);
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        processFrame(frame);
        boundary = buffer.indexOf("\n\n");
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      processFrame(buffer);
    }
  } finally {
    reader.releaseLock();
  }
}

export type ChatCapabilityOptions = {
  useRag: boolean;
  enableTools: boolean;
  enabledTools: string[];
};

export async function streamChat(
  conversationId: string,
  message: string,
  signal: AbortSignal,
  callbacks: StreamCallbacks,
  model: string,
  systemPrompt: string,
  options: InferenceOptions,
  capabilities?: ChatCapabilityOptions
): Promise<void> {
  const response = await fetch(`${API}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      conversation_id: conversationId,
      message,
      model,
      system_prompt: systemPrompt,
      options,
      use_rag: capabilities?.useRag ?? false,
      enable_tools: capabilities?.enableTools ?? false,
      enabled_tools: capabilities?.enabledTools,
    }),
    signal,
  });

  await consumeSseStream(response, callbacks);
}

export async function regenerateChat(
  conversationId: string,
  signal: AbortSignal,
  callbacks: StreamCallbacks,
  model: string,
  systemPrompt: string,
  options: InferenceOptions,
  capabilities?: ChatCapabilityOptions
): Promise<void> {
  const response = await fetch(`${API}/chat/regenerate`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      conversation_id: conversationId,
      model,
      system_prompt: systemPrompt,
      options,
      use_rag: capabilities?.useRag ?? false,
      enable_tools: capabilities?.enableTools ?? false,
      enabled_tools: capabilities?.enabledTools,
    }),
    signal,
  });

  await consumeSseStream(response, callbacks);
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export async function listDocuments(): Promise<IndexedDocument[]> {
  const response = await fetch(`${API}/documents`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not load knowledge base documents")
    );
  }
  return response.json();
}

export async function uploadDocuments(
  files: File[]
): Promise<{ documents: IndexedDocument[]; retrieval_mode: string }> {
  const encodedFiles = await Promise.all(
    files.map(async (file) => ({
      filename: file.webkitRelativePath || file.name,
      content_base64: arrayBufferToBase64(await file.arrayBuffer()),
    }))
  );

  const response = await fetch(`${API}/documents/upload`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ files: encodedFiles }),
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not index selected documents")
    );
  }
  return response.json();
}

export async function deleteDocument(id: string): Promise<void> {
  const response = await fetch(`${API}/documents/${id}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not delete document")
    );
  }
}

export async function clearDocuments(): Promise<void> {
  const response = await fetch(`${API}/documents`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not clear knowledge base")
    );
  }
}

export async function listTools(): Promise<ToolDefinitionInfo[]> {
  const response = await fetch(`${API}/tools`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not load available tools")
    );
  }
  return response.json();
}

export async function getTelemetrySummary(): Promise<TelemetrySummary> {
  const response = await fetch(`${API}/telemetry/summary`);
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not load telemetry metrics")
    );
  }
  return response.json();
}

export async function clearTelemetry(): Promise<void> {
  const response = await fetch(`${API}/telemetry`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(
      await extractErrorMessage(response, "Could not clear telemetry")
    );
  }
}
