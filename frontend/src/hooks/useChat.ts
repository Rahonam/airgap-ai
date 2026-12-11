import { useCallback, useEffect, useRef, useState } from "react";
import {
  clearDocuments,
  clearTelemetry,
  createConversation,
  DEFAULT_OPTIONS,
  DEFAULT_SYSTEM_PROMPT,
  deleteConversation,
  deleteDocument,
  getConversation,
  getHealth,
  getTelemetrySummary,
  listConversations,
  listDocuments,
  listModels,
  listTools,
  regenerateChat,
  renameConversation,
  streamChat,
  uploadDocuments,
  type ChatMessage,
  type Conversation,
  type GenerationStats,
  type HealthStatus,
  type IndexedDocument,
  type InferenceOptions,
  type LocalModel,
  type TelemetrySummary,
  type ToolDefinitionInfo,
} from "../api/chat";

const STORAGE_KEYS = {
  model: "airgap_ai_selected_model",
  systemPrompt: "airgap_ai_system_prompt",
  options: "airgap_ai_inference_options",
  useRag: "airgap_ai_use_rag",
  enableTools: "airgap_ai_enable_tools",
  enabledTools: "airgap_ai_enabled_tools",
} as const;

function readStoredBool(key: string, fallback: boolean): boolean {
  try {
    const val = window.localStorage.getItem(key);
    if (val === "true") return true;
    if (val === "false") return false;
    return fallback;
  } catch {
    return fallback;
  }
}

function readStoredStringArray(key: string): string[] | null {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === "string") : null;
  } catch {
    return null;
  }
}

function readStoredString(key: string, fallback: string): string {
  try {
    return window.localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}

function readStoredOptions(): InferenceOptions {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEYS.options);
    if (!raw) return DEFAULT_OPTIONS;
    return { ...DEFAULT_OPTIONS, ...(JSON.parse(raw) as Partial<InferenceOptions>) };
  } catch {
    return DEFAULT_OPTIONS;
  }
}

function formatGenerationStats(stats: GenerationStats): string {
  const tokens = stats.eval_count ?? 0;
  const duration = stats.eval_duration ?? 0;
  const tps =
    duration > 0 ? `${(tokens / (duration / 1_000_000_000)).toFixed(1)} tok/s` : "N/A";
  return `${tokens} tokens · ${tps}`;
}

export function useChat() {
  const [models, setModels] = useState<LocalModel[]>([]);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState(() =>
    readStoredString(STORAGE_KEYS.model, "qwen3.5:4b-mlx")
  );
  const [systemPrompt, setSystemPrompt] = useState(() =>
    readStoredString(STORAGE_KEYS.systemPrompt, DEFAULT_SYSTEM_PROMPT)
  );
  const [options, setOptions] = useState<InferenceOptions>(readStoredOptions);

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(null);

  const [useRag, setUseRag] = useState(() => readStoredBool(STORAGE_KEYS.useRag, true));
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [isUploadingDocs, setIsUploadingDocs] = useState(false);

  const [enableTools, setEnableTools] = useState(() =>
    readStoredBool(STORAGE_KEYS.enableTools, false)
  );
  const [availableTools, setAvailableTools] = useState<ToolDefinitionInfo[]>([]);
  const [enabledTools, setEnabledTools] = useState<string[]>(
    () => readStoredStringArray(STORAGE_KEYS.enabledTools) ?? []
  );

  const [telemetry, setTelemetry] = useState<TelemetrySummary | null>(null);

  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");

  const abortControllerRef = useRef<AbortController | null>(null);
  const loadVersionRef = useRef(0);

  const isStreaming = streamingMessageId !== null;

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.model, selectedModel);
    } catch {
      // Ignore storage errors.
    }
  }, [selectedModel]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.systemPrompt, systemPrompt);
    } catch {
      // Ignore storage errors.
    }
  }, [systemPrompt]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.options, JSON.stringify(options));
    } catch {
      // Ignore storage errors.
    }
  }, [options]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.useRag, String(useRag));
    } catch {
      // Ignore storage errors.
    }
  }, [useRag]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.enableTools, String(enableTools));
    } catch {
      // Ignore storage errors.
    }
  }, [enableTools]);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        STORAGE_KEYS.enabledTools,
        JSON.stringify(enabledTools)
      );
    } catch {
      // Ignore storage errors.
    }
  }, [enabledTools]);

  const refreshConversations = useCallback(async () => {
    const items = await listConversations();
    setConversations(items);
  }, []);

  const refreshDocuments = useCallback(async () => {
    const docs = await listDocuments();
    setDocuments(docs);
  }, []);

  const refreshTelemetry = useCallback(async () => {
    const summary = await getTelemetrySummary();
    setTelemetry(summary);
  }, []);

  const openConversation = useCallback(async (id: string) => {
    const version = ++loadVersionRef.current;
    setActiveId(id);
    setMessages([]);
    setError("");
    setIsLoading(true);

    try {
      const conversation = await getConversation(id);
      if (version !== loadVersionRef.current) return;

      setMessages(
        conversation.messages.map((message) => ({
          id: message.id ?? crypto.randomUUID(),
          role: message.role,
          content: message.content,
          thinking: message.thinking ?? undefined,
          model: message.model ?? undefined,
          stats: message.stats ? formatGenerationStats(message.stats) : undefined,
          citations: message.citations ?? undefined,
          tool_calls: message.tool_calls ?? undefined,
          created_at: message.created_at,
        }))
      );
    } catch (err) {
      if (version === loadVersionRef.current) {
        setError(
          err instanceof Error ? err.message : "Could not load conversation"
        );
      }
    } finally {
      if (version === loadVersionRef.current) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadSystemState() {
      try {
        const [healthData, modelList] = await Promise.all([
          getHealth().catch(() => null),
          listModels(),
        ]);

        if (cancelled) return;

        if (healthData) setHealth(healthData);
        setModels(modelList);

        if (modelList.length > 0) {
          setSelectedModel((prev) =>
            modelList.some((item) => item.name === prev)
              ? prev
              : modelList[0].name
          );
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error ? err.message : "Could not load models"
          );
        }
      }
    }

    void loadSystemState();
    void Promise.all([
      listDocuments().then(setDocuments).catch(() => undefined),
      listTools()
        .then((tools) => {
          setAvailableTools(tools);
          setEnabledTools((prev) =>
            prev.length > 0 ? prev : tools.map((t) => t.name)
          );
        })
        .catch(() => undefined),
      getTelemetrySummary().then(setTelemetry).catch(() => undefined),
    ]);
    const intervalId = window.setInterval(() => {
      void loadSystemState();
    }, 30_000);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function initializeConversations() {
      try {
        const items = await listConversations();
        if (cancelled) return;

        setConversations(items);

        if (items.length > 0) {
          await openConversation(items[0].id);
        } else {
          const conversation = await createConversation();
          if (cancelled) return;
          await refreshConversations();
          await openConversation(conversation.id);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Application initialization failed"
          );
          setIsLoading(false);
        }
      }
    }

    void initializeConversations();
    return () => {
      cancelled = true;
    };
  }, [openConversation, refreshConversations]);

  const handleNewConversation = useCallback(async () => {
    if (isStreaming) return;
    const current = conversations.find((item) => item.id === activeId);
    if (current && current.title === "New conversation" && messages.length === 0) {
      return;
    }
    try {
      const conversation = await createConversation();
      await refreshConversations();
      await openConversation(conversation.id);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not create conversation"
      );
    }
  }, [activeId, conversations, isStreaming, messages.length, openConversation, refreshConversations]);

  const handleRenameConversation = useCallback(
    async (id: string, title: string) => {
      try {
        await renameConversation(id, title);
        await refreshConversations();
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Could not rename conversation"
        );
      }
    },
    [refreshConversations]
  );

  const handleDeleteConversation = useCallback(
    async (id: string) => {
      try {
        await deleteConversation(id);
        const remaining = await listConversations();
        setConversations(remaining);

        if (activeId === id) {
          if (remaining.length > 0) {
            await openConversation(remaining[0].id);
          } else {
            const fresh = await createConversation();
            await refreshConversations();
            await openConversation(fresh.id);
          }
        }
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Could not delete conversation"
        );
      }
    },
    [activeId, openConversation, refreshConversations]
  );

  const handleUploadDocuments = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      setError("");
      setIsUploadingDocs(true);
      try {
        await uploadDocuments(files);
        await Promise.all([refreshDocuments(), refreshTelemetry()]);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Could not index uploaded documents"
        );
      } finally {
        setIsUploadingDocs(false);
      }
    },
    [refreshDocuments, refreshTelemetry]
  );

  const handleDeleteDocument = useCallback(
    async (id: string) => {
      setError("");
      try {
        await deleteDocument(id);
        await Promise.all([refreshDocuments(), refreshTelemetry()]);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Could not delete document"
        );
      }
    },
    [refreshDocuments, refreshTelemetry]
  );

  const handleClearDocuments = useCallback(async () => {
    setError("");
    try {
      await clearDocuments();
      await Promise.all([refreshDocuments(), refreshTelemetry()]);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not clear knowledge base"
      );
    }
  }, [refreshDocuments, refreshTelemetry]);

  const handleToggleTool = useCallback((name: string) => {
    setEnabledTools((prev) =>
      prev.includes(name) ? prev.filter((item) => item !== name) : [...prev, name]
    );
  }, []);

  const handleClearTelemetry = useCallback(async () => {
    setError("");
    try {
      await clearTelemetry();
      await refreshTelemetry();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Could not clear telemetry"
      );
    }
  }, [refreshTelemetry]);

  const handleSendMessage = useCallback(
    async (rawText: string) => {
      const text = rawText.trim();
      if (!text || isStreaming || isLoading) return false;

      setError("");
      let conversationId = activeId;

      const assistantId = crypto.randomUUID();
      setStreamingMessageId(assistantId);

      try {
        if (!conversationId) {
          const conversation = await createConversation();
          conversationId = conversation.id;
          setActiveId(conversationId);
          await refreshConversations();
        }

        const userMessage: ChatMessage = {
          id: crypto.randomUUID(),
          role: "user",
          content: text,
        };

        setMessages((prev) => [
          ...prev,
          userMessage,
          {
            id: assistantId,
            role: "assistant",
            content: "",
            thinking: "",
          },
        ]);

        const controller = new AbortController();
        abortControllerRef.current = controller;

        await streamChat(
          conversationId,
          text,
          controller.signal,
          {
            onCitations(citations) {
              setMessages((prev) =>
                prev.map((item) =>
                  item.id === assistantId ? { ...item, citations } : item
                )
              );
            },
            onToolCall(toolCall) {
              setMessages((prev) =>
                prev.map((item) =>
                  item.id === assistantId
                    ? { ...item, tool_calls: [...(item.tool_calls ?? []), toolCall] }
                    : item
                )
              );
            },
            onToolResult(toolResult) {
              setMessages((prev) =>
                prev.map((item) => {
                  if (item.id !== assistantId) return item;
                  const existing = item.tool_calls ?? [];
                  const updated = existing.some((t) => t.id === toolResult.id)
                    ? existing.map((t) => (t.id === toolResult.id ? toolResult : t))
                    : [...existing, toolResult];
                  return { ...item, tool_calls: updated };
                })
              );
            },
            onThinking(chunk) {
              setMessages((prev) =>
                prev.map((item) =>
                  item.id === assistantId
                    ? { ...item, thinking: (item.thinking ?? "") + chunk }
                    : item
                )
              );
            },
            onChunk(chunk) {
              setMessages((prev) =>
                prev.map((item) =>
                  item.id === assistantId
                    ? { ...item, content: item.content + chunk }
                    : item
                )
              );
            },
            onDone(stats) {
              const formatted = formatGenerationStats(stats);
              setMessages((prev) =>
                prev.map((item) =>
                  item.id === assistantId ? { ...item, stats: formatted } : item
                )
              );
            },
          },
          selectedModel,
          systemPrompt,
          options,
          {
            useRag: useRag && documents.length > 0,
            enableTools,
            enabledTools,
          }
        );
        return true;
      } catch (err) {
        if (err instanceof Error && err.name !== "AbortError") {
          setError(err.message);
        }
        return false;
      } finally {
        abortControllerRef.current = null;
        setStreamingMessageId(null);
        await Promise.all([
          refreshConversations().catch(() => undefined),
          refreshTelemetry().catch(() => undefined),
        ]);
      }
    },
    [
      activeId,
      documents.length,
      enableTools,
      enabledTools,
      isLoading,
      isStreaming,
      options,
      refreshConversations,
      refreshTelemetry,
      selectedModel,
      systemPrompt,
      useRag,
    ]
  );

  const handleRegenerate = useCallback(async () => {
    if (!activeId || isStreaming || isLoading) return;

    const lastUserIdx = messages.map((m) => m.role).lastIndexOf("user");
    if (lastUserIdx === -1) return;

    const assistantId = crypto.randomUUID();
    setError("");
    setStreamingMessageId(assistantId);

    setMessages((prev) => [
      ...prev.slice(0, lastUserIdx + 1),
      {
        id: assistantId,
        role: "assistant",
        content: "",
        thinking: "",
      },
    ]);

    try {
      const controller = new AbortController();
      abortControllerRef.current = controller;

      await regenerateChat(
        activeId,
        controller.signal,
        {
          onCitations(citations) {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId ? { ...item, citations } : item
              )
            );
          },
          onToolCall(toolCall) {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? { ...item, tool_calls: [...(item.tool_calls ?? []), toolCall] }
                  : item
              )
            );
          },
          onToolResult(toolResult) {
            setMessages((prev) =>
              prev.map((item) => {
                if (item.id !== assistantId) return item;
                const existing = item.tool_calls ?? [];
                const updated = existing.some((t) => t.id === toolResult.id)
                  ? existing.map((t) => (t.id === toolResult.id ? toolResult : t))
                  : [...existing, toolResult];
                return { ...item, tool_calls: updated };
              })
            );
          },
          onThinking(chunk) {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? { ...item, thinking: (item.thinking ?? "") + chunk }
                  : item
              )
            );
          },
          onChunk(chunk) {
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId
                  ? { ...item, content: item.content + chunk }
                  : item
              )
            );
          },
          onDone(stats) {
            const formatted = formatGenerationStats(stats);
            setMessages((prev) =>
              prev.map((item) =>
                item.id === assistantId ? { ...item, stats: formatted } : item
              )
            );
          },
        },
        selectedModel,
        systemPrompt,
        options,
        {
          useRag: useRag && documents.length > 0,
          enableTools,
          enabledTools,
        }
      );
    } catch (err) {
      if (err instanceof Error && err.name !== "AbortError") {
        setError(err.message);
      }
    } finally {
      abortControllerRef.current = null;
      setStreamingMessageId(null);
      await Promise.all([
        refreshConversations().catch(() => undefined),
        refreshTelemetry().catch(() => undefined),
      ]);
    }
  }, [
    activeId,
    documents.length,
    enableTools,
    enabledTools,
    isLoading,
    isStreaming,
    messages,
    options,
    refreshConversations,
    refreshTelemetry,
    selectedModel,
    systemPrompt,
    useRag,
  ]);

  const handleCancel = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const handleResetSettings = useCallback(() => {
    setOptions(DEFAULT_OPTIONS);
    setSystemPrompt(DEFAULT_SYSTEM_PROMPT);
  }, []);

  const activeConversation =
    conversations.find((item) => item.id === activeId) ?? null;

  return {
    models,
    health,
    selectedModel,
    setSelectedModel,
    systemPrompt,
    setSystemPrompt,
    options,
    setOptions,
    conversations,
    activeId,
    activeConversation,
    messages,
    streamingMessageId,
    isStreaming,
    isLoading,
    error,
    setError,
    useRag,
    setUseRag,
    documents,
    isUploadingDocs,
    handleUploadDocuments,
    handleDeleteDocument,
    handleClearDocuments,
    enableTools,
    setEnableTools,
    availableTools,
    enabledTools,
    handleToggleTool,
    telemetry,
    refreshTelemetry,
    handleClearTelemetry,
    openConversation,
    handleNewConversation,
    handleRenameConversation,
    handleDeleteConversation,
    handleSendMessage,
    handleRegenerate,
    handleCancel,
    handleResetSettings,
  };
}
