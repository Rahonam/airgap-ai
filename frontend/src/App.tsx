import { useEffect, useRef, useState } from "react";
import {
  DownloadIcon,
  MenuIcon,
  MoonIcon,
  SendIcon,
  SlidersIcon,
  SparklesIcon,
  StopIcon,
  SunIcon,
} from "./components/Icons";
import { MessageBubble } from "./components/MessageBubble";
import { SettingsDrawer } from "./components/SettingsDrawer";
import { Sidebar, type SidebarTab } from "./components/Sidebar";
import { useChat } from "./hooks/useChat";
import "./App.css";

const STARTER_PROMPTS = [
  "Explain async/await in Python with a practical FastAPI example.",
  "Compare quantization levels like Q4_K_M vs Q8_0 for local LLMs.",
  "Write a clean TypeScript helper to parse Server-Sent Events.",
  "Help me structure a system prompt for accurate code reviews.",
];

type Theme = "light" | "dark";

function getInitialTheme(): Theme {
  try {
    const saved = window.localStorage.getItem("airgap_ai_theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage errors.
  }
  return window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function App() {
  const {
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
  } = useChat();

  const [input, setInput] = useState("");
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("chats");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoScrollRef = useRef(true);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("airgap_ai_theme", theme);
    } catch {
      // Ignore storage errors.
    }
  }, [theme]);

  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container || !shouldAutoScrollRef.current) return;
    container.scrollTop = container.scrollHeight;
  }, [messages]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [input]);

  function handleMessagesScroll() {
    const container = messagesContainerRef.current;
    if (!container) return;
    const distanceFromBottom =
      container.scrollHeight - container.scrollTop - container.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom < 80;
  }

  async function submitPrompt(text = input) {
    if (!text.trim() || isStreaming || isLoading) return;
    shouldAutoScrollRef.current = true;
    setInput("");
    const sent = await handleSendMessage(text);
    if (!sent && text === input) {
      setInput(text);
    }
  }

  function handleKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitPrompt();
    }
  }

  const lastAssistantIndex = messages.map((m) => m.role).lastIndexOf("assistant");
  const ollamaOnline = health ? health.ollama === "ok" : models.length > 0;

  function handleExportMarkdown() {
    if (messages.length === 0) return;
    const title = activeConversation?.title ?? "conversation";
    const slug =
      title
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "") || "conversation";

    const lines: string[] = [`# ${title}`, ""];
    for (const msg of messages) {
      const heading = msg.role === "user" ? "## You" : "## Assistant";
      lines.push(heading, "");
      if (msg.thinking?.trim()) {
        lines.push("<details><summary>Thinking</summary>", "", msg.thinking.trim(), "", "</details>", "");
      }
      lines.push(msg.content, "");
    }

    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${slug}.md`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <main className="app-layout">
      <Sidebar
        activeTab={sidebarTab}
        onChangeTab={setSidebarTab}
        conversations={conversations}
        activeId={activeId}
        isStreaming={isStreaming}
        isOpenMobile={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onNewConversation={() => void handleNewConversation()}
        onSelectConversation={(id) => void openConversation(id)}
        onRenameConversation={handleRenameConversation}
        onDeleteConversation={handleDeleteConversation}
        documents={documents}
        useRag={useRag}
        isUploadingDocs={isUploadingDocs}
        onToggleRag={setUseRag}
        onUploadDocuments={handleUploadDocuments}
        onDeleteDocument={handleDeleteDocument}
        onClearDocuments={handleClearDocuments}
        enableTools={enableTools}
        availableTools={availableTools}
        enabledTools={enabledTools}
        onToggleEnableTools={setEnableTools}
        onToggleTool={handleToggleTool}
        telemetry={telemetry}
        onRefreshTelemetry={refreshTelemetry}
        onClearTelemetry={handleClearTelemetry}
      />

      <section className="chat-panel">
        <header className="chat-header">
          <div className="chat-header-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setMobileSidebarOpen(true)}
              aria-label="Open conversations"
            >
              <MenuIcon className="icon-md" />
            </button>
            <div className="chat-title-group">
              <h1>{activeConversation?.title ?? "New conversation"}</h1>
              <div className="model-pill" title="Active Ollama model">
                <span
                  className={`status-dot ${ollamaOnline ? "online" : "offline"}`}
                />
                <span>{selectedModel}</span>
                <span className="pill-sep">·</span>
                <span>Ollama</span>
                {useRag && documents.length > 0 && (
                  <>
                    <span className="pill-sep">·</span>
                    <button
                      type="button"
                      className="cap-badge"
                      onClick={() => {
                        setSidebarTab("data");
                        setMobileSidebarOpen(true);
                      }}
                    >
                      RAG ({documents.length})
                    </button>
                  </>
                )}
                {enableTools && enabledTools.length > 0 && (
                  <>
                    <span className="pill-sep">·</span>
                    <button
                      type="button"
                      className="cap-badge"
                      onClick={() => {
                        setSidebarTab("tools");
                        setMobileSidebarOpen(true);
                      }}
                    >
                      Tools ({enabledTools.length})
                    </button>
                  </>
                )}
              </div>
            </div>
          </div>

          <div className="chat-header-actions">
            <button
              type="button"
              className="header-btn"
              onClick={handleExportMarkdown}
              disabled={messages.length === 0 || isStreaming}
              title="Export conversation as Markdown"
              aria-label="Export conversation as Markdown"
            >
              <DownloadIcon className="icon-sm" />
              <span className="hide-mobile">Export</span>
            </button>

            <button
              type="button"
              className={`header-btn ${settingsOpen ? "active" : ""}`}
              onClick={() => setSettingsOpen((prev) => !prev)}
              aria-expanded={settingsOpen}
            >
              <SlidersIcon className="icon-sm" />
              <span className="hide-mobile">Settings</span>
            </button>

            <button
              type="button"
              className="icon-btn"
              onClick={() =>
                setTheme((prev) => (prev === "dark" ? "light" : "dark"))
              }
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              aria-label="Toggle color theme"
            >
              {theme === "dark" ? (
                <SunIcon className="icon-md" />
              ) : (
                <MoonIcon className="icon-md" />
              )}
            </button>
          </div>
        </header>

        <SettingsDrawer
          isOpen={settingsOpen}
          isStreaming={isStreaming}
          models={models}
          selectedModel={selectedModel}
          systemPrompt={systemPrompt}
          options={options}
          onClose={() => setSettingsOpen(false)}
          onSelectModel={setSelectedModel}
          onChangeSystemPrompt={setSystemPrompt}
          onChangeOptions={setOptions}
          onReset={handleResetSettings}
        />

        <div
          className="messages"
          ref={messagesContainerRef}
          onScroll={handleMessagesScroll}
        >
          <div className="messages-inner">
            {isLoading ? (
              <div className="empty-state">
                <p>Loading conversation...</p>
              </div>
            ) : messages.length === 0 ? (
              <div className="empty-state">
                <div className="empty-icon">
                  <SparklesIcon className="icon-lg" />
                </div>
                <h2>How can I help you today?</h2>
                <p>
                  Self-hosted open-weight inference via Ollama with{" "}
                  <code>{selectedModel}</code>. Your data stays inside your ecosystem.
                </p>

                <div className="starter-grid">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      className="starter-card"
                      onClick={() => void submitPrompt(prompt)}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((message, index) => (
                <MessageBubble
                  key={message.id}
                  message={message}
                  isStreamingThis={streamingMessageId === message.id}
                  canRegenerate={index === lastAssistantIndex && !isStreaming}
                  onRegenerate={() => void handleRegenerate()}
                />
              ))
            )}
          </div>
        </div>

        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
            <button
              type="button"
              className="error-dismiss"
              onClick={() => setError("")}
            >
              Dismiss
            </button>
          </div>
        )}

        <footer className="chat-footer">
          <div className="composer-box">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask AirGap AI..."
              rows={1}
              disabled={isStreaming || isLoading}
            />

            <div className="composer-actions">
              <span className="composer-hint">
                Enter to send · Shift+Enter for new line
              </span>
              {isStreaming ? (
                <button
                  type="button"
                  className="stop-btn"
                  onClick={handleCancel}
                  aria-label="Stop generation"
                >
                  <StopIcon className="icon-sm" />
                  <span>Stop</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="send-btn"
                  onClick={() => void submitPrompt()}
                  disabled={!input.trim() || isLoading}
                  aria-label="Send message"
                >
                  <SendIcon className="icon-sm" />
                  <span>Send</span>
                </button>
              )}
            </div>
          </div>
        </footer>
      </section>
    </main>
  );
}

export default App;
