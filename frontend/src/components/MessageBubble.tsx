import { useState } from "react";
import type { ChatMessage } from "../api/chat";
import { CheckIcon, CopyIcon, DatabaseIcon, RefreshIcon, WrenchIcon } from "./Icons";
import { MarkdownContent } from "./MarkdownContent";

type MessageBubbleProps = {
  message: ChatMessage;
  isStreamingThis: boolean;
  canRegenerate: boolean;
  onRegenerate: () => void;
};

export function MessageBubble({
  message,
  isStreamingThis,
  canRegenerate,
  onRegenerate,
}: MessageBubbleProps) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    if (!message.content) return;
    try {
      await navigator.clipboard.writeText(message.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable.
    }
  }

  const isUser = message.role === "user";

  return (
    <article className={`message ${message.role}`}>
      <div className="message-meta">
        <span className="message-role">{isUser ? "You" : "Assistant"}</span>
        {message.stats && (
          <span className="message-stats">{message.stats}</span>
        )}
      </div>

      <div className="message-bubble">
        {isUser ? (
          <div className="user-message-text">{message.content}</div>
        ) : (
          <>
            {message.citations && message.citations.length > 0 && (
              <details className="aux-block">
                <summary>
                  <DatabaseIcon className="icon-xs" />
                  <span>
                    Retrieved {message.citations.length} local source
                    {message.citations.length === 1 ? "" : "s"} (
                    {message.citations[0].retrieval_mode})
                  </span>
                </summary>
                <div className="citation-list">
                  {message.citations.map((cite, idx) => (
                    <div key={cite.chunk_id} className="citation-item">
                      <div className="citation-header">
                        <strong>
                          [{idx + 1}] {cite.filename}
                        </strong>
                        <span>
                          chunk #{cite.chunk_index + 1} · score {cite.score}
                        </span>
                      </div>
                      <p className="citation-excerpt">{cite.excerpt}</p>
                    </div>
                  ))}
                </div>
              </details>
            )}

            {message.tool_calls && message.tool_calls.length > 0 && (
              <details className="aux-block" open={isStreamingThis}>
                <summary>
                  <WrenchIcon className="icon-xs" />
                  <span>
                    Executed {message.tool_calls.length} local tool
                    {message.tool_calls.length === 1 ? "" : "s"}
                  </span>
                </summary>
                <div className="tool-trace-list">
                  {message.tool_calls.map((tc) => (
                    <div key={tc.id} className="tool-trace-item">
                      <div className="tool-trace-header">
                        <code>{tc.name}</code>
                        <span className={`status-badge ${tc.status}`}>
                          {tc.status}
                          {tc.duration_ms !== undefined ? ` · ${tc.duration_ms}ms` : ""}
                        </span>
                      </div>
                      {Object.keys(tc.arguments).length > 0 && (
                        <pre className="tool-trace-json">
                          {JSON.stringify(tc.arguments)}
                        </pre>
                      )}
                      {tc.result !== undefined && (
                        <pre className="tool-trace-json result">{tc.result}</pre>
                      )}
                    </div>
                  ))}
                </div>
              </details>
            )}

            <MarkdownContent
              content={message.content}
              thinking={message.thinking}
              isStreaming={isStreamingThis}
            />
          </>
        )}
      </div>

      {!isStreamingThis && message.content && (
        <div className="message-actions">
          <button
            type="button"
            className="msg-action-btn"
            onClick={() => void handleCopy()}
            title="Copy message"
          >
            {copied ? (
              <>
                <CheckIcon className="icon-xs" /> Copied
              </>
            ) : (
              <>
                <CopyIcon className="icon-xs" /> Copy
              </>
            )}
          </button>

          {!isUser && canRegenerate && (
            <button
              type="button"
              className="msg-action-btn"
              onClick={onRegenerate}
              title="Regenerate response"
            >
              <RefreshIcon className="icon-xs" /> Regenerate
            </button>
          )}
        </div>
      )}
    </article>
  );
}
