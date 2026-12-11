import type { TelemetrySummary } from "../api/chat";
import { ActivityIcon, RefreshIcon } from "./Icons";

type TelemetryTabProps = {
  telemetry: TelemetrySummary | null;
  onRefresh: () => Promise<void>;
  onClear: () => Promise<void>;
};

export function TelemetryTab({
  telemetry,
  onRefresh,
  onClear,
}: TelemetryTabProps) {
  const totalTokens =
    (telemetry?.total_prompt_tokens ?? 0) +
    (telemetry?.total_completion_tokens ?? 0);

  return (
    <div className="sidebar-tab-body">
      <div className="sidebar-section-header">
        <span className="sidebar-section-title">
          <ActivityIcon className="icon-xs" />
          <span>LOCAL TELEMETRY</span>
        </span>
        <div className="telemetry-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={() => void onRefresh()}
            title="Refresh telemetry"
            aria-label="Refresh telemetry"
          >
            <RefreshIcon className="icon-sm" />
          </button>
          {telemetry && telemetry.total_requests > 0 && (
            <button
              type="button"
              className="text-danger-btn"
              onClick={() => void onClear()}
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {!telemetry ? (
        <div className="sidebar-empty">Loading local metrics...</div>
      ) : (
        <>
          <div className="telemetry-kpi-grid">
            <div className="telemetry-kpi">
              <span className="kpi-label">Avg Throughput</span>
              <strong className="kpi-value">
                {telemetry.avg_tokens_per_second !== null
                  ? `${telemetry.avg_tokens_per_second} tok/s`
                  : "—"}
              </strong>
            </div>
            <div className="telemetry-kpi">
              <span className="kpi-label">Avg TTFT</span>
              <strong className="kpi-value">
                {telemetry.avg_ttft_ms !== null
                  ? `${telemetry.avg_ttft_ms} ms`
                  : "—"}
              </strong>
            </div>
            <div className="telemetry-kpi">
              <span className="kpi-label">Success Rate</span>
              <strong className="kpi-value">{telemetry.success_rate}%</strong>
            </div>
            <div className="telemetry-kpi">
              <span className="kpi-label">Total Tokens</span>
              <strong className="kpi-value">{totalTokens.toLocaleString()}</strong>
            </div>
          </div>

          <div className="telemetry-pills">
            <span>{telemetry.total_requests} runs</span>
            <span>{telemetry.rag_requests} RAG</span>
            <span>{telemetry.tool_invocations} tool calls</span>
            <span>{telemetry.indexed_chunks} chunks</span>
          </div>

          {telemetry.by_model.length > 0 && (
            <div className="telemetry-block">
              <h4>By Model</h4>
              <div className="telemetry-model-list">
                {telemetry.by_model.map((item) => (
                  <div key={item.model} className="telemetry-model-row">
                    <span className="telemetry-model-name" title={item.model}>
                      {item.model}
                    </span>
                    <span className="telemetry-model-meta">
                      {item.requests}x ·{" "}
                      {item.avg_tokens_per_second !== null
                        ? `${item.avg_tokens_per_second} t/s`
                        : "—"}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="telemetry-block">
            <h4>Recent Inference Runs</h4>
            {telemetry.recent_events.length === 0 ? (
              <div className="sidebar-empty">
                Send a message to record local latency and token telemetry.
              </div>
            ) : (
              <div className="telemetry-feed">
                {telemetry.recent_events.slice(0, 10).map((evt) => (
                  <div key={evt.id} className="telemetry-event">
                    <div className="telemetry-event-top">
                      <span className="telemetry-event-model" title={evt.model}>
                        {evt.model}
                      </span>
                      <span className={`status-badge ${evt.status}`}>
                        {evt.status}
                      </span>
                    </div>
                    <div className="telemetry-event-meta">
                      <span>{evt.total_duration_ms} ms</span>
                      {evt.tokens_per_second !== null && (
                        <span>{evt.tokens_per_second} t/s</span>
                      )}
                      {evt.rag_chunks_used > 0 && (
                        <span>RAG:{evt.rag_chunks_used}</span>
                      )}
                      {evt.tool_calls_count > 0 && (
                        <span>Tools:{evt.tool_calls_count}</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
