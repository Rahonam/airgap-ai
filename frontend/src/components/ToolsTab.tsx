import type { ToolDefinitionInfo } from "../api/chat";
import { WrenchIcon } from "./Icons";

type ToolsTabProps = {
  enableTools: boolean;
  availableTools: ToolDefinitionInfo[];
  enabledTools: string[];
  isStreaming: boolean;
  onToggleEnableTools: (enabled: boolean) => void;
  onToggleTool: (name: string) => void;
};

export function ToolsTab({
  enableTools,
  availableTools,
  enabledTools,
  isStreaming,
  onToggleEnableTools,
  onToggleTool,
}: ToolsTabProps) {
  return (
    <div className="sidebar-tab-body">
      <div className="kb-hero-card">
        <div className="kb-hero-top">
          <div className="kb-hero-icon">
            <WrenchIcon className="icon-md" />
          </div>
          <div className="kb-hero-copy">
            <h3>Sandboxed Tool Calling</h3>
            <p>
              Let tool-capable Ollama models invoke deterministic local utilities
              with zero network egress.
            </p>
            <div className="kb-local-badge">
              <span className="kb-local-dot" />
              <span>{enabledTools.length} of {availableTools.length} tools active</span>
            </div>
          </div>
        </div>
      </div>

      <div className="sidebar-section-header">
        <span className="sidebar-section-title">
          <WrenchIcon className="icon-xs" />
          <span>LOCAL TOOLS</span>
        </span>
        <label className="toggle-pill" title="Enable Ollama tool calling loop">
          <input
            type="checkbox"
            checked={enableTools}
            onChange={(event) => onToggleEnableTools(event.target.checked)}
            disabled={isStreaming}
          />
          <span>Tools {enableTools ? "On" : "Off"}</span>
        </label>
      </div>

      {availableTools.length === 0 ? (
        <div className="sidebar-empty">Loading available local tools...</div>
      ) : (
        <div className="tool-list">
          {availableTools.map((tool) => {
            const active = enabledTools.includes(tool.name);
            return (
              <label
                key={tool.name}
                className={`tool-card ${!enableTools ? "dimmed" : ""}`}
              >
                <div className="tool-card-head">
                  <span className="tool-name">{tool.name}</span>
                  <input
                    type="checkbox"
                    checked={active}
                    onChange={() => onToggleTool(tool.name)}
                    disabled={isStreaming || !enableTools}
                  />
                </div>
                <p className="tool-desc">{tool.description}</p>
              </label>
            );
          })}
        </div>
      )}
    </div>
  );
}
