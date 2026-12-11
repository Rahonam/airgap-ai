import {
  SYSTEM_PROMPT_PRESETS,
  type InferenceOptions,
  type LocalModel,
} from "../api/chat";
import { CloseIcon, RefreshIcon } from "./Icons";

type SettingsDrawerProps = {
  isOpen: boolean;
  isStreaming: boolean;
  models: LocalModel[];
  selectedModel: string;
  systemPrompt: string;
  options: InferenceOptions;
  onClose: () => void;
  onSelectModel: (model: string) => void;
  onChangeSystemPrompt: (prompt: string) => void;
  onChangeOptions: (updater: (prev: InferenceOptions) => InferenceOptions) => void;
  onReset: () => void;
};

function formatModelLabel(model: LocalModel): string {
  const meta = [model.parameter_size, model.quantization].filter(Boolean);
  return meta.length ? `${model.name} (${meta.join(" · ")})` : model.name;
}

export function SettingsDrawer({
  isOpen,
  isStreaming,
  models,
  selectedModel,
  systemPrompt,
  options,
  onClose,
  onSelectModel,
  onChangeSystemPrompt,
  onChangeOptions,
  onReset,
}: SettingsDrawerProps) {
  if (!isOpen) return null;

  return (
    <section className="settings-drawer" aria-label="Model and inference settings">
      <div className="settings-drawer-header">
        <div>
          <h3>Model &amp; Inference Settings</h3>
          <p>Changes apply to your next message and persist locally.</p>
        </div>
        <div className="settings-header-actions">
          <button
            type="button"
            className="secondary-btn"
            onClick={onReset}
            disabled={isStreaming}
          >
            <RefreshIcon className="icon-sm" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close settings"
          >
            <CloseIcon className="icon-md" />
          </button>
        </div>
      </div>

      <div className="settings-grid">
        <label className="setting-field">
          <span className="setting-label">Model</span>
          <select
            value={selectedModel}
            onChange={(event) => onSelectModel(event.target.value)}
            disabled={isStreaming || models.length === 0}
          >
            {models.length === 0 ? (
              <option value={selectedModel}>{selectedModel}</option>
            ) : (
              models.map((model) => (
                <option key={model.name} value={model.name}>
                  {formatModelLabel(model)}
                </option>
              ))
            )}
          </select>
        </label>

        <label className="setting-field">
          <span className="setting-label">
            Context window <strong>{options.num_ctx.toLocaleString()} tokens</strong>
          </span>
          <select
            value={options.num_ctx}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                num_ctx: Number(event.target.value),
              }))
            }
          >
            <option value={2048}>2,048 (2K)</option>
            <option value={4096}>4,096 (4K)</option>
            <option value={8192}>8,192 (8K)</option>
            <option value={16384}>16,384 (16K)</option>
            <option value={32768}>32,768 (32K)</option>
          </select>
        </label>

        <label className="setting-field">
          <span className="setting-label">
            Temperature <strong>{options.temperature.toFixed(1)}</strong>
          </span>
          <input
            type="range"
            min="0"
            max="2"
            step="0.1"
            value={options.temperature}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                temperature: Number(event.target.value),
              }))
            }
          />
        </label>

        <label className="setting-field">
          <span className="setting-label">
            Top P <strong>{options.top_p.toFixed(2)}</strong>
          </span>
          <input
            type="range"
            min="0.1"
            max="1"
            step="0.05"
            value={options.top_p}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                top_p: Number(event.target.value),
              }))
            }
          />
        </label>

        <label className="setting-field">
          <span className="setting-label">
            Top K <strong>{options.top_k}</strong>
          </span>
          <input
            type="range"
            min="1"
            max="100"
            value={options.top_k}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                top_k: Number(event.target.value),
              }))
            }
          />
        </label>

        <label className="setting-field">
          <span className="setting-label">
            Repeat penalty <strong>{options.repeat_penalty.toFixed(1)}</strong>
          </span>
          <input
            type="range"
            min="0.5"
            max="2"
            step="0.1"
            value={options.repeat_penalty}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                repeat_penalty: Number(event.target.value),
              }))
            }
          />
        </label>

        <label className="setting-field">
          <span className="setting-label">Max output tokens</span>
          <select
            value={options.num_predict}
            onChange={(event) =>
              onChangeOptions((prev) => ({
                ...prev,
                num_predict: Number(event.target.value),
              }))
            }
          >
            <option value={128}>128</option>
            <option value={256}>256</option>
            <option value={512}>512</option>
            <option value={1024}>1,024</option>
            <option value={2048}>2,048</option>
            <option value={4096}>4,096</option>
          </select>
        </label>

        <div className="setting-field system-prompt-field">
          <div className="preset-row">
            <span className="setting-label">System prompt</span>
            <div className="preset-chips">
              {SYSTEM_PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  className={`preset-chip ${
                    systemPrompt.trim() === preset.prompt.trim() ? "active" : ""
                  }`}
                  onClick={() => onChangeSystemPrompt(preset.prompt)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
          <textarea
            rows={3}
            value={systemPrompt}
            onChange={(event) => onChangeSystemPrompt(event.target.value)}
            maxLength={4000}
            placeholder="Instructions for how the assistant should behave..."
          />
        </div>
      </div>
    </section>
  );
}
