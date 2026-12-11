import { useState } from "react";
import type {
  Conversation,
  IndexedDocument,
  TelemetrySummary,
  ToolDefinitionInfo,
} from "../api/chat";
import { DataTab } from "./DataTab";
import {
  ActivityIcon,
  ChatIcon,
  CheckIcon,
  CloseIcon,
  DatabaseIcon,
  EditIcon,
  PlusIcon,
  SearchIcon,
  SparklesIcon,
  TrashIcon,
  WrenchIcon,
} from "./Icons";
import { TelemetryTab } from "./TelemetryTab";
import { ToolsTab } from "./ToolsTab";

export type SidebarTab = "chats" | "data" | "tools" | "telemetry";

type SidebarProps = {
  activeTab: SidebarTab;
  onChangeTab: (tab: SidebarTab) => void;
  conversations: Conversation[];
  activeId: string | null;
  isStreaming: boolean;
  isOpenMobile: boolean;
  onCloseMobile: () => void;
  onNewConversation: () => void;
  onSelectConversation: (id: string) => void;
  onRenameConversation: (id: string, title: string) => Promise<void>;
  onDeleteConversation: (id: string) => Promise<void>;
  documents: IndexedDocument[];
  useRag: boolean;
  isUploadingDocs: boolean;
  onToggleRag: (enabled: boolean) => void;
  onUploadDocuments: (files: File[]) => Promise<void>;
  onDeleteDocument: (id: string) => Promise<void>;
  onClearDocuments: () => Promise<void>;
  enableTools: boolean;
  availableTools: ToolDefinitionInfo[];
  enabledTools: string[];
  onToggleEnableTools: (enabled: boolean) => void;
  onToggleTool: (name: string) => void;
  telemetry: TelemetrySummary | null;
  onRefreshTelemetry: () => Promise<void>;
  onClearTelemetry: () => Promise<void>;
};

export function Sidebar({
  activeTab,
  onChangeTab,
  conversations,
  activeId,
  isStreaming,
  isOpenMobile,
  onCloseMobile,
  onNewConversation,
  onSelectConversation,
  onRenameConversation,
  onDeleteConversation,
  documents,
  useRag,
  isUploadingDocs,
  onToggleRag,
  onUploadDocuments,
  onDeleteDocument,
  onClearDocuments,
  enableTools,
  availableTools,
  enabledTools,
  onToggleEnableTools,
  onToggleTool,
  telemetry,
  onRefreshTelemetry,
  onClearTelemetry,
}: SidebarProps) {
  const [search, setSearch] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const filtered = conversations.filter((conv) =>
    conv.title.toLowerCase().includes(search.trim().toLowerCase())
  );

  function startRename(conv: Conversation) {
    setConfirmDeleteId(null);
    setEditingId(conv.id);
    setDraftTitle(conv.title);
  }

  async function commitRename(id: string) {
    const trimmed = draftTitle.trim();
    setEditingId(null);
    if (!trimmed) return;
    await onRenameConversation(id, trimmed);
  }

  async function commitDelete(id: string) {
    setConfirmDeleteId(null);
    await onDeleteConversation(id);
  }

  return (
    <>
      {isOpenMobile && (
        <div
          className="sidebar-backdrop"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${isOpenMobile ? "open" : ""}`}>
        <div className="sidebar-top">
          <div className="brand-row">
            <div className="brand-badge">
              <SparklesIcon className="icon-md" />
              <span>AirGap AI</span>
            </div>
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={onCloseMobile}
              aria-label="Close sidebar"
            >
              <CloseIcon className="icon-md" />
            </button>
          </div>

          <nav className="sidebar-tabs" role="tablist" aria-label="Workspace panels">
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "chats"}
              className={`sidebar-tab ${activeTab === "chats" ? "active" : ""}`}
              onClick={() => onChangeTab("chats")}
            >
              <ChatIcon className="icon-xs" />
              <span>Chats</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "data"}
              className={`sidebar-tab ${activeTab === "data" ? "active" : ""}`}
              onClick={() => onChangeTab("data")}
            >
              <DatabaseIcon className="icon-xs" />
              <span>Data</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "tools"}
              className={`sidebar-tab ${activeTab === "tools" ? "active" : ""}`}
              onClick={() => onChangeTab("tools")}
            >
              <WrenchIcon className="icon-xs" />
              <span>Tools</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "telemetry"}
              className={`sidebar-tab ${activeTab === "telemetry" ? "active" : ""}`}
              onClick={() => {
                onChangeTab("telemetry");
                void onRefreshTelemetry();
              }}
            >
              <ActivityIcon className="icon-xs" />
              <span>Telemetry</span>
            </button>
          </nav>
        </div>

        {activeTab === "chats" && (
          <>
            <div className="sidebar-header">
              <button
                type="button"
                className="new-chat-btn"
                onClick={() => {
                  onNewConversation();
                  onCloseMobile();
                }}
                disabled={isStreaming}
              >
                <PlusIcon className="icon-sm" />
                <span>New chat</span>
              </button>

              {conversations.length > 3 && (
                <div className="sidebar-search">
                  <SearchIcon className="icon-sm" />
                  <input
                    type="search"
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder="Search chats..."
                    aria-label="Search conversations"
                  />
                </div>
              )}
            </div>

            <div className="conversation-list">
              {filtered.length === 0 ? (
                <div className="sidebar-empty">
                  {conversations.length === 0
                    ? "No conversations yet."
                    : "No matching chats."}
                </div>
              ) : (
                filtered.map((conversation) => {
                  const isEditing = editingId === conversation.id;
                  const isConfirmingDelete = confirmDeleteId === conversation.id;

                  return (
                    <div
                      key={conversation.id}
                      className={`conversation-item ${
                        activeId === conversation.id ? "active" : ""
                      }`}
                    >
                      {isEditing ? (
                        <form
                          className="rename-form"
                          onSubmit={(event) => {
                            event.preventDefault();
                            void commitRename(conversation.id);
                          }}
                        >
                          <input
                            autoFocus
                            value={draftTitle}
                            onChange={(event) => setDraftTitle(event.target.value)}
                            onKeyDown={(event) => {
                              if (event.key === "Escape") {
                                setEditingId(null);
                              }
                            }}
                            maxLength={200}
                            aria-label="Conversation title"
                          />
                          <button
                            type="submit"
                            className="icon-btn"
                            title="Save title"
                            aria-label="Save title"
                          >
                            <CheckIcon className="icon-sm" />
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            onClick={() => setEditingId(null)}
                            title="Cancel rename"
                            aria-label="Cancel rename"
                          >
                            <CloseIcon className="icon-sm" />
                          </button>
                        </form>
                      ) : (
                        <>
                          <button
                            type="button"
                            className="conversation-select"
                            onClick={() => {
                              if (!isStreaming) {
                                onSelectConversation(conversation.id);
                                onCloseMobile();
                              }
                            }}
                            disabled={isStreaming}
                            title={conversation.title}
                          >
                            {conversation.title}
                          </button>

                          <div className="conversation-actions">
                            {isConfirmingDelete ? (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn danger"
                                  title="Confirm delete"
                                  aria-label="Confirm delete"
                                  onClick={() => void commitDelete(conversation.id)}
                                  disabled={isStreaming}
                                >
                                  <CheckIcon className="icon-sm" />
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn"
                                  title="Cancel delete"
                                  aria-label="Cancel delete"
                                  onClick={() => setConfirmDeleteId(null)}
                                >
                                  <CloseIcon className="icon-sm" />
                                </button>
                              </>
                            ) : (
                              <>
                                <button
                                  type="button"
                                  className="icon-btn"
                                  title="Rename"
                                  aria-label={`Rename ${conversation.title}`}
                                  onClick={() => startRename(conversation)}
                                  disabled={isStreaming}
                                >
                                  <EditIcon className="icon-sm" />
                                </button>
                                <button
                                  type="button"
                                  className="icon-btn danger"
                                  title="Delete"
                                  aria-label={`Delete ${conversation.title}`}
                                  onClick={() => {
                                    setEditingId(null);
                                    setConfirmDeleteId(conversation.id);
                                  }}
                                  disabled={isStreaming}
                                >
                                  <TrashIcon className="icon-sm" />
                                </button>
                              </>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </>
        )}

        {activeTab === "data" && (
          <DataTab
            documents={documents}
            useRag={useRag}
            isUploading={isUploadingDocs}
            isStreaming={isStreaming}
            onToggleRag={onToggleRag}
            onUploadFiles={onUploadDocuments}
            onDeleteDocument={onDeleteDocument}
            onClearDocuments={onClearDocuments}
          />
        )}

        {activeTab === "tools" && (
          <ToolsTab
            enableTools={enableTools}
            availableTools={availableTools}
            enabledTools={enabledTools}
            isStreaming={isStreaming}
            onToggleEnableTools={onToggleEnableTools}
            onToggleTool={onToggleTool}
          />
        )}

        {activeTab === "telemetry" && (
          <TelemetryTab
            telemetry={telemetry}
            onRefresh={onRefreshTelemetry}
            onClear={onClearTelemetry}
          />
        )}
      </aside>
    </>
  );
}
