import { useRef, useState } from "react";
import type { IndexedDocument } from "../api/chat";
import {
  BookIcon,
  DatabaseIcon,
  FileIcon,
  FolderIcon,
  TrashIcon,
  UploadIcon,
} from "./Icons";

type DataTabProps = {
  documents: IndexedDocument[];
  useRag: boolean;
  isUploading: boolean;
  isStreaming: boolean;
  onToggleRag: (enabled: boolean) => void;
  onUploadFiles: (files: File[]) => Promise<void>;
  onDeleteDocument: (id: string) => Promise<void>;
  onClearDocuments: () => Promise<void>;
};

const SUPPORTED_EXTS = new Set([
  ".pdf",
  ".docx",
  ".txt",
  ".md",
  ".markdown",
  ".csv",
  ".json",
  ".py",
  ".ts",
  ".tsx",
  ".js",
  ".jsx",
  ".yml",
  ".yaml",
  ".toml",
  ".log",
  ".rst",
]);

function isSupportedFile(file: File): boolean {
  const idx = file.name.lastIndexOf(".");
  if (idx === -1) return false;
  return SUPPORTED_EXTS.has(file.name.slice(idx).toLowerCase());
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function DataTab({
  documents,
  useRag,
  isUploading,
  isStreaming,
  onToggleRag,
  onUploadFiles,
  onDeleteDocument,
  onClearDocuments,
}: DataTabProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const totalChunks = documents.reduce((acc, doc) => acc + doc.chunk_count, 0);

  function handleFileSelection(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    const supported = Array.from(fileList).filter(isSupportedFile);
    if (supported.length > 0) {
      void onUploadFiles(supported);
    }
  }

  return (
    <div className="sidebar-tab-body">
      <div className="kb-hero-card">
        <div className="kb-hero-top">
          <div className="kb-hero-icon">
            <BookIcon className="icon-md" />
          </div>
          <div className="kb-hero-copy">
            <h3>Local Knowledge Base</h3>
            <p>Chat with your documents privately.</p>
            <div className="kb-format-chips">
              <span>PDF</span>
              <span>DOCX</span>
              <span>TXT</span>
              <span>MD</span>
            </div>
            <div className="kb-local-badge">
              <span className="kb-local-dot" />
              <span>100% Local Processing</span>
            </div>
          </div>
        </div>
      </div>

      <div className="sidebar-section-header">
        <span className="sidebar-section-title">
          <DatabaseIcon className="icon-xs" />
          <span>DOCUMENTS ({documents.length})</span>
        </span>
        <label className="toggle-pill" title="Ground chat replies in indexed documents">
          <input
            type="checkbox"
            checked={useRag}
            onChange={(event) => onToggleRag(event.target.checked)}
            disabled={isStreaming}
          />
          <span>RAG {useRag ? "On" : "Off"}</span>
        </label>
      </div>

      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".pdf,.docx,.txt,.md,.markdown,.csv,.json,.py,.ts,.tsx,.js,.jsx,.yml,.yaml,.toml,.log,.rst"
        className="sr-only"
        onChange={(event) => {
          handleFileSelection(event.target.files);
          event.target.value = "";
        }}
      />

      <input
        ref={folderInputRef}
        type="file"
        multiple
        className="sr-only"
        {...({ webkitdirectory: "", directory: "" } as Record<string, string>)}
        onChange={(event) => {
          handleFileSelection(event.target.files);
          event.target.value = "";
        }}
      />

      <div
        className={`kb-upload-grid ${isDragging ? "dragging" : ""}`}
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setIsDragging(false);
          handleFileSelection(event.dataTransfer.files);
        }}
      >
        <button
          type="button"
          className="kb-drop-card"
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading || isStreaming}
        >
          <UploadIcon className="icon-md" />
          <span>{isUploading ? "Indexing..." : "Select Files"}</span>
        </button>

        <button
          type="button"
          className="kb-drop-card"
          onClick={() => folderInputRef.current?.click()}
          disabled={isUploading || isStreaming}
        >
          <FolderIcon className="icon-md" />
          <span>{isUploading ? "Indexing..." : "Select Folder"}</span>
        </button>
      </div>

      {documents.length === 0 ? (
        <div className="sidebar-empty">
          No documents indexed yet. Upload files or a folder to enable local RAG.
        </div>
      ) : (
        <>
          <div className="kb-summary-bar">
            <span>
              {documents.length} file{documents.length === 1 ? "" : "s"} ·{" "}
              {totalChunks} chunk{totalChunks === 1 ? "" : "s"}
            </span>
            <button
              type="button"
              className="text-danger-btn"
              onClick={() => void onClearDocuments()}
              disabled={isUploading || isStreaming}
            >
              Clear all
            </button>
          </div>

          <div className="kb-doc-list">
            {documents.map((doc) => (
              <div key={doc.id} className="kb-doc-item">
                <FileIcon className="icon-sm kb-doc-icon" />
                <div className="kb-doc-info">
                  <div className="kb-doc-name" title={doc.filename}>
                    {doc.filename}
                  </div>
                  <div className="kb-doc-meta">
                    <span>{doc.file_type.toUpperCase()}</span>
                    <span>·</span>
                    <span>{doc.chunk_count} chunks</span>
                    <span>·</span>
                    <span>{formatBytes(doc.size_bytes)}</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="icon-btn danger"
                  onClick={() => void onDeleteDocument(doc.id)}
                  disabled={isUploading || isStreaming}
                  title={`Remove ${doc.filename}`}
                  aria-label={`Remove ${doc.filename}`}
                >
                  <TrashIcon className="icon-sm" />
                </button>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
