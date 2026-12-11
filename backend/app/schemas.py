from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import DEFAULT_SYSTEM_PROMPT, get_settings


class ConversationCreate(BaseModel):
    """Payload for creating a new conversation."""

    title: str = Field(default="New conversation", min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title cannot be empty")
        return cleaned


class ConversationRename(BaseModel):
    """Payload for renaming an existing conversation."""

    title: str = Field(min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Conversation title cannot be empty")
        return cleaned


class InferenceOptions(BaseModel):
    """Sampling and context options forwarded to Ollama."""

    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1, le=100)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    num_ctx: int = Field(default=4096, ge=512, le=32768)
    num_predict: int = Field(default=512, ge=1, le=8192)


class BaseChatParams(BaseModel):
    """Shared chat generation parameters."""

    conversation_id: str = Field(min_length=1)
    model: str = Field(default_factory=lambda: get_settings().default_model, min_length=1)
    system_prompt: str = Field(
        default=DEFAULT_SYSTEM_PROMPT,
        max_length=4000,
    )
    options: InferenceOptions = Field(default_factory=InferenceOptions)
    use_rag: bool = False
    rag_top_k: Optional[int] = Field(default=None, ge=1, le=10)
    enable_tools: bool = False
    enabled_tools: Optional[List[str]] = None


class ChatRequest(BaseChatParams):
    """Payload for streaming a chat turn."""

    message: str = Field(min_length=1, max_length=32000)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be blank")
        return cleaned


class RegenerateRequest(BaseChatParams):
    """Payload for regenerating the last assistant response."""


class GenerationStats(BaseModel):
    """Token and timing metadata reported by Ollama at completion."""

    eval_count: Optional[int] = None
    eval_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration: Optional[int] = None
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None


class DocumentChunkCitation(BaseModel):
    """Retrieved local knowledge base snippet attached to an assistant reply."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    score: float
    retrieval_mode: str
    excerpt: str


class ToolCallRecord(BaseModel):
    """Serialized record of a single local tool invocation."""

    id: str
    name: str
    arguments: Dict[str, Any]
    result: str
    duration_ms: float
    status: Literal["ok", "error"] = "ok"


class MessageResponse(BaseModel):
    """Serialized message returned by conversation endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    role: str
    content: str
    thinking: Optional[str] = None
    model: Optional[str] = None
    stats: Optional[GenerationStats] = None
    citations: Optional[List[DocumentChunkCitation]] = None
    tool_calls: Optional[List[ToolCallRecord]] = None
    created_at: str


class ConversationResponse(BaseModel):
    """Serialized conversation summary."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: str
    updated_at: str


class ConversationDetailResponse(ConversationResponse):
    """Serialized conversation including its ordered messages."""

    messages: List[MessageResponse]


class DeleteResponse(BaseModel):
    """Confirmation payload after deleting a resource."""

    deleted: bool


class ModelInfo(BaseModel):
    """Metadata describing an installed Ollama model."""

    name: str
    size: Optional[int] = None
    parameter_size: Optional[str] = None
    quantization: Optional[str] = None


class HealthResponse(BaseModel):
    """Readiness and dependency status payload."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "error"]
    ollama: Literal["ok", "unavailable"]
    default_model: str


class DocumentUploadItem(BaseModel):
    """Single file payload encoded for local knowledge base ingestion."""

    filename: str = Field(min_length=1, max_length=255)
    content_base64: str = Field(min_length=1)


class DocumentUploadRequest(BaseModel):
    """Batch upload request supporting multiple files or folder selections."""

    files: List[DocumentUploadItem] = Field(min_length=1, max_length=50)
    embedding_model: Optional[str] = None


class DocumentResponse(BaseModel):
    """Metadata for an indexed local document."""

    id: str
    filename: str
    file_type: str
    size_bytes: int
    chunk_count: int
    embedding_model: Optional[str] = None
    created_at: str


class DocumentUploadResponse(BaseModel):
    """Result summary after ingesting one or more documents."""

    documents: List[DocumentResponse]
    retrieval_mode: str


class DocumentSearchRequest(BaseModel):
    """Query payload for testing local RAG retrieval."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


class ToolDefinitionInfo(BaseModel):
    """Metadata describing an available local sandboxed tool."""

    name: str
    description: str
    parameters: Dict[str, Any]


class TelemetryEventResponse(BaseModel):
    """Serialized telemetry entry for one inference turn."""

    id: str
    conversation_id: str
    model: str
    status: str
    ttft_ms: Optional[float] = None
    total_duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    tokens_per_second: Optional[float] = None
    rag_enabled: bool
    rag_chunks_used: int
    rag_mode: str
    tools_enabled: bool
    tool_calls_count: int
    error_message: Optional[str] = None
    created_at: str


class ModelTelemetryStats(BaseModel):
    """Per-model aggregated inference metrics."""

    model: str
    requests: int
    avg_tokens_per_second: Optional[float] = None
    avg_ttft_ms: Optional[float] = None
    total_tokens: int


class TelemetrySummaryResponse(BaseModel):
    """Aggregated local inference observability metrics."""

    total_requests: int
    completed_requests: int
    error_requests: int
    cancelled_requests: int
    success_rate: float
    avg_ttft_ms: Optional[float] = None
    avg_tokens_per_second: Optional[float] = None
    total_prompt_tokens: int
    total_completion_tokens: int
    rag_requests: int
    tool_invocations: int
    indexed_documents: int
    indexed_chunks: int
    by_model: List[ModelTelemetryStats]
    recent_events: List[TelemetryEventResponse]
