from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..models import Conversation, Message
from ..schemas import (
    ConversationCreate,
    ConversationDetailResponse,
    ConversationRename,
    ConversationResponse,
    DeleteResponse,
    DocumentChunkCitation,
    GenerationStats,
    MessageResponse,
    ToolCallRecord,
)

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


def _parse_stats(stats_json: Optional[str]) -> Optional[GenerationStats]:
    if not stats_json:
        return None
    try:
        return GenerationStats.model_validate(json.loads(stats_json))
    except Exception:
        return None


def _parse_citations(citations_json: Optional[str]) -> Optional[List[DocumentChunkCitation]]:
    if not citations_json:
        return None
    try:
        items = json.loads(citations_json)
        return [DocumentChunkCitation.model_validate(item) for item in items]
    except Exception:
        return None


def _parse_tool_calls(tool_calls_json: Optional[str]) -> Optional[List[ToolCallRecord]]:
    if not tool_calls_json:
        return None
    try:
        items = json.loads(tool_calls_json)
        return [ToolCallRecord.model_validate(item) for item in items]
    except Exception:
        return None


def serialize_message(message: Message) -> MessageResponse:
    """Convert a Message ORM instance into its API response schema."""
    return MessageResponse(
        id=message.id,
        role=message.role,
        content=message.content,
        thinking=message.thinking,
        model=message.model,
        stats=_parse_stats(message.stats_json),
        citations=_parse_citations(message.citations_json),
        tool_calls=_parse_tool_calls(message.tool_calls_json),
        created_at=message.created_at.isoformat(),
    )


def serialize_conversation(conversation: Conversation) -> ConversationResponse:
    """Convert a Conversation ORM instance into its API summary schema."""
    return ConversationResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at.isoformat(),
        updated_at=conversation.updated_at.isoformat(),
    )


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    request: ConversationCreate,
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    """Create a new conversation thread."""
    conversation = Conversation(title=request.title)
    db.add(conversation)
    await db.commit()
    await db.refresh(conversation)
    return serialize_conversation(conversation)


@router.get("", response_model=List[ConversationResponse])
async def list_conversations(
    db: AsyncSession = Depends(get_db),
) -> List[ConversationResponse]:
    """List all conversations ordered by most recently updated."""
    result = await db.execute(
        select(Conversation).order_by(Conversation.updated_at.desc())
    )
    conversations = result.scalars().all()
    return [serialize_conversation(item) for item in conversations]


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
) -> ConversationDetailResponse:
    """Retrieve a single conversation with its ordered message history."""
    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    message_result = await db.execute(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at, Message.id)
    )
    messages = message_result.scalars().all()

    return ConversationDetailResponse(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at.isoformat(),
        updated_at=conversation.updated_at.isoformat(),
        messages=[serialize_message(item) for item in messages],
    )


@router.patch("/{conversation_id}", response_model=ConversationResponse)
async def rename_conversation(
    conversation_id: str,
    request: ConversationRename,
    db: AsyncSession = Depends(get_db),
) -> ConversationResponse:
    """Rename an existing conversation."""
    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    conversation.title = request.title
    conversation.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(conversation)
    return serialize_conversation(conversation)


@router.delete("/{conversation_id}", response_model=DeleteResponse)
async def delete_conversation(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
) -> DeleteResponse:
    """Delete a conversation and cascade-delete its messages."""
    conversation = await db.get(Conversation, conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    await db.delete(conversation)
    await db.commit()
    return DeleteResponse(deleted=True)
