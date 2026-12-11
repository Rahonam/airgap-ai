from __future__ import annotations

import base64
import binascii
import json
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..config import get_settings
from ..database import get_db
from ..models import Document, DocumentChunk
from ..schemas import (
    DeleteResponse,
    DocumentChunkCitation,
    DocumentResponse,
    DocumentSearchRequest,
    DocumentUploadRequest,
    DocumentUploadResponse,
)
from ..services.ollama import OllamaClient, get_ollama_client
from ..services.rag import (
    chunk_text,
    extract_text_from_bytes,
    retrieve_relevant_chunks,
)

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024  # 10 MB per file

router = APIRouter(prefix="/api/documents", tags=["documents"])


def serialize_document(doc: Document) -> DocumentResponse:
    """Convert a Document ORM row to its API response schema."""
    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        size_bytes=doc.size_bytes,
        chunk_count=doc.chunk_count,
        embedding_model=doc.embedding_model,
        created_at=doc.created_at.isoformat(),
    )


@router.get("", response_model=List[DocumentResponse])
async def list_documents(db: AsyncSession = Depends(get_db)) -> List[DocumentResponse]:
    """List all indexed documents in the local knowledge base."""
    result = await db.execute(select(Document).order_by(Document.created_at.desc()))
    return [serialize_document(doc) for doc in result.scalars().all()]


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    request: DocumentUploadRequest,
    db: AsyncSession = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> DocumentUploadResponse:
    """Extract, chunk, optionally embed via Ollama, and store local documents."""
    settings = get_settings()
    embedding_model = (request.embedding_model or settings.embedding_model).strip()
    created_docs: List[Document] = []
    retrieval_mode = "lexical"

    for item in request.files:
        try:
            raw_bytes = base64.b64decode(item.content_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid base64 payload for '{item.filename}'",
            ) from exc

        if len(raw_bytes) > MAX_DOCUMENT_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"File '{item.filename}' exceeds 10 MB local ingestion limit",
            )

        try:
            text, file_type = extract_text_from_bytes(item.filename, raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        chunks = chunk_text(
            text,
            chunk_size=settings.rag_chunk_size,
            overlap=settings.rag_chunk_overlap,
        )
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail=f"File '{item.filename}' produced no indexable text chunks",
            )

        embeddings = await ollama_client.embed(embedding_model, chunks)
        used_emb_model = embedding_model if embeddings is not None else None
        if embeddings is not None:
            retrieval_mode = "hybrid"

        doc = Document(
            filename=item.filename,
            file_type=file_type,
            size_bytes=len(raw_bytes),
            chunk_count=len(chunks),
            embedding_model=used_emb_model,
        )
        db.add(doc)
        await db.flush()

        for idx, chunk_content in enumerate(chunks):
            emb_json = (
                json.dumps(embeddings[idx])
                if embeddings is not None and idx < len(embeddings)
                else None
            )
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    content=chunk_content,
                    embedding_json=emb_json,
                )
            )
        created_docs.append(doc)

    await db.commit()
    for doc in created_docs:
        await db.refresh(doc)

    return DocumentUploadResponse(
        documents=[serialize_document(doc) for doc in created_docs],
        retrieval_mode=retrieval_mode,
    )


@router.post("/search", response_model=List[DocumentChunkCitation])
async def search_documents(
    request: DocumentSearchRequest,
    db: AsyncSession = Depends(get_db),
    ollama_client: OllamaClient = Depends(get_ollama_client),
) -> List[DocumentChunkCitation]:
    """Run a direct retrieval query against the local knowledge base."""
    settings = get_settings()
    citations, _ = await retrieve_relevant_chunks(
        db=db,
        ollama_client=ollama_client,
        query=request.query,
        top_k=request.top_k,
        embedding_model=settings.embedding_model,
    )
    return citations


@router.delete("/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> DeleteResponse:
    """Delete an indexed document and its chunks."""
    doc = await db.get(Document, document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    await db.delete(doc)
    await db.commit()
    return DeleteResponse(deleted=True)


@router.delete("", response_model=DeleteResponse)
async def clear_documents(db: AsyncSession = Depends(get_db)) -> DeleteResponse:
    """Remove all documents and chunks from the local knowledge base."""
    await db.execute(delete(DocumentChunk))
    await db.execute(delete(Document))
    await db.commit()
    return DeleteResponse(deleted=True)
