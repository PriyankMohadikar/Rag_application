"""Pydantic request/response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000,
                          examples=["How many days of earned leave does an employee get?"])
    history: list[ChatMessage] = Field(
        default_factory=list,
        description="Previous turns, oldest first. Only the most recent turns are used.",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Citation(BaseModel):
    source_name: str
    page: int = Field(..., description="1-based page; always 1 for DOCX/TXT/MD files")
    file_type: str = "pdf"
    chunk_id: str
    score: float = Field(..., description="FAISS L2 distance (lower = more similar)")
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    status: Literal["answered", "insufficient_context", "clarification_needed"]
    standalone_question: str = Field(
        ..., description="The question used for retrieval after resolving follow-ups"
    )
    citations: list[Citation] = Field(default_factory=list)


class UploadResponse(BaseModel):
    message: str
    document_name: str
    doc_id: str
    file_type: str
    total_pages: int
    pages_with_text: int
    skipped_pages: list[int]
    indexed_chunks: int
    total_vectors_in_index: int


class DocumentInfo(BaseModel):
    doc_id: str
    source_name: str
    file_type: str
    total_pages: int
    chunks: int
    ingested_at: str


class ErrorResponse(BaseModel):
    detail: str
