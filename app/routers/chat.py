"""Question-answering endpoint."""

from fastapi import APIRouter, HTTPException, status

from app.core.llm import OllamaError
from app.schemas.chat import ChatRequest, ChatResponse, ErrorResponse
from app.services import chat_service, vector_store

router = APIRouter(tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask a question about the uploaded PDFs",
    responses={
        409: {"model": ErrorResponse, "description": "No PDF has been indexed yet"},
        503: {"model": ErrorResponse, "description": "Ollama unavailable or model missing"},
    },
)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        return chat_service.answer_question(request.question, request.history)
    except vector_store.NoIndexError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    except vector_store.VectorStoreError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc
