"""Chat route handler."""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

from app.services.rag_pipeline import RAGPipeline

router = APIRouter()


class ChatRequest(BaseModel):
    query: str


class ChatResponse(BaseModel):
    answer: str
    answers: List[str] = Field(default_factory=list)  # top-N raw RAG results (first is primary)


class RetrievedDoc(BaseModel):
    text: str
    metadata: Dict[str, Any]
    distance: float


class ChatResponseDetailed(BaseModel):
    answer: str
    retrieved: List[RetrievedDoc]
    confidence: float
    llm_used: bool = False


class ClearResponse(BaseModel):
    message: str


# Simple singleton pipeline for demo purposes
pipeline = RAGPipeline()


@router.post("/", response_model=ChatResponse)
async def chat(req: ChatRequest, n: int = Query(5, ge=1, le=20)):
    """Answer a user query using the RAG pipeline.
    
    This endpoint retrieves relevant context from the vector store
    and returns an answer based on the customer support knowledge base.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")

    # Return top-n RAG results (no LLM summarization) via answer_with_context
    result = await pipeline.answer_with_context(req.query, n_results=n)

    # Build list of retrieved texts (use raw retrieved snippets)
    answers = [r['text'] for r in result.get('retrieved', [])]

    # Primary answer: prefer pipeline's answer, otherwise first retrieved
    primary = result.get('answer') or (answers[0] if answers else "")

    return ChatResponse(answer=primary, answers=answers)


@router.post("/clear", response_model=ClearResponse)
async def clear_conversation():
    """Clear the conversation history."""
    pipeline.clear_conversation_history()
    return ClearResponse(message="Conversation history cleared successfully")


@router.post("/detailed", response_model=ChatResponseDetailed)
async def chat_detailed(req: ChatRequest, n: int = Query(4, ge=1, le=20)):
    """Answer with detailed retrieval information for debugging.
    
    Returns the answer plus the top retrieved documents, their metadata,
    and confidence scores. Useful for debugging and understanding retrieval quality.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query is required")

    result = await pipeline.answer_with_context(req.query, n_results=n)
    
    return ChatResponseDetailed(
        answer=result['answer'],
        retrieved=[
            RetrievedDoc(
                text=doc['text'],
                metadata=doc['metadata'],
                distance=doc['distance']
            )
            for doc in result['retrieved']
        ],
        confidence=result['confidence'],
        llm_used=result.get('llm_used', False)
    )
