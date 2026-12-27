"""FastAPI backend: POST /api/chat with session memory. Docs at /docs.

Run: uvicorn api:app --reload
"""
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline

app = FastAPI(title="FinBase Customer Support Assistant",
              description="RAG over the six FinBase policy PDFs with citations and abstention.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

rag = RAGPipeline()
SESSIONS: dict[str, list[dict]] = {}   # in-memory conversation history per session


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000, examples=["What is the UPI daily limit?"])
    conversation_id: str | None = None


class Source(BaseModel):
    document: str
    category: str
    section: str
    subsection: str = ""
    page: int
    clauses: str = ""


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    grounded: bool
    sources: list[Source]
    confidence: float
    standalone_question: str
    latency_ms: int


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(rag.chunks)}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    cid = req.conversation_id or str(uuid.uuid4())
    history = SESSIONS.setdefault(cid, [])
    try:
        out = rag.ask(req.question, history)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # LLM / vector store failure
        raise HTTPException(status_code=503, detail=f"Assistant temporarily unavailable: {type(e).__name__}")
    history.append({"question": req.question, "answer": out["answer"]})
    return ChatResponse(conversation_id=cid, **{k: out[k] for k in
                        ("answer", "grounded", "sources", "confidence", "standalone_question", "latency_ms")})


@app.delete("/api/chat/{conversation_id}")
def reset(conversation_id: str):
    SESSIONS.pop(conversation_id, None)
    return {"reset": True}
