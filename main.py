import os
import asyncio
from contextlib import asynccontextmanager
from typing import Dict

from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv

from data_loader import build_chroma_collection
from orchestrator import mentor_orchestrator
from file_parser import parse_uploaded_file


load_dotenv()


# Tracks whether the vector store has been initialized.
_VECTOR_STORE_READY = False
_VECTOR_STORE_ERROR: str | None = None


async def _init_vector_store_background():
    global _VECTOR_STORE_READY, _VECTOR_STORE_ERROR
    try:
        reset = (os.getenv("BUILD_CHROMA_RESET") or "false").lower() == "true"
        await asyncio.to_thread(build_chroma_collection, None, None, reset)
        _VECTOR_STORE_READY = True
    except Exception as e:
        _VECTOR_STORE_ERROR = str(e)
        _VECTOR_STORE_READY = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Kick off initialization in the background so the API can start immediately.
    asyncio.create_task(_init_vector_store_background())
    yield

app = FastAPI(
    title="Startup Mentor AI",
    description="RAG-based startup mentor chatbot over startup knowledge base.",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow local frontend dev (e.g. Vite on 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatResponse(BaseModel):
    answer: str


@app.get("/health")
def health() -> Dict[str, str | bool | None]:
    return {
        "ok": True,
        "vector_store_ready": _VECTOR_STORE_READY,
        "vector_store_error": _VECTOR_STORE_ERROR,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(
    question: str = Form(...),
    session_id: Optional[str] = Form("default_session"),
    file: Optional[UploadFile] = File(None)
) -> ChatResponse:
    """Multi-agent chat endpoint that returns structured startup mentoring advice."""
    file_data = await parse_uploaded_file(file) if file else None
    
    answer = mentor_orchestrator.process_query(session_id, question, file_data)
    return ChatResponse(answer=answer)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
