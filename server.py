"""
server.py — FastAPI Backend
============================
Connects the HTML frontend to your RAG pipeline.
Exposes one endpoint: POST /ask

Run with: uvicorn server:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from generator import ask

app = FastAPI()

# Allow the HTML frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    result = ask(request.question)
    return {
        "answer":  result["answer"],
        "sources": result["sources"],
        "tokens":  result["tokens"],
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/")
async def serve_ui():
    return FileResponse("app.html")