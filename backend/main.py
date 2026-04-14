from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Request, HTTPException
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
import os
from rag_engine import ingest_document, answer_query

# Setup Rate Limiting
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="RAG API")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class QueryRequest(BaseModel):
    question: str

@app.post("/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a PDF or TXT file to be indexed in the background."""
    if not file.filename.endswith(('.pdf', '.txt')):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")
    
    os.makedirs("temp_uploads", exist_ok=True)
    file_path = f"temp_uploads/{file.filename}"
    
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    
    # Background job for ingestion
    background_tasks.add_task(ingest_document, file_path, file.filename)
    
    return {"message": f"File {file.filename} received and is processing in the background."}

@app.post("/ask")
@limiter.limit("10/minute")
async def ask_question(request: Request, query: QueryRequest):
    """Ask a question based on indexed documents."""
    if not query.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    
    answer = answer_query(query.question)
    return {"answer": answer}