import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Request
from pydantic import BaseModel

from app.core.config import settings
import shutil
from pathlib import Path

from app.core.security import verify_api_key

from slowapi import Limiter
from slowapi.util import get_remote_address



logger = logging.getLogger(__name__)

router = APIRouter()

limiter = Limiter(key_func=get_remote_address)

""" # Instancias globales
ingestion = DocumentIngestion()
rag_chain = RAGChain() """

# --- Models ---
class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    question: str
    answer: str
    status: str

# --- Endpoints ---
@router.get("/health")
def health_check(request: Request, api_key: str = Depends(verify_api_key)):
    return {
            "status": "ok", 
            "model": settings.GROQ_MODEL,
            "cache": request.app.state.rag_chain.cache.stats()
           }



@router.post("/documents/upload")
@limiter.limit("5/minute")
async def upload_document(request: Request, file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")
    
    try:
        # Guardar el archivo
        file_path = Path(settings.DOCUMENTS_PATH) / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Indexar el PDF
        result = request.app.state.ingestion.ingest_pdf(str(file_path))

        # Limpiar cache — nuevo documento puede cambiar las respuestas
        request.app.state.rag_chain.cache.clear()

        return result

    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
@limiter.limit("30/minute")
def list_documents( request: Request, api_key: str = Depends(verify_api_key)):
    try:
        documents = request.app.state.ingestion.list_documents()
        return {"documents": documents, "total": len(documents)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.post("/chat", response_model=QuestionResponse)
@limiter.limit("10/minute")
def chat(request: Request, request_body: QuestionRequest, api_key: str = Depends(verify_api_key)):
    try:
        request.app.state.guardrails.activate_guardrails(request_body.question)
        result = request.app.state.rag_chain.ask(request_body.question)
        return result
    except Exception as e:
        logger.error(f"Error in chat: {e}")
        raise HTTPException(status_code=500, detail=str(e))