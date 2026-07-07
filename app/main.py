from dotenv import load_dotenv
load_dotenv()


import logging

from langfuse.langchain import CallbackHandler
from app.core.ingestion import DocumentIngestion
from app.core.chain import RAGChain
from app.core.guardrails import Guardrails

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from app.api.routes import router

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# Crear el limiter
limiter = Limiter(key_func=get_remote_address)



# Crear la app
app = FastAPI(
    title="RAG Engine",
    description="API REST para consultas sobre documentos usando RAG",
    version="1.0.0"
)

# Registrar el limiter en la app
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# Registrar los endpoints
app.include_router(router, prefix="/api/v1")

@app.on_event("startup")
async def startup():
    # inicializar
    langfuse_handler = CallbackHandler()
    app.state.rag_chain = RAGChain(callbacks=[langfuse_handler])
    app.state.ingestion = DocumentIngestion()   
    app.state.guardrails = Guardrails() 

@app.get("/")
def root():
    return {"message": "RAG Engine API", "docs": "/docs"}

