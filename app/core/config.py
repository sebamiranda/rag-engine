from pydantic_settings import BaseSettings
from pathlib import Path

# Rutas base del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    # LLM
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.1-8b-instant"
    TEMPERATURE: float = 0.0

    # Embeddings
   # EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"


    # Vector store
    VECTORSTORE_PATH: str = str(BASE_DIR / "vectorstore")
    COLLECTION_NAME: str = "rag_engine"

    # Retrieval
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    #RETRIEVER_K: int = 3
    RETRIEVER_K: int = 15


    # Documentos
    DOCUMENTS_PATH: str = str(BASE_DIR / "data" / "documents")

    # API Security
    API_KEY: str

    # Observabilidad
    LANGFUSE_PUBLIC_KEY: str
    LANGFUSE_SECRET_KEY: str
    LANGFUSE_BASE_URL: str = "https://cloud.langfuse.com"

    class Config:
        env_file = ".env"

settings = Settings()