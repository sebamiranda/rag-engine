import logging
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from pdfmux import extract_text
from app.core.config import settings

logger = logging.getLogger(__name__)

class DocumentIngestion:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True}
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.vectorstore = self._load_vectorstore()

    def _load_vectorstore(self) -> Chroma:
        return Chroma(
            collection_name=settings.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=settings.VECTORSTORE_PATH
        )

    def ingest_pdf(self, file_path: str) -> dict:
        try:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"Archivo no encontrado: {file_path}")

            logger.info(f"Procesando: {path.name}")

            # 1. Extraer texto
            text = extract_text(str(path), quality="standard")
            if not text.strip():
                logger.info(f"Reintentando con OCR: {path.name}")
                text = extract_text(str(path), quality="high")

            if not text.strip():
                raise ValueError(f"No se pudo extraer texto de: {path.name}")

            # 2. Crear documento
            doc = Document(
                page_content=text,
                metadata={"source": str(path)}
            )

            # 3. Splitear
            chunks = self.splitter.split_documents([doc])
            logger.info(f"Chunks generados: {len(chunks)}")

            # 4. Guardar en ChromaDB
            self.vectorstore.add_documents(chunks)
            logger.info(f"Chunks guardados en ChromaDB")

            return {
                "filename": path.name,
                "chunks": len(chunks),
                "status": "success"
            }

        except Exception as e:
            logger.error(f"Error procesando {file_path}: {e}")
            raise

    def list_documents(self) -> list:
        try:
            collection = self.vectorstore._collection
            results = collection.get()
            sources = set()
            for metadata in results["metadatas"]:
                source = metadata.get("source", "unknown")
                sources.add(Path(source).name)
            return list(sources)
        except Exception as e:
            logger.error(f"Error listando documentos: {e}")
            return []