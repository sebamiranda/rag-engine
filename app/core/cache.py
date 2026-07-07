import logging
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from app.core.config import settings

logger = logging.getLogger(__name__)

class SemanticCache:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True}
        )
        # Colección separada para el cache
        self.vectorstore = Chroma(
            collection_name="semantic_cache",
            embedding_function=self.embeddings,
            persist_directory=settings.VECTORSTORE_PATH
        )

    def get(self, query: str) -> dict | None:
        """Busca en cache una query similar. Devuelve la respuesta o None."""
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=1)
            if not results:
                logger.info(f"Cache MISS: {query[:50]}")
                return None

            doc, score = results[0]
            # Con vectores normalizados L2 está entre 0 y 2
            # score pequeño = más similar
            if score <= self.threshold:
                logger.info(f"Cache HIT (L2: {score:.3f}): {query[:50]}")
                return {
                    "question": query,
                    "answer": doc.metadata["answer"],
                    "status": "success (cached)"
                }

            logger.info(f"Cache MISS (L2: {score:.3f}): {query[:50]}")
            return None

        except Exception as e:
            logger.error(f"Error en cache get: {e}")
            return None

    def set(self, query: str, response: dict) -> None:
        """Guarda una query y su respuesta en cache."""
        try:
            doc = Document(
                page_content=query,
                metadata={"answer": response["answer"]}
            )
            self.vectorstore.add_documents([doc])
            logger.info(f"Cache SET: {query[:50]}")
        except Exception as e:
            logger.error(f"Error en cache set: {e}")

    def clear(self) -> None:
        """Limpia el cache — llamar cuando se indexa un documento nuevo."""
        try:
            self.vectorstore.delete_collection()
            self.vectorstore = Chroma(
                collection_name="semantic_cache",
                embedding_function=self.embeddings,
                persist_directory=settings.VECTORSTORE_PATH
            )
            logger.info("Cache cleared")
        except Exception as e:
            logger.error(f"Error limpiando cache: {e}")

    def stats(self) -> dict:
        """Estadísticas del cache."""
        try:
            count = self.vectorstore._collection.count()
            return {
                "entries": count,
                "threshold": self.threshold
            }
        except Exception as e:
            return {"entries": 0, "threshold": self.threshold}