import logging
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from app.core.config import settings

logging.basicConfig(level=logging.INFO)
logging.getLogger("langchain_classic.retrievers.multi_query").setLevel(logging.INFO)

logger = logging.getLogger(__name__)

class DocumentRetriever:
    def __init__(self, callbacks=None):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True}
        )
        self.llm = ChatGroq(
            model=settings.GROQ_MODEL,
            temperature=settings.TEMPERATURE,
            callbacks=callbacks 
        )
        self.reranker = CrossEncoder("BAAI/bge-reranker-base")
        self.vectorstore = self._load_vectorstore()
        self.retriever = self._build_retriever()

    def _load_vectorstore(self) -> Chroma:
        return Chroma(
            collection_name=settings.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=settings.VECTORSTORE_PATH
        )

    def _get_all_documents(self) -> list[Document]:
        collection = self.vectorstore._collection
        results = collection.get()
        docs = []
        for content, metadata in zip(results["documents"], results["metadatas"]):
            docs.append(Document(page_content=content, metadata=metadata))
        return docs

    def _build_retriever(self):
        base_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": settings.RETRIEVER_K}
        )
        multi_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=self.llm
        )
        return multi_retriever

    def _rerank(self, query: str, docs: list[Document], top_k: int = 4) -> list[Document]:
        if not docs:
            return docs
        pairs = [[query, doc.page_content] for doc in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:top_k]]

    def retrieve(self, query: str) -> list:
        try:
            logger.info(f"Retrieving docs for: {query}")

            # BM25 con docs actuales
            all_docs = self._get_all_documents()
            if all_docs:
                bm25_retriever = BM25Retriever.from_documents(all_docs)
                bm25_retriever.k = settings.RETRIEVER_K

                ensemble_retriever = EnsembleRetriever(
                    retrievers=[bm25_retriever, self.retriever],
                    weights=[0.4, 0.6]
                )
                candidates = ensemble_retriever.invoke(query)
            else:
                candidates = self.retriever.invoke(query)

            # Reranker
            result = self._rerank(query, candidates, top_k=4)
            logger.info(f"Retrieved {len(candidates)} candidates → reranked to {len(result)}")
            return result

        except Exception as e:
            logger.error(f"Error retrieving: {e}")
            raise