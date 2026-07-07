import logging
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from app.core.config import settings
from app.core.retriever import DocumentRetriever
from app.core.cache import SemanticCache

logger = logging.getLogger(__name__)

class RAGChain:
    def __init__(self, callbacks=None):
        self.callbacks = callbacks
        self.retriever = DocumentRetriever(callbacks=callbacks)
        self.llm = ChatGroq(
            model=settings.GROQ_MODEL,
            temperature=settings.TEMPERATURE,
            callbacks=callbacks
        )
        self.cache = SemanticCache(threshold=0.5)
        self.prompt = self._build_prompt()
        self.chain = self._build_chain()

    def _build_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_template("""
Sos un asistente experto. Respondé la pregunta basándote ÚNICAMENTE en el contexto proporcionado.
Si la respuesta no está en el contexto, decí "No encontré información sobre eso en los documentos".

Contexto:
{context}

Pregunta: {question}

Respuesta:""")

    def _format_docs(self, docs) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    def _build_chain(self):
        def retrieve_and_format(question):
            docs = self.retriever.retrieve(question)
            return self._format_docs(docs)

        return (
            {
                "context": RunnableLambda(retrieve_and_format),
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def ask(self, question: str) -> dict:
        try:
            logger.info(f"Question: {question}")

            # 1. Buscar en cache primero
            cached = self.cache.get(question)
            if cached:
                return cached

            # 2. Cache MISS → procesar normalmente
            answer = self.chain.invoke(question, config={"callbacks": self.callbacks})
            
            logger.info(f"Answer generated")

            result = {
                "question": question,
                "answer": answer,
                "status": "success"
            }

            # 3. Guardar en cache
            self.cache.set(question, result)

            return result

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise