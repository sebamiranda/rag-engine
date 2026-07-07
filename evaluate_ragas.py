from dotenv import load_dotenv
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from app.core.chain import RAGChain
from app.core.retriever import DocumentRetriever

load_dotenv()

""" eval_data = [
    {
        "question": "¿Cuál es el objeto social de la asociación?",
        "ground_truth": "La asociación tiene por objeto la promoción, participación, fomento y práctica del montanismo en todas sus formas y modalidades en la provincia de Jujuy."
    },
    {
        "question": "¿Cuáles son los requisitos para ser socio activo?",
        "ground_truth": "Los socios activos son los mayores de 18 años de edad que participaron en la constitución de la entidad y las personas con iguales condiciones que sean aceptadas por la Comisión Directiva."
    },
    {
        "question": "¿Cuándo se constituyó la asociación?",
        "ground_truth": "La asociación se constituyó el día 6 del mes de mayo del año 2014."
    },
    {
    "question": "¿Cuáles son los derechos y obligaciones del socio activo según el artículo 6?",
    "ground_truth": "Los socios activos tienen los siguientes derechos: votar en asambleas, ser elegidos para cargos, gozar de los beneficios de la entidad. Y obligaciones: abonar puntualmente las contribuciones ordinarias y extraordinarias."
    }
] """


eval_data = [
    {
        "question": "¿A qué hora es el horario de encuentro del turno mañana?",
        "ground_truth": "El horario de encuentro del turno mañana es a las 8:20 am con puntualidad, 10 minutos de tolerancia, y salen a las 8:30 en grupo."
    },
    {
        "question": "¿Cuál es el punto de encuentro?",
        "ground_truth": "El punto de encuentro es el Parque San Martín - Cristo."
    },
    {
        "question": "¿Qué debe contener el botiquín de primeros auxilios?",
        "ground_truth": "El botiquín debe contener apósitos, venda, medicamentos de consumo diario, pinza de depilar, tijerita chica, analgésico (diclofenac) y paracetamol o ibuprofeno."
    },
    {
        "question": "¿Quién es el encargado de logística?",
        "ground_truth": "La encargada de logística es Melina Sánchez."
    },
]

def run_evaluation():
    retriever = DocumentRetriever()
    rag_chain = RAGChain()

    samples = []

    docs = retriever._get_all_documents()
    print("\n=== CHUNKS EN CHROMADB ===")
    for i, doc in enumerate(docs):
        if "6" in doc.page_content[:50] or "articu" in doc.page_content[:50].lower():
            print(f"\nChunk {i}: {doc.page_content[:200]}")

    for item in eval_data:
        question = item["question"]
        result = rag_chain.ask(question)
        docs = retriever.retrieve(question)
        contexts = [doc.page_content for doc in docs]

        print(f"\nQ: {question}")
        print(f"A: {result['answer'][:150]}...")

        print(f"Ground truth: {item['ground_truth']}")

        print(f"\nContextos recuperados:")
        for i, ctx in enumerate(contexts):
            print(f"  {i+1}. {ctx[:100]}...")

        sample = SingleTurnSample(
            user_input=question,
            response=result["answer"],
            retrieved_contexts=contexts,
            reference=item["ground_truth"]
        )
        samples.append(sample)

    dataset = EvaluationDataset(samples=samples)

    # Configurar LLM y embeddings para ragas
    llm = LangchainLLMWrapper(ChatGroq(model="llama-3.1-8b-instant", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2"))

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    print("\n\nEvaluando con RAGAS...")
    results = evaluate(dataset=dataset, metrics=metrics)

    print("\n=== RESULTADOS RAGAS ===")
    print(results)

if __name__ == "__main__":
    run_evaluation()