""" Small local RAG assistant.
 
Usage:
    first run `python scripts/ingest.py` to add PDFs to the knowledge base
    python scripts/rag.py        # interactive question answering
    python scripts/rag.py eval   # RAG answers evaluation questions, saves results.json and produces judge scores
""" 

from pathlib import Path
import chromadb
import sys
import textwrap

from llm import chat, embed

DATABASE_DIR = Path("chroma_db")
COLLECTION_NAME = "my_documents"
EVAL_DATA = "Hamlet_eval.json"
RESULTS = "results.json"

LLM_MODEL = "hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"
LLM_OPTIONS = {"num_ctx": 8192, "temperature": 0}

TOP_K = 4

# RERANK_MODEL= "cross-encoder/ms-marco-MiniLM-L-6-v2"

client = chromadb.PersistentClient(str(DATABASE_DIR))

try:
    collection = client.get_collection(name=COLLECTION_NAME)
except Exception:
    sys.exit("No knowledge base found. Run scripts/ingest.py first.")

def retrieve(question: str, top_k: int = TOP_K):
    """Return the most relevant chunks, their metadata and distances."""
    query_embedding = embed([question])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    return results["documents"][0], results["metadatas"][0], results["distances"][0]

def generate(question: str, documents: list[str], metadatas: list[dict]) -> str:
    """Answer the question using only the retrieved context."""
    context = "\n\n".join(
        f"Source: {metadata['source']}\n{text}"
        for text, metadata in zip(documents, metadatas)
    )
 
    prompt = textwrap.dedent(f"""\
        You are a helpful local document assistant.
 
        Answer using ONLY the supplied context.
        If the answer is not present, say you don't know.
 
        CONTEXT:
        {context}
 
        QUESTION:
        {question}
        """)
 
    return chat(LLM_MODEL, prompt, options=LLM_OPTIONS)


def chat_with_model(question: str, test: bool = False) -> str:
    documents, metadatas, distances = retrieve(question)
    answer = generate(question, documents, metadatas)
 
    if not test:
        print("\nANSWER:")
        print(answer)
 
        print("\nSOURCES:")
        for metadata, distance in zip(metadatas, distances):
            print(
                f"- {metadata['source']} "
                f"| Page {metadata['page']} "
                f"| Distance: {distance:.4f}"
            )
 
    return answer

def eval_run() -> None: 
    import json
    
    with open(EVAL_DATA, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []

    print(f"Running evaluation on {EVAL_DATA} dataset.")

    for entry in data:
        if entry["category"] != "factual":
            continue

        question = entry["question"]
        model_answer = chat_with_model(question, test=True)
        gold_answer = entry["answer"]

        results.append({
            "question": question,
            "model_answer": model_answer,
            "gold_answer": gold_answer
        })

        with open(RESULTS, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)
            
    print("Done with evaluation. Check results.json for output.")
      
def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
            eval_run()
            return
    
    print("Local RAG assistant started.")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYour question: ")

        if question.lower() == "exit":
            break

        chat_with_model(question)
        
if __name__ == "__main__":
    main()