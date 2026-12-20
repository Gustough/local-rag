""" Small local RAG assistant.
 
Usage:
    first run `python scripts/ingest.py` to add PDFs to the knowledge base
    python scripts/rag.py        # interactive question answering
    python scripts/rag.py eval   # RAG answers evaluation questions, saves results.json and produces judge scores
""" 

import chromadb
import sys
import textwrap
from sentence_transformers import CrossEncoder

from llm import chat, embed
from config import DATABASE_DIR, COLLECTION_NAME, EVAL_DATA, RESULTS, LLM_MODEL, LLM_OPTIONS, TOP_K, FETCH_K, SHOW_CHUNKS, RERANK_MODEL_DIR, RERANK

client = chromadb.PersistentClient(str(DATABASE_DIR))

if RERANK and not RERANK_MODEL_DIR.exists():
    sys.exit("Reranker not found. Run: python scripts/download_models.py")

reranker = CrossEncoder(str(RERANK_MODEL_DIR)) if RERANK else None

try:
    collection = client.get_collection(name=COLLECTION_NAME)
except Exception:
    sys.exit("No knowledge base found. Run scripts/ingest.py first.")

def retrieve(question: str, top_k: int = TOP_K):
    fetch_k = FETCH_K if RERANK else top_k
    query_embedding = embed([question])[0]
    results = collection.query(query_embeddings=[query_embedding], n_results=fetch_k)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    if RERANK:
        scores = reranker.predict([(question, d) for d in docs])
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
        docs = [docs[i] for i in order]
        metas = [metas[i] for i in order]
        dists = [dists[i] for i in order]

    return docs, metas, dists

def generate(question: str, documents: list[str], metadatas: list[dict]) -> str:
    
    order = sorted(
        range(len(documents)),
        key=lambda i: (metadatas[i]["source"], metadatas[i]["page"], metadatas[i]["chunk"]),
    )
    context = "\n\n".join(
        f"Source: {metadatas[i]['source']}\n{documents[i]}" for i in order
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


def print_chunks(documents, metadatas, distances):
    print("\nRETRIEVED CHUNKS:")
    for i, (doc, meta, dist) in enumerate(zip(documents, metadatas, distances), start=1):
        print(f"\n[{i}] {meta['source']} | page {meta['page']} | distance {dist:.4f}")
        print("-" * 60)
        print(doc)

def chat_with_model(question: str, test: bool = False) -> str:
    documents, metadatas, distances = retrieve(question)
    
    if not test and SHOW_CHUNKS:
        print_chunks(documents, metadatas, distances)
    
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