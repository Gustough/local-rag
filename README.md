# Local RAG Assistant

A small local RAG pipeline: ask questions about PDFs using small open models served by [Ollama](https://ollama.com), with LLM-as-judge evaluation.

## How it works

- **Ingest:** extracts PDF text per page, chunks and embeds in batches and store in ChromaDB with source and page metadata. Existing files are skipped.
- **Answer:** embeds your request, retrieves n candidate chunks, reranks and selects top_k highest scoring to answer from that context only and cite sources.
- **Evaluate:** a judge model scores answers 0/1 against gold answers, with output constrained to a JSON schema.
- All model calls use Ollama's REST API (`/api/chat`, `/api/embed`) via Python `requests` (`scripts/llm.py`).

### Models

| Component | Model |
|---|---|
| Embeddings | `nomic-embed-text` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer Generation | `Qwen2.5-1.5B-Instruct` |
| LLM Judge | `Llama-3.2-1B-Instruct` |

## Setup

```bash
git clone https://github.com/Gustough/local-rag.git && cd local-rag
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M
ollama pull hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:UD-Q4_K_XL
python scripts/download_models.py
```

Put PDFs in `database/`. I've used a collection of Shakespeare's works together with this QA eval-set: Hananguyen12/QA-shakespeare-plays-dataset

## Usage

```bash
python scripts/ingest.py [--rebuild]   # build the knowledge base
python scripts/rag.py                  # chat with your documents
python scripts/rag.py eval [--reeval]  # answer eval questions
python scripts/eval.py                 # score answers with the judge
```

## Evaluation and results

I used the Hamlet.json eval-set from this cool repo: Hananguyen12/QA-shakespeare-plays-dataset as my evaluation set. This setup if far from ideal, because my
database has pretty much all of Shakespeare's stuff and the questions are specific to Hamlet, but it serves as a start for me to find failures in the system.

Llama gives it between 97% - 100% across a couple of runs on this tiny QA set of 32 questions. I'd give it something closer to 65% (eyeballed).

## Limitations
With the current setup, the small Qwen2.5 model produces coherent and fairly correct answers to simple questions. 
Llama3.2, however, labels pretty much anything somewhat related to the gold-answer as correct. 

Among the limitations are the small model sizes and suboptimal chunking, where more than 1 chunk for top_k sometimes confuses the model, causing it to answer incorrectly, despite relevant chunks being retrieved and ranked high.

# Next steps
Fine tune a small judge model, bigger evaluation dataset, figure out chunking/retrieval settings to improve performance. 