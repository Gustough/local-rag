from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paths
DOCUMENTS_DIR = ROOT / "database"
DATABASE_DIR = ROOT / "chroma_db"
EVAL_DATA = ROOT / "Hamlet_eval.json"
RESULTS = ROOT / "results.json"
RERANK_MODEL_DIR = ROOT / "models" / "reranker"

# Vector store
COLLECTION_NAME = "my_documents"
BATCH_SIZE = 32
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Ollama
OLLAMA_URL = "http://localhost:11434"
TIMEOUT = 120

# Models
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "hf.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF:Q4_K_M"
LLM_OPTIONS = {"num_ctx": 8192, "temperature": 0}
RERANK_MODEL= "cross-encoder/ms-marco-MiniLM-L-6-v2"
JUDGE_MODEL = "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:UD-Q4_K_XL"
JUDGE_SCHEMA = {"type": "integer", "enum": [0, 1]}

# Retrieval
RERANK = True
FETCH_K = 20
TOP_K = 2
SHOW_CHUNKS = True

