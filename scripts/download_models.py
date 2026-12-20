from huggingface_hub import snapshot_download
from config import RERANK_MODEL, RERANK_MODEL_DIR

snapshot_download(
    repo_id=RERANK_MODEL,
    local_dir=RERANK_MODEL_DIR,
)
print(f"Saved to {RERANK_MODEL_DIR}")