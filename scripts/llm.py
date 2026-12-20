import requests
from config import OLLAMA_URL, TIMEOUT

def _post(endpoint: str, payload: dict) -> dict:
    response = requests.post(f"{OLLAMA_URL}{endpoint}", json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()
 
 
def embed(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    """Return one embedding vector per input text."""
    return _post("/api/embed", {"model": model, "input": texts})["embeddings"]
 
 
def chat(model: str, prompt: str, schema: dict | None = None, options: dict | None = None) -> str:
    """Sends a turn chat request and returns the message as a string.
 
    schema:  optional JSON schema to constrains model output
    options: optional model options, e.g. {"num_ctx": 8192, "temperature": 0}
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    
    if schema:
        payload["format"] = schema
    if options:
        payload["options"] = options
    # print(f"prompt tokens: {chat_data.get('prompt_eval_count')}")

    chat_data = _post("/api/chat", payload)
    
    return chat_data["message"]["content"]
