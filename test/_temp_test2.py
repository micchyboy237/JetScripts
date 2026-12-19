import requests
from jet.adapters.llama_cpp.config import EMBED_BASE_HOST

# Configuration
BASE_URL = EMBED_BASE_HOST
HEADERS = {"Content-Type": "application/json"}


def get_embedding(model_alias: str, text: str, prefix: str = "") -> dict:
    """
    Helper function to get embeddings from the llama-server.
    """
    payload = {
        "model": model_alias,
        "input": [f"{prefix}{text}"],  # Prepend required prefix if any
    }

    try:
        response = requests.post(
            f"{BASE_URL}/v1/embeddings", headers=HEADERS, json=payload
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching embedding for {model_alias}: {e}")
        return None


def calculate_cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    import math

    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


# --- 1. Jina V5 Small: Text Matching (Symmetric STS) ---
print("\n--- Testing jina-v5:small-matching ---")
print("Use case: Paraphrase detection, semantic similarity.")
print("Note: Both inputs must use 'Query: ' prefix.")

text_a = "The cat sat on the mat."
text_b = "A feline was resting on the rug."

# IMPORTANT: Manually add "Query: " prefix for text-matching tasks
res_a = get_embedding("jina-v5:small-matching", text_a, prefix="Query: ")
res_b = get_embedding("jina-v5:small-matching", text_b, prefix="Query: ")

if res_a and res_b:
    vec_a = res_a["data"][0]["embedding"]
    vec_b = res_b["data"][0]["embedding"]
    similarity = calculate_cosine_similarity(vec_a, vec_b)
    print(f"Text A: {text_a}")
    print(f"Text B: {text_b}")
    print(f"Similarity Score: {similarity:.4f}")
    print(f"Embedding Dimension: {len(vec_a)}")

# --- 2. Jina V5 Small: Retrieval (Asymmetric Search) ---
print("\n--- Testing jina-v5:small-retrieval ---")
print("Use case: RAG, Search Engines (Query vs Document).")
print("Note: Query uses 'Query: ', Document uses 'Passage: '.")

query = "How to optimize GGUF models?"
document = "To optimize GGUF models, you should use quantization techniques like IQ3_M and ensure proper batching settings in llama.cpp."

# IMPORTANT: Use different prefixes for asymmetric tasks
res_query = get_embedding("jina-v5:small-retrieval", query, prefix="Query: ")
res_doc = get_embedding("jina-v5:small-retrieval", document, prefix="Passage: ")

if res_query and res_doc:
    vec_q = res_query["data"][0]["embedding"]
    vec_d = res_doc["data"][0]["embedding"]
    similarity = calculate_cosine_similarity(vec_q, vec_d)
    print(f"Query: {query}")
    print(f"Document: {document[:50]}...")
    print(f"Relevance Score: {similarity:.4f}")
    print(f"Embedding Dimension: {len(vec_q)}")

# --- 3. Jina V5 Nano: Text Matching (Lightweight) ---
print("\n--- Testing jina-v5:nano-matching ---")
print("Use case: Fast, low-resource semantic similarity.")
print("Note: Both inputs must use 'Query: ' prefix.")

text_c = "Python is a great programming language."
text_d = "Coding in Python is very enjoyable."

res_c = get_embedding("jina-v5:nano-matching", text_c, prefix="Query: ")
res_d = get_embedding("jina-v5:nano-matching", text_d, prefix="Query: ")

if res_c and res_d:
    vec_c = res_c["data"][0]["embedding"]
    vec_d = res_d["data"][0]["embedding"]
    similarity = calculate_cosine_similarity(vec_c, vec_d)
    print(f"Text C: {text_c}")
    print(f"Text D: {text_d}")
    print(f"Similarity Score: {similarity:.4f}")
    print(f"Embedding Dimension: {len(vec_c)}")
