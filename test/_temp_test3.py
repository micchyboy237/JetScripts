import math

import requests
from jet.adapters.llama_cpp.config import EMBED_BASE_HOST

# Configuration
BASE_URL = EMBED_BASE_HOST
HEADERS = {"Content-Type": "application/json"}

# Data
input_words = ["happy", "sad", "fast"]
base_words = [
    "joyful",
    "cheerful",
    "content",
    "pleased",
    "delighted",
    "unhappy",
    "melancholy",
    "depressed",
    "gloomy",
    "sorrowful",
    "quick",
    "rapid",
    "swift",
    "speedy",
    "brisk",
    "slow",
    "sluggish",
    "leisurely",
    "gradual",
    "unhurried",
    "angry",
    "frustrated",
    "annoyed",
    "irritated",
    "furious",
]


def get_embedding(model_alias: str, text: str) -> list[float] | None:
    """Fetches embedding vector from llama-server."""
    payload = {
        "model": model_alias,
        "input": [f"Query: {text}"],  # Mandatory prefix for matching models
    }
    try:
        response = requests.post(
            f"{BASE_URL}/v1/embeddings", headers=HEADERS, json=payload
        )
        response.raise_for_status()
        return response.json()["data"][0]["embedding"]
    except Exception as e:
        print(f"Error with {model_alias}: {e}")
        return None


def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    """Calculates cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)


def run_comparison(model_alias: str):
    print(f"\n{'=' * 60}")
    print(f" MODEL: {model_alias}")
    print(f"{'=' * 60}")

    # Pre-compute embeddings for base words to save time
    print("Indexing base words...")
    base_embeddings = {}
    for word in base_words:
        vec = get_embedding(model_alias, word)
        if vec:
            base_embeddings[word] = vec

    if not base_embeddings:
        print("Failed to index base words.")
        return

    # Search for each input word
    for target in input_words:
        target_vec = get_embedding(model_alias, target)
        if not target_vec:
            continue

        scores = []
        for word, vec in base_embeddings.items():
            sim = cosine_similarity(target_vec, vec)
            scores.append((word, sim))

        # Sort by highest similarity
        scores.sort(key=lambda x: x[1], reverse=True)

        print(f"\n🔍 Target: '{target}'")
        print("-" * 40)
        # Show top 5 matches
        for i, (word, score) in enumerate(scores[:5]):
            print(f"  {i + 1}. {word:<15} : {score:.4f}")


if __name__ == "__main__":
    # Run for both models
    run_comparison("jina-v5:small-matching")
    run_comparison("jina-v5:nano-matching")

    print("\n✅ Comparison complete.")
