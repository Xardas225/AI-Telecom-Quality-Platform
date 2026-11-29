"""Quick model load test."""
from sentence_transformers import SentenceTransformer

print("Loading model...")
m = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("Model loaded!")
e = m.encode("Тест эмбеддинга")
print(f"Model OK, dims: {len(e)}")
print(f"First 5 values: {[round(x, 4) for x in e[:5]]}")
