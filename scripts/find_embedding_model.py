"""Quick test: find the correct embedding model name on ZhipuAI."""
import os
os.environ["PYTHONIOENCODING"] = "utf-8"

from zhipuai import ZhipuAI

client = ZhipuAI(api_key="c4533ed89e804745a0f45f2e7f5f2c8b.MtYzqZUJIVamHBLG")

# Try different model names
candidates = [
    "embedding-3",
    "embedding-2", 
    "embedding-1",
    "text-embedding-v1",
    "embedding-v1",
    "glm-3-text-embedding",
]

for model in candidates:
    try:
        r = client.embeddings.create(model=model, input="test")
        print(f"✅ {model} -> {len(r.data[0].embedding)} dims")
        break
    except Exception as e:
        print(f"❌ {model}")
