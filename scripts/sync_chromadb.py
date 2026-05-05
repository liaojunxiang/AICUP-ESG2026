import json
import os
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

# --- Configuration ---
CACHE_FILE = 'rag_summaries_cache.jsonl'
CHROMA_DB_PATH = './chroma_db'
COLLECTION_NAME = 'esg_multimodal_rag'
EMBEDDING_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'

def main():
    if not os.path.exists(CACHE_FILE):
        print("Cache file not found.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model on {device}...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print("Reading cache and embedding...")
    all_data = []
    with open(CACHE_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                d = json.loads(line)
                if "Error:" not in d.get("summary", ""):
                    all_data.append(d)
            except:
                continue

    batch_size = 50
    for i in range(0, len(all_data), batch_size):
        batch = all_data[i : i + batch_size]
        ids = [item['id'] for item in batch]
        documents = [item['summary'] for item in batch]
        metadatas = []
        for item in batch:
            m = {k: v for k, v in item.items() if k != 'summary'}
            m = {k: str(v) if v is not None else "" for k, v in m.items()}
            metadatas.append(m)
        
        embeddings = embed_model.encode(documents).tolist()
        
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Synced batch {i // batch_size + 1}")

    print(f"Sync complete. Total entries in RAG DB: {collection.count()}")

if __name__ == "__main__":
    main()
