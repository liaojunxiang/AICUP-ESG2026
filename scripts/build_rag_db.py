import pandas as pd
import fitz  # PyMuPDF
import requests
import base64
import os
import json
import re
from pathlib import Path
from tqdm import tqdm
import chromadb
from sentence_transformers import SentenceTransformer
import torch
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_result

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)

# --- Configuration ---
TRAIN_CSV = 'data/vpesg_train_900.csv'
PDF_DIR = 'PDF_cut/'
IMAGE_DB_DIR = 'images_db/'
API_URL = "http://192.168.11.168:1234/v1/chat/completions"
MODEL_NAME = "qwen/qwen3.6-35b-a3b"
EMBEDDING_MODEL_NAME = 'Qwen/Qwen3-Embedding-0.6B'
CHROMA_DB_PATH = './chroma_db'
COLLECTION_NAME = 'esg_qwen3_embed_rerank_v1'
CACHE_FILE = 'rag_summaries_cache.jsonl'

# --- Initialize Embedding Model ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Loading embedding model on {device}...")
embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device, trust_remote_code=True)

# --- Functions ---

def pdf_to_image(pdf_path, output_image_path):
    """Converts the first page of a PDF to an image and returns base64."""
    try:
        doc = fitz.open(pdf_path)
        page = doc[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
        pix.save(output_image_path)
        img_data = pix.tobytes("jpg")
        base64_img = base64.b64encode(img_data).decode('utf-8')
        doc.close()
        return base64_img
    except Exception as e:
        print(f"Error processing {pdf_path}: {e}")
        return None

def is_error_result(result):
    """Check if the result contains an error string."""
    return result is None or "Error:" in str(result)

@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=4, max=60),
    retry=retry_if_result(is_error_result)
)
def generate_analytical_summary_with_retry(row, base64_image):
    """Calls Qwen with standardized sub-task analysis structure."""
    esg_type_map = {'E': '環境 (Environmental)', 'S': '社會 (Social)', 'G': '公司治理 (Governance)'}
    esg_desc = esg_type_map.get(row['esg_type'], row['esg_type'])
    
    prompt = (
        f"你是一位 ESG 競賽評審專家。圖片 [img-0] 是一份 ESG 報告原始頁面。\n"
        f"【已知標準答案數據】：\n"
        f"- 公司：{row['company']}\n"
        f"- 主題：{esg_desc}\n"
        f"- 承諾狀態 (Subtask 1)：{row['promise_status']}\n"
        f"- 證據連結 (Subtask 2)：{row['evidence_status']}\n"
        f"- 清晰度與漂綠 (Subtask 3)：{row['evidence_quality']}\n"
        f"- 驗證時機 (Subtask 4)：{row['verification_timeline']}\n"
        f"- 原始文本：{row['data']}\n\n"
        f"【任務】：請對照已知答案與圖片，產出一份結構化「歷史分析摘要」供 RAG 檢索使用。請嚴格包含以下標籤並精簡分析：\n"
        f"● [子任務一：承諾識別]：判定為「{row['promise_status']}」。分析該句是否表達未來行動，例如是否包含具體動詞、時程或政策目標。\n"
        f"● [子任務二：支持證據連結]：判定為「{row['evidence_status']}」。說明圖片中是否有具體執行計畫、數據或第三方佐證來支持上述承諾。\n"
        f"● [子任務三：清晰度分類]：判定為「{row['evidence_quality']}」。詳細分析語意是否清晰可驗證，若不清晰，指出其潛在的漂綠風險或模糊詞彙。\n"
        f"● [子任務四：預期驗證時機]：判定為「{row['verification_timeline']}」。根據文本推論完成時間（已實行/2年內/2-5年/5年以上），說明時間點判斷的依據。\n"
        f"請用繁體中文撰寫，總字數約 200 字，口吻專業嚴謹，直接輸出內容。"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "images": [base64_image],
        "temperature": 0.1
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=300)
        response.raise_for_status()
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        # Strip <think>...</think> blocks
        content = re.sub(r'<think>.*?</think>\s*', '', content, flags=re.DOTALL).strip()
        if not content:
            return "Error: Empty response content"
        return content
    except Exception as e:
        print(f"API Attempt failed for ID {row['id']}: {e}")
        return f"Error: {e}"

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild-db-only', action='store_true',
                        help='Skip LLM summarization; re-embed existing cache and rebuild ChromaDB.')
    args = parser.parse_args()

    if not os.path.exists(IMAGE_DB_DIR):
        os.makedirs(IMAGE_DB_DIR)

    if args.rebuild_db_only:
        print("--rebuild-db-only: skipping LLM summarization, rebuilding ChromaDB from cache...")
        _rebuild_chroma()
        return

    df = pd.read_csv(TRAIN_CSV)
    
    # 1. Progress Tracking (Cache)
    cached_ids = set()
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if "summary" in data and "Error:" not in data["summary"]:
                        cached_ids.add(str(data['id']))
                except:
                    continue

    print(f"Generating summaries for {len(df)} entries (Already finished: {len(cached_ids)})...")
    
    with open(CACHE_FILE, 'a', encoding='utf-8') as f_cache:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="LLM Processing"):
            row_id = str(row['id'])
            if row_id in cached_ids:
                continue

            pdf_path = os.path.join(PDF_DIR, f"{row_id}.pdf")
            image_path = os.path.join(IMAGE_DB_DIR, f"{row_id}.jpg")
            
            # Use cached image if exists, otherwise convert
            base64_img = None
            if os.path.exists(image_path):
                with open(image_path, "rb") as image_file:
                    base64_img = base64.b64encode(image_file.read()).decode('utf-8')
            else:
                base64_img = pdf_to_image(pdf_path, image_path)
            
            if not base64_img:
                continue

            try:
                summary = generate_analytical_summary_with_retry(row, base64_img)
                
                if summary and "Error:" not in summary:
                    final_summary_text = f"[公司: {row['company']}] [主題: {row['esg_type']}] {summary}"
                    
                    cache_entry = {
                        "id": row_id,
                        "summary": final_summary_text,
                        "original_data": row['data'],
                        "company": row['company'],
                        "esg_type": row['esg_type'],
                        "promise_status": row['promise_status'],
                        "promise_string": row['promise_string'],
                        "verification_timeline": row['verification_timeline'],
                        "evidence_status": row['evidence_status'],
                        "evidence_string": row['evidence_string'],
                        "evidence_quality": row['evidence_quality'],
                        "image_path": image_path
                    }
                    f_cache.write(json.dumps(cache_entry, ensure_ascii=False) + '\n')
                    f_cache.flush()
                    cached_ids.add(row_id)
                else:
                    print(f"\nSkipping ID {row_id} due to persistent errors: {summary}")
            except Exception as e:
                print(f"\nFatal error for ID {row_id}: {e}")

    # 2. Build/Update ChromaDB
    print("Initializing ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    # cosine metric matches Qwen3-Embedding's normalized vector space
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    print("Embedding and Storing in ChromaDB...")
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
        # Index original_data as the document so query (row["data"]) and
        # indexed text share the same domain, eliminating the summary/query mismatch.
        documents = [item['original_data'] for item in batch]
        metadatas = []
        for item in batch:
            # Keep summary in metadata so rag_evaluator can render it in the LLM prompt.
            m = {k: v for k, v in item.items() if k != 'original_data'}
            m = {k: str(v) if v is not None else "" for k, v in m.items()}
            metadatas.append(m)

        embeddings = embed_model.encode(
            documents, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        print(f"Stored batch {i // batch_size + 1}")

    print(f"RAG Database updated successfully. Current total entries: {collection.count()}")


def _rebuild_chroma():
    """Re-embed from cache and rebuild ChromaDB without any LLM calls."""
    all_data = []
    with open(CACHE_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                d = json.loads(line)
                if "Error:" not in d.get("summary", "") and d.get("original_data"):
                    all_data.append(d)
            except:
                continue
    print(f"Loaded {len(all_data)} entries from cache.")

    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    # Drop old collection if it exists to start fresh with new embedding space.
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"Dropped existing collection '{COLLECTION_NAME}'.")
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    batch_size = 50
    for i in range(0, len(all_data), batch_size):
        batch = all_data[i : i + batch_size]
        ids = [item['id'] for item in batch]
        documents = [item['original_data'] for item in batch]
        metadatas = []
        for item in batch:
            m = {k: v for k, v in item.items() if k != 'original_data'}
            m = {k: str(v) if v is not None else "" for k, v in m.items()}
            metadatas.append(m)

        embeddings = embed_model.encode(
            documents, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        collection.upsert(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
        print(f"Stored batch {i // batch_size + 1}/{(len(all_data) + batch_size - 1) // batch_size}")

    print(f"Rebuild complete. Total entries: {collection.count()}")


if __name__ == "__main__":
    main()
