"""
Data Preprocessing Script for Dermatology RAG Chatbot

Chức năng:
- Load dữ liệu từ file JSON (từ đường dẫn tùy chỉnh)
- Tách chunk
- Merge theo ngưỡng cosine similarity
- Tính embedding
- Lưu vào Qdrant Cloud
"""

import os
import json
from dotenv import load_dotenv
from typing import List
import torch
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm.auto import tqdm
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams
from huggingface_hub import login

# === STEP 1: Load ENVIRONMENT VARIABLES ===
load_dotenv()

SIM_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD_FOR_MERGE", 0.8))
MODEL_NAME_EMBED = os.getenv("MODEL_NAME_EMBED")
QDRANT_HOST = os.getenv("QDRANT_CLOUD_HOST")
QDRANT_COLLECTION = os.getenv("QDRANT_CLOUD_COLLECTION")
QDRANT_API_KEY = os.getenv("QDRANT_CLOUD_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN", None)

# === STEP 2: File đường dẫn dữ liệu JSON ===
DATA_PATH = r"E:\Finetuning-Embedding-model\Dermatology RAG Chatbot\data\kie_text_200_input.json"

# === STEP 3: Load dữ liệu ban đầu ===
def load_documents(file_path: str) -> List[Document]:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = [Document(page_content=text.strip(), metadata={"case_index": i+1}) for i, text in enumerate(data)]
    print(f"✅ Loaded {len(docs)} documents.")
    return docs

# === STEP 4: Chunk văn bản ===
def chunk_documents(documents: List[Document], chunk_overlap: int = 250) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", "! ", "? ", "\n", " "],  # ❌ loại bỏ "" ở cuối
        keep_separator=True
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata['original_chunk_index'] = i

    print(f"🔪 Chunked into {len(chunks)} chunks.")
    return chunks

# === STEP 5: Merge theo semantic similarity ===
def merge_chunks(chunks: List[Document], model: SentenceTransformer, threshold: float) -> List[Document]:
    if len(chunks) == 0:
        return []

    embeddings = model.encode([c.page_content for c in chunks], convert_to_numpy=True)
    merged = []

    current_texts = [chunks[0].page_content]
    current_meta = chunks[0].metadata.copy()
    current_meta['merged_from'] = [chunks[0].metadata['original_chunk_index']]

    for i in tqdm(range(1, len(chunks)), desc="🔗 Merging chunks"):
        sim = cosine_similarity([embeddings[i-1]], [embeddings[i]])[0][0]
        if sim >= threshold:
            current_texts.append(chunks[i].page_content)
            current_meta['merged_from'].append(chunks[i].metadata['original_chunk_index'])
        else:
            merged.append(Document(page_content=" ".join(current_texts), metadata=current_meta))
            current_texts = [chunks[i].page_content]
            current_meta = chunks[i].metadata.copy()
            current_meta['merged_from'] = [chunks[i].metadata['original_chunk_index']]

    if current_texts:
        merged.append(Document(page_content=" ".join(current_texts), metadata=current_meta))

    print(f"🔍 Merged down to {len(merged)} documents.")
    return merged

# === STEP 6: Load Embedding Model với kiểm tra HF_TOKEN ===
def load_embedding_model(model_name: str) -> SentenceTransformer:
    if HF_TOKEN:
        try:
            login(token=HF_TOKEN)
            print("🔑 Logged in to Hugging Face Hub.")
        except Exception as e:
            print(f"⚠️ Hugging Face login failed: {e} – tiếp tục không cần login.")
    else:
        print("⚠️ Không có HF_TOKEN – tải model offline nếu có.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"📥 Loading Embedding Model: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

# === STEP 7: Qdrant Manager ===
class QdrantManager:
    def __init__(self, host: str, collection: str, vector_size: int, api_key: str):
        self.client = QdrantClient(url=host, api_key=api_key)
        self.collection = collection
        self.vector_size = vector_size
        self._init_collection()

    def _init_collection(self):
        try:
            self.client.delete_collection(self.collection)
        except Exception:
            pass
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
        )
        print(f"📦 Collection '{self.collection}' initialized.")

    def store_documents(self, documents: List[Document], model: SentenceTransformer):
        vectors = model.encode([doc.page_content for doc in documents])
        points = [
            models.PointStruct(
                id=i+1,
                vector=vec.tolist(),
                payload={**doc.metadata, "text": doc.page_content}
            )
            for i, (doc, vec) in enumerate(zip(documents, vectors))
        ]
        self.client.upsert(collection_name=self.collection, points=points, wait=True)
        print(f"✅ Stored {len(points)} documents in Qdrant.")

# === MAIN PIPELINE ===
def run():
    print("\n🚀 --- INDEXING PIPELINE START ---")

    embedding_model = load_embedding_model(MODEL_NAME_EMBED)
    VECTOR_DIM = embedding_model.get_sentence_embedding_dimension()

    documents_raw = load_documents(DATA_PATH)

    print("📊 Sample document length:")
    for i, doc in enumerate(documents_raw[:3]):
        print(f"Document {i+1}: {len(doc.page_content)} chars")

    initial_chunks = chunk_documents(documents_raw, chunk_overlap=250)

    final_chunks = merge_chunks(initial_chunks, embedding_model, SIM_THRESHOLD)

    qdrant_manager = QdrantManager(QDRANT_HOST, QDRANT_COLLECTION, VECTOR_DIM, QDRANT_API_KEY)
    qdrant_manager.store_documents(final_chunks, embedding_model)

    print("🎉 Data preprocessing and upload completed!")

if __name__ == "__main__":
    run()
