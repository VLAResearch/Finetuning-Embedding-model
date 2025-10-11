import os
from typing import List
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
import google.generativeai as genai
from google.api_core.exceptions import GoogleAPIError
from huggingface_hub import login  # <-- dùng để tải mô hình từ HuggingFace

# --- HẰNG SỐ CẤU HÌNH ---
QDRANT_CLOUD_HOST = "REPLACED_QDRANT_HOST"
QDRANT_CLOUD_COLLECTION = "rag_skin"
QDRANT_CLOUD_API_KEY = "REPLACED_QDRANT_KEY"

EMBED_MODEL_NAME = "google/embeddinggemma-300M"
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', "REPLACED_GEMINI_KEY")
HF_TOKEN = os.environ.get('HF_TOKEN', "REPLACED_HF_TOKEN")  # HuggingFace token

# --- LOAD EMBEDDING MODEL ---
def load_embedding_model(model_name: str) -> SentenceTransformer:
    if HF_TOKEN:
        login(token=HF_TOKEN)
        print("✅ Đã đăng nhập Hugging Face Hub bằng token.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔍 Loading Embedding Model: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

# --- QDRANT MANAGER ---
class QdrantManager:
    def __init__(self, host: str, collection_name: str, api_key: str):
        self.client = QdrantClient(url=host, api_key=api_key)
        self.collection_name = collection_name
        print(f"✅ Qdrant connected to collection: {collection_name}")

    def retrieve_documents(self, query_vector: List[float], k: int = 4):
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=k,
            with_payload=True
        )

# --- GEMINI CALL ---
def generate_gemini_response(prompt: str) -> str:
    print("\n--- CALLING Gemini LLM ---")
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(model_name="models/gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi khi gọi Gemini: {e}"

# --- RUN QUERY ---
def run_query():
    if not GEMINI_API_KEY:
        print("🚫 GEMINI_API_KEY chưa thiết lập.")
        return

    # 1. KHỞI TẠO
    embedding_model = load_embedding_model(EMBED_MODEL_NAME)
    qdrant_manager = QdrantManager(QDRANT_CLOUD_HOST, QDRANT_CLOUD_COLLECTION, QDRANT_CLOUD_API_KEY)

    # 2. USER QUERY
    print("\n--- RUNNING QUERY ---")
    user_query = "Tôi bị phát ban, mảng đỏ và bong vảy tập trung ở da đầu và mặt, kèm ngứa. Hãy chẩn đoán và tư vấn điều trị."
    query_vector = embedding_model.encode([user_query])[0].tolist()

    K_VALUE = 5
    retrieved_hits = qdrant_manager.retrieve_documents(query_vector, k=K_VALUE)

    retrieved_context = "\n---\n".join([
        f"Case Index: {hit.payload.get('case_index', 'N/A')}, Score: {hit.score:.4f}, Content: {hit.payload.get('text', 'Không có nội dung')}"
        for hit in retrieved_hits if hit.payload.get('text')
    ])

    print(f"\n[RETRIEVED CONTEXT (k={K_VALUE})]:\n", retrieved_context)

    # 3. SYSTEM PROMPT
    system_prompt = """
Bạn là một **Bác sĩ Chuyên khoa Da liễu cao cấp**. Nhiệm vụ của bạn là xem xét các bệnh án tương đồng trong [CONTEXT] và cung cấp câu trả lời **CHUYÊN SÂU** cho bệnh nhân dựa trên [USER QUESTION].

**Yêu cầu Phản hồi:**
1.  **GIỌNG VĂN:** Chuyên nghiệp, đồng cảm, sử dụng thuật ngữ y học nhưng giải thích rõ ràng, giống như một bác sĩ đang tư vấn bệnh nhân.
2.  **CẤU TRÚC:** Phản hồi phải là **MỘT ĐOẠN VĂN** tổng hợp, không phải danh sách.
3.  **NỘI DUNG BẮT BUỘC:**
    * **TÓM TẮT TRIỆU CHỨNG:** Tóm tắt lại tình trạng của bệnh nhân.
    * **SUY LUẬN & KẾT LUẬN:** Dựa trên các ca bệnh tương đồng trong CONTEXT (ví dụ: mảng bong vảy ở da đầu/mặt thường là Viêm da tiết bã), đưa ra chẩn đoán **có khả năng cao nhất (duy nhất)**.
    * **PHƯƠNG ÁN ĐIỀU TRỊ:** Đề xuất một phác đồ điều trị cụ thể (như sử dụng ketoconazole hoặc corticosteroid) được trích xuất từ CONTEXT.
4.  **Hạn chế:** Không đưa ra chẩn đoán nếu không có thông tin tương đồng trong CONTEXT.
"""

    prompt = f"{system_prompt}\n[CONTEXT]\n{retrieved_context}\n[USER QUESTION]\n{user_query}"
    final_response = generate_gemini_response(prompt)
    print("\n[FINAL RESPONSE]:\n", final_response)

# --- MAIN ---
if __name__ == "__main__":
    run_query()
