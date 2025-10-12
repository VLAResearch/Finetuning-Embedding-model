import os
from typing import List
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from google import genai
from google.genai.errors import APIError

# --- HẰNG SỐ CẤU HÌNH ---
# Phải đảm bảo các giá trị này KHỚP VỚI LẦN INDEXING TRƯỚC
QDRANT_CLOUD_HOST = "https://9364dd39-ba93-4thrth0b7-ad79-78350ad729c6.us-east4-0.gcp.cloud.qdrant.io"
QDRANT_CLOUD_COLLECTION = "rag_skin"
QDRANT_CLOUD_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5trjrjsjcCI6rggrIkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.2n_Xd3atq_DPUA44O1UF9HfINOEUY9VD5s4qSKS7CNI"
EMBED_MODEL_NAME = "google/embeddinggemma-300M"
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', "AIzaSyD9JYEmxdV1_upZrtjjuF-p8_rj7LcIbBvvfM")

# --- CÁC HÀM HỖ TRỢ CẦN THIẾT ---
def load_embedding_model(model_name: str) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Embedding Model for query: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

def get_embedding_vector_size(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()

class QdrantManager:
    def __init__(self, host: str, collection_name: str, api_key: str):
        self.client = QdrantClient(url=host, api_key=api_key)
        print(f"Qdrant connected to existing collection: {collection_name}")
        self.collection_name = collection_name

    def retrieve_documents(self, query_vector: List[float], k: int = 4):
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=k,
            with_payload=True
        )

def generate_gemini_response(client: genai.Client, prompt: str) -> str:
    print("\n--- CALLING Gemini LLM ---")
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text
    except APIError as e:
        return f"Lỗi API Gemini: {e}"
    except Exception as e:
        return f"Lỗi không xác định khi gọi Gemini: {e}"

# --- LOGIC CHÍNH: TRUY VẤN VÀ TẠO PHẢN HỒI ---
def run_query():
    if not GEMINI_API_KEY:
        print("🚫 GEMINI_API_KEY chưa thiết lập.")
        return

    # 1. KHỞI TẠO
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    embedding_model = load_embedding_model(EMBED_MODEL_NAME)
    VECTOR_DIM = get_embedding_vector_size(embedding_model)
    qdrant_manager = QdrantManager(QDRANT_CLOUD_HOST, QDRANT_CLOUD_COLLECTION, VECTOR_DIM, QDRANT_CLOUD_API_KEY)

    # 2. TRUY VẤN (Giả định một bệnh án cụ thể)
    print("\n--- RUNNING QUERY ---")
    # Tăng k lên 5 để tìm được nhiều ngữ cảnh điều trị hơn
    K_VALUE = 5

    # User Query MỚI (Giả định): Trực tiếp mô tả một ca bệnh để kích hoạt suy luận.
    user_query = "Tôi bị phát ban, mảng đỏ và bong vảy tập trung ở da đầu và mặt, kèm ngứa. Hãy chẩn đoán và tư vấn điều trị."

    query_vector = embedding_model.encode([user_query])[0].tolist()

    retrieved_hits = qdrant_manager.retrieve_documents(query_vector, k=K_VALUE)
    retrieved_context = "\n---\n".join([f"Case Index: {hit.payload.get('case_index')}, Score: {hit.score:.4f}, Content: {hit.payload.get('text')}" for hit in retrieved_hits])

    print(f"\n[RETRIEVED CONTEXT SENT TO LLM (k={K_VALUE})]:\n", retrieved_context)

    # 3. SYSTEM PROMPT MỚI (Tối ưu hóa Phản hồi Bác sĩ)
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
    final_response = generate_gemini_response(gemini_client, prompt)
    print("\n[FINAL RESPONSE]:\n", final_response)

if __name__ == "__main__":
    run_query()