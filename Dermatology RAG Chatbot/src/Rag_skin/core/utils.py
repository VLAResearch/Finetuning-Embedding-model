# utils.py
from sentence_transformers import SentenceTransformer
import os
import json
from typing import List
from langchain_core.documents import Document
from dotenv import load_dotenv # Giả định đã cài đặt: pip install python-dotenv

# Tải các biến môi trường từ file .env (cần chạy ở file chính)
# load_dotenv() 

# --- HẰNG SỐ CƠ BẢN VÀ ĐƯỜNG DẪN ---
DATA_FILE_NAME = "kie_text_200_input.json"
COLAB_DATA_DIR = "/content" 
COLAB_DATA_PATH = os.path.join(COLAB_DATA_DIR, DATA_FILE_NAME)

# Tạo thư mục nếu chưa tồn tại
os.makedirs(COLAB_DATA_DIR, exist_ok=True)

# --- ENVIRONMENT SETUP (Đọc từ os.environ) ---
def setup_environment():
    """
    Lấy các giá trị cấu hình từ môi trường/file .env.
    
    LƯU Ý: SIMILARITY_THRESHOLD_FOR_MERGE phải được chuyển thành float.
    """
    
    # Lấy các biến GEMINI/MODEL từ .env
    gemini_api_key = os.environ.get('GEMINI_API_KEY') 
    embed_model_name = os.environ.get("MODEL_NAME_EMBED")
    # Sử dụng .get() với giá trị mặc định cho an toàn
    sim_threshold = float(os.environ.get("SIMILARITY_THRESHOLD_FOR_MERGE", 0.8))
    
    # Lấy các biến QDRANT từ .env
    qdrant_host = os.environ.get("QDRANT_CLOUD_HOST")
    qdrant_collection = os.environ.get("QDRANT_CLOUD_COLLECTION")
    qdrant_api_key = os.environ.get("QDRANT_CLOUD_API_KEY")

    # (HF_TOKEN không được sử dụng trong các hàm đã tách)
    
    # Kiểm tra và in ra thông tin
    if not embed_model_name:
        print("⚠️ Cảnh báo: MODEL_NAME_EMBED không được đặt.")
    if not qdrant_host or not qdrant_api_key or not gemini_api_key:
        print("⚠️ Cảnh báo: Thiếu các key/host quan trọng (Qdrant/Gemini).")
    
    print(f"Ngưỡng tương đồng: {sim_threshold}, Embedding Model: {embed_model_name}")
    
    # Trả về tất cả các biến cần thiết cho pipeline
    return sim_threshold, embed_model_name, qdrant_host, qdrant_collection, qdrant_api_key, gemini_api_key


def load_embedding_model(model_name: str) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Embedding Model: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

def get_embedding_vector_size(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()
# --- Tạo & load dữ liệu (Không thay đổi) ---
def create_initial_data(file_path: str):
    """Tạo dữ liệu mẫu nếu file không tồn tại."""
    initial_texts = [
        "Trường hợp này mô tả một tình trạng phát ban (RASH) ở một người có nhóm tuổi không xác định. Phát ban có đặc điểm là các sẩn màu đỏ, rải rác. Bệnh nhân có tiền sử dị ứng với kháng sinh Penicillin.",
        "Thông tin về ca bệnh mang mã số -1002039107727665188. Tuổi và giới tính khi sinh của đối tượng này không được xác định. Xét nghiệm máu cho thấy tăng bạch cầu ái toan nhẹ. Chẩn đoán sơ bộ là Viêm da tiếp xúc dị ứng.",
        "Ca bệnh 3: Bệnh nhân nam 50 tuổi bị Viêm da tiết bã (Seborrheic Dermatitis) nặng ở da đầu và mặt. Bệnh nhân đã được điều trị bằng Ketoconazole. Tình trạng cải thiện chậm, cần tăng liều."
    ]
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(initial_texts, f, ensure_ascii=False, indent=4)
    print("Dữ liệu mẫu đã được tạo.")

def load_initial_documents(file_path: str) -> List[Document]:
    """Tải dữ liệu thô từ file JSON và chuyển thành Langchain Document."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        print(f"File data tại '{file_path}' trống hoặc không tồn tại.")
        create_initial_data(file_path)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    documents = [Document(page_content=text, metadata={"source": os.path.basename(file_path), "case_index": i+1}) for i, text in enumerate(data)]
    print(f"Loaded {len(documents)} Documents.")
    return documents