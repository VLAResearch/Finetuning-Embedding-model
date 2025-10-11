import torch
from sentence_transformers import SentenceTransformer
from huggingface_hub import login  # <-- dùng để tải mô hình từ HuggingFace
import os

def load_embedding_model(model_name: str) -> SentenceTransformer:
    HF_TOKEN = os.environ.get('HF_TOKEN')
    if HF_TOKEN:
        login(token=HF_TOKEN)
        print("✅ Đã đăng nhập Hugging Face Hub bằng token.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔍 Loading Embedding Model: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

def get_embedding_vector_size(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()