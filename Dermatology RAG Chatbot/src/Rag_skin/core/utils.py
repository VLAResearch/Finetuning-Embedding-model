import torch
from sentence_transformers import SentenceTransformer
from huggingface_hub import login
import google.generativeai as genai
import os

HF_TOKEN = os.getenv("HF_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

def load_embedding_model(model_name: str) -> SentenceTransformer:
    if HF_TOKEN:
        login(token=HF_TOKEN)
        print("🔑 Đăng nhập Hugging Face thành công.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔍 Loading Embedding Model: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

def generate_gemini_response(prompt: str) -> str:
    print("\n--- CALLING Gemini LLM ---")
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(model_name="models/gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi khi gọi Gemini: {e}"
