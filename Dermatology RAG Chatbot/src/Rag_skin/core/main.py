from google import genai
from embedding import load_embedding_model
from db import QdrantManager
from model import generate_gemini_response
from prompt import build_doctor_prompt
from utils import load_env

def run_query():
    GEMINI_API_KEY, MODEL_NAME_EMBED, SIM_THRESHOLD, QDRANT_HOST, QDRANT_COLLECTION, QDRANT_API_KEY = load_env()
    
    if not GEMINI_API_KEY:
        print("🚫 GEMINI_API_KEY chưa thiết lập.")
        return
    
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    embedding_model = load_embedding_model(MODEL_NAME_EMBED)
    qdrant_manager = QdrantManager(QDRANT_HOST, QDRANT_COLLECTION, QDRANT_API_KEY)
    
    # Giả định một câu hỏi
    user_query = "Tôi bị phát ban, mảng đỏ và bong vảy tập trung ở da đầu và mặt, kèm ngứa. Hãy chẩn đoán và tư vấn điều trị."
    
    query_vector = embedding_model.encode([user_query])[0].tolist()
    retrieved_hits = qdrant_manager.retrieve_documents(query_vector, k=5)
    
    retrieved_context = "\n---\n".join(
        [f"Case Index: {hit.payload.get('case_index')}, Score: {hit.score:.4f}, Content: {hit.payload.get('text')}"
         for hit in retrieved_hits]
    )
    
    prompt = build_doctor_prompt(retrieved_context, user_query)
    final_response = generate_gemini_response(gemini_client, prompt)
    
    print("\n[FINAL RESPONSE]:\n", final_response)

if __name__ == "__main__":
    run_query()
