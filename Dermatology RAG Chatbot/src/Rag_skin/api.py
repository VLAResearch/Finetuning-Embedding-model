from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from core.models import QdrantManager, QueryRequest, QueryResponse
from core.utils import load_embedding_model, generate_gemini_response
from dotenv import load_dotenv
import os

# Load file .env cùng cấp với api.py
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))

QDRANT_CLOUD_HOST = os.getenv("QDRANT_CLOUD_HOST")
QDRANT_CLOUD_COLLECTION = os.getenv("QDRANT_CLOUD_COLLECTION")
QDRANT_CLOUD_API_KEY = os.getenv("QDRANT_CLOUD_API_KEY")

EMBED_MODEL_NAME = os.getenv("MODEL_NAME_EMBED")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

from core.prompt import SYSTEM_PROMPT

# Khởi tạo FastAPI
app = FastAPI(title="DermAssist RAG API", description="RAG Chatbot API for Dermatology")

# Middleware CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
embedding_model = None
qdrant_manager = None

def initialize_models():
    global embedding_model, qdrant_manager
    if embedding_model is None:
        embedding_model = load_embedding_model(EMBED_MODEL_NAME)
    if qdrant_manager is None:
        qdrant_manager = QdrantManager(QDRANT_CLOUD_HOST, QDRANT_CLOUD_COLLECTION, QDRANT_CLOUD_API_KEY)

@app.on_event("startup")
async def startup_event():
    initialize_models()

@app.get("/")
async def root():
    return {"message": "DermAssist RAG API is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/query", response_model=QueryResponse)
async def query_dermatology(request: QueryRequest):
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not set")

    initialize_models()

    user_query = request.question
    query_vector = embedding_model.encode([user_query])[0].tolist()

    retrieved_hits = qdrant_manager.retrieve_documents(query_vector, k=3)

    retrieved_context = "\n---\n".join([
        f"Case Index: {hit.payload.get('case_index', 'N/A')}, Score: {hit.score:.4f}, Content: {hit.payload.get('text', 'Không có nội dung')}"
        for hit in retrieved_hits if hit.payload.get('text')
    ])

    prompt = f"{SYSTEM_PROMPT}\n[CONTEXT]\n{retrieved_context}\n[USER QUESTION]\n{user_query}"
    final_response = generate_gemini_response(prompt)

    return QueryResponse(answer=final_response)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
