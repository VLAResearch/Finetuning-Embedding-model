import torch
from sentence_transformers import SentenceTransformer

def load_embedding_model(model_name: str) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Embedding Model for query: {model_name} on {device}")
    return SentenceTransformer(model_name).to(device=device)

def get_embedding_vector_size(model: SentenceTransformer) -> int:
    return model.get_sentence_embedding_dimension()