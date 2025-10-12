from typing import List
from qdrant_client import QdrantClient
from pydantic import BaseModel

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

# Pydantic request/response models
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
