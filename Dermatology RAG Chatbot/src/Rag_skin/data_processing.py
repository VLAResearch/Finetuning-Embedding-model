"""
Data Processing Script for Dermatology RAG Chatbot

This script handles:
1. Loading raw data
2. Chunking documents
3. Generating embeddings
4. Uploading to Qdrant

Run this locally when you have new data to process.
"""

import os
from dotenv import load_dotenv
from core.utils import load_initial_documents, setup_environment
from core.chunking import split_documents_for_dermatology, merge_chunks_by_semantic_similarity
from core.embedding import load_embedding_model, get_embedding_vector_size
from core.db import QdrantManager
from qdrant_client import models
import numpy as np

def process_and_upload_data():
    """Process data and upload to Qdrant"""

    # Load environment variables
    load_dotenv()

    # Setup environment
    sim_threshold, embed_model_name, qdrant_host, qdrant_collection, qdrant_api_key, gemini_api_key = setup_environment()

    if not all([qdrant_host, qdrant_api_key, gemini_api_key]):
        print("❌ Missing required environment variables")
        return

    # Load raw documents
    print("📄 Loading raw documents...")
    raw_documents = load_initial_documents("kie_text_200_input.json")

    # Load embedding model
    print("🤖 Loading embedding model...")
    embedding_model = load_embedding_model(embed_model_name)

    # Chunk documents
    print("✂️ Chunking documents...")
    initial_chunks = split_documents_for_dermatology(raw_documents)

    # Merge chunks by semantic similarity
    print("🔗 Merging chunks by semantic similarity...")
    merged_chunks = merge_chunks_by_semantic_similarity(
        initial_chunks,
        embedding_model,
        sim_threshold
    )

    # Initialize Qdrant manager
    print("🗄️ Connecting to Qdrant...")
    VECTOR_DIM = get_embedding_vector_size(embedding_model)
    qdrant_manager = QdrantManager(qdrant_host, qdrant_collection, VECTOR_DIM, qdrant_api_key)

    # Store documents in Qdrant
    print(f"📤 Storing {len(merged_chunks)} documents in Qdrant...")
    try:
        qdrant_manager.store_documents(merged_chunks, embedding_model)
        print("✅ Data stored successfully!")
    except Exception as e:
        print(f"❌ Error storing data: {e}")

if __name__ == "__main__":
    process_and_upload_data()