
# Dermatology RAG Chatbot

This is a RAG (Retrieval-Augmented Generation) chatbot for dermatology consultations. The system uses Qdrant for vector search, Gemini for response generation, and provides a web interface for user interactions.

## Architecture

- **Frontend**: React/TypeScript web application
- **Backend**: FastAPI server handling queries
- **Vector Database**: Qdrant for document storage and retrieval
- **LLM**: Google Gemini for response generation
- **Embeddings**: Sentence Transformers for text embeddings

## Setup

### 1. Environment Configuration

Copy the example environment file and fill in your API keys:

```bash
cp .env.example .env
```

Required environment variables:
- `GEMINI_API_KEY`: Your Google Gemini API key
- `QDRANT_CLOUD_HOST`: Qdrant cloud host URL
- `QDRANT_CLOUD_COLLECTION`: Qdrant collection name
- `QDRANT_CLOUD_API_KEY`: Qdrant API key
- `MODEL_NAME_EMBED`: Embedding model name (default: sentence-transformers/all-MiniLM-L6-v2)

### 2. Install Dependencies

#### Frontend
```bash
npm install
```

#### Backend
```bash
# Install all requirements including special transformers for Gemma
pip install -r requirements.txt
```

**Important:** The system uses `google/embeddinggemma-300M` which requires:
1. Access to the gated repository at https://huggingface.co/google/embeddinggemma-300M
2. A Hugging Face token set in the `HF_TOKEN` environment variable
3. The special transformers build that's included in requirements.txt

### 3. Data Processing (Run Locally When Adding New Data)

When you have new dermatology case data to add:

```bash
cd src/Rag_skin
python data_processing.py
```

This script will:
- Load raw documents from `kie_text_200_input.json`
- Chunk and merge documents by semantic similarity
- Generate embeddings
- Upload to Qdrant vector database

### 4. Start the Backend API

```bash
cd src/Rag_skin
python api.py
```

The API will start on `http://localhost:8000`

### 5. Start the Full Application (Frontend + Backend)

```bash
npm run dev:full
```

This will start both:
- **Backend API** on `http://localhost:8000`
- **Frontend** on `http://localhost:5173`

**Alternative:** Run them separately if needed:
- Backend only: `start-backend.bat` (activates conda and runs API)
- Frontend only: `npm run dev`

## Usage

1. **Data Processing**: Run `data_processing.py` locally whenever you add new medical case data
2. **Backend**: Keep the FastAPI server running for query handling
3. **Frontend**: Access the web interface to chat with the dermatology assistant

## API Endpoints

- `GET /`: Health check
- `GET /health`: Detailed health status
- `POST /query`: Submit a dermatology question
  - Request: `{"question": "Your question here"}`
  - Response: `{"answer": "AI response", "sources": [...]}`

## File Structure

```
Dermatology RAG Chatbot/
├── src/
│   ├── Rag_skin/
│   │   ├── api.py              # FastAPI server
│   │   ├── data_processing.py  # Data processing script
│   │   └── core/
│   │       ├── chunking.py     # Document chunking logic
│   │       ├── db.py          # Qdrant database manager
│   │       ├── embedding.py   # Embedding utilities
│   │       ├── main.py        # Test script
│   │       ├── models.py      # Gemini integration
│   │       ├── prompt.py      # Prompt templates
│   │       └── utils.py       # Utilities
│   └── components/            # React components
├── .env.example               # Environment template
├── requirements.txt           # Python dependencies
└── package.json              # Node dependencies
```

## Key Features

### 🔸 Local Data Processing
- **Purpose**: Process and index new dermatology data
- **When to run**: Only when adding new medical case data
- **Script**: `python data_processing.py`
- **What it does**:
  - Loads raw documents from JSON
  - Chunks documents with semantic merging
  - Generates embeddings using gated models
  - Uploads vectors to Qdrant database

### 🌐 Continuous Web Service
- **Purpose**: Handle real-time user queries
- **Runs**: Continuously as web service
- **API**: FastAPI server on port 8000
- **What it does**:
  - Receives dermatology questions
  - Retrieves relevant context from Qdrant
  - Generates responses using Gemini LLM
  - Returns answers with source citations

## Notes

- **Data processing** runs locally one-time when adding new data
- **Web service** runs continuously for real-time queries
- The system uses mock responses as fallback if the backend is unavailable
- Model `google/embeddinggemma-300M` requires Hugging Face authentication