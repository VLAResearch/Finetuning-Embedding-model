from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
#split chunk
def split_documents_for_dermatology(documents: List[Document], chunk_overlap: int = 250) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n",  # Đoạn mới
            ". ",    # Kết thúc câu (chấm)
            "! ",    # Kết thúc câu (chấm than)
            "? ",    # Kết thúc câu (chấm hỏi)
            "\n",    # Ngắt dòng
            " ",     # Khoảng trắng (cuối cùng)
            ""       
        ],
        chunk_size=4000, 
        chunk_overlap=chunk_overlap,
        keep_separator=True 
    )
    
    initial_chunks = text_splitter.split_documents(documents)
    
    for i, chunk in enumerate(initial_chunks):
        if chunk.metadata is None: chunk.metadata = {}
        chunk.metadata['original_chunk_index'] = i
        
    print(f"Initial chunking: {len(initial_chunks)} chunks.")
    return initial_chunks

#Merge chunk
def merge_chunks_by_semantic_similarity(initial_chunks: List[Document], embedding_model: SentenceTransformer, similarity_threshold: float) -> List[Document]:
    if not initial_chunks: return []
    chunk_contents = [chunk.page_content for chunk in initial_chunks]
    print(f"Tính embedding cho {len(initial_chunks)} chunks...")
    embeddings = embedding_model.encode(chunk_contents, convert_to_numpy=True, show_progress_bar=True)
    merged_documents = []
    current_content_list = [initial_chunks[0].page_content]
    current_metadata = initial_chunks[0].metadata.copy()
    current_metadata['merged_from_original_indices'] = [current_metadata.get('original_chunk_index', 0)]
    
    for i in tqdm(range(1, len(initial_chunks)), desc="Merging Chunks"):
        sim = float(cosine_similarity(embeddings[i-1].reshape(1,-1), embeddings[i].reshape(1,-1))[0][0])
        if sim >= similarity_threshold:
            current_content_list.append(initial_chunks[i].page_content)
            current_metadata['merged_from_original_indices'].append(initial_chunks[i].metadata.get('original_chunk_index', i))
        else:
            merged_content = " ".join(filter(None, current_content_list)) 
            if merged_content:
                merged_documents.append(Document(page_content=merged_content, metadata=current_metadata))
            
            current_content_list = [initial_chunks[i].page_content]
            current_metadata = initial_chunks[i].metadata.copy()
            current_metadata['merged_from_original_indices'] = [initial_chunks[i].metadata.get('original_chunk_index', i)]
            
    if current_content_list:
        merged_content = " ".join(filter(None, current_content_list))
        if merged_content:
            merged_documents.append(Document(page_content=merged_content, metadata=current_metadata))
    print(f"Semantic merging: {len(merged_documents)} chunks.")
    return merged_documents