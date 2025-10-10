import logging
from pathlib import Path
from datasets import load_from_disk, load_dataset
from sentence_transformers import SentenceTransformer
from sentence_transformers.evaluation import InformationRetrievalEvaluator

# --- 1. Cấu hình ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Đường dẫn đến model đã huấn luyện và dữ liệu eval đã lưu
MODEL_PATH = "/home/results/best_model"
EVAL_DATA_PATH = "/home/pubmed_test.parquet"

QUESTION_COL = 'question'
CONTEXT_COL = 'answer'

# --- 2. Tải model và dữ liệu đánh giá ---
logging.info(f"Đang tải model đã huấn luyện từ: {MODEL_PATH}")
model = SentenceTransformer(MODEL_PATH)

logging.info(f"Đang tải dữ liệu đánh giá từ: {EVAL_DATA_PATH}")
eval_data = load_dataset("parquet", data_files=EVAL_DATA_PATH, split="train")

# --- 3. Chuẩn bị dữ liệu cho InformationRetrievalEvaluator ---
# Giảm kích thước tập eval nếu nó quá lớn để chạy đánh giá
MAX_EVAL_SAMPLES = 2000
if len(eval_data) > MAX_EVAL_SAMPLES:
    logging.warning(f"Tập đánh giá có {len(eval_data)} mẫu, quá lớn. Chỉ sử dụng {MAX_EVAL_SAMPLES} mẫu để tránh tràn VRAM.")
    eval_data = eval_data.select(range(MAX_EVAL_SAMPLES))


logging.info("Chuẩn bị dữ liệu đánh giá (queries, corpus, relevant_docs)...")
queries = {}
corpus = {}
relevant_docs = {}

for i, example in enumerate(eval_data):
    query_id = f"q_{i}"
    doc_id = f"d_{i}"
    queries[query_id] = example[QUESTION_COL]
    corpus[doc_id] = example[CONTEXT_COL]
    if query_id not in relevant_docs:
        relevant_docs[query_id] = set()
    relevant_docs[query_id].add(doc_id)

evaluator = InformationRetrievalEvaluator(
    queries=queries,
    corpus=corpus,
    relevant_docs=relevant_docs,
    name="skin_qa_eval",
    show_progress_bar=True,
    write_csv=True
)

# --- 4. Chạy đánh giá ---
logging.info("Bắt đầu chạy đánh giá trên model cuối cùng...")
# Việc chạy đánh giá này có thể tốn nhiều VRAM, nhưng nó là một lần duy nhất và không ảnh hưởng đến training.
results = evaluator(model, output_path=MODEL_PATH)

print("\n--- KẾT QUẢ ĐÁNH GIÁ CUỐI CÙNG ---")
print(results)