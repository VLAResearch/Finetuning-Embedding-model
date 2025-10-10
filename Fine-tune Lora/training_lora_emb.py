import argparse
import logging
from pathlib import Path
from collections import defaultdict
import random
import numpy as np

from datasets import load_dataset, concatenate_datasets
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.evaluation import InformationRetrievalEvaluator

from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer, BitsAndBytesConfig
import torch
from peft import LoraConfig, TaskType
from langdetect import detect, LangDetectException

# --- Custom Sampler & Trainer (Không thay đổi) ---
class GroupedBatchSampler(Sampler):
    def __init__(self, source_ids: list[int], batch_size: int, shuffle: bool = True):
        self.source_ids = source_ids
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.groups = defaultdict(list)
        for idx, source_id in enumerate(self.source_ids):
            self.groups[source_id].append(idx)
        self.group_keys = list(self.groups.keys())
        self.num_batches = 0
        for source_id in self.group_keys:
            self.num_batches += len(self.groups[source_id]) // self.batch_size
    def __iter__(self):
        all_batches = []
        group_keys = self.group_keys
        if self.shuffle:
            random.shuffle(group_keys)
        for source_id in group_keys:
            indices = self.groups[source_id]
            if self.shuffle:
                random.shuffle(indices)
            for i in range(len(indices) // self.batch_size):
                start_idx = i * self.batch_size
                batch = indices[start_idx : start_idx + self.batch_size]
                all_batches.append(batch)
        if self.shuffle:
            random.shuffle(all_batches)
        yield from all_batches
    def __len__(self):
        return self.num_batches

class GroupedTrainer(SentenceTransformerTrainer):
    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")
        source_ids = self.train_dataset["source_id"]
        batch_sampler = GroupedBatchSampler(
            source_ids=source_ids,
            batch_size=self.args.train_batch_size,
            shuffle=True
        )
        dataset = self.train_dataset.remove_columns(["source_id"])
        data_collator = self.data_collator
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            collate_fn=data_collator,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

# --- 1. Parse Arguments ---
parser = argparse.ArgumentParser(description="Fine-tune SentenceTransformer model with LoRA.")
parser.add_argument("--data_dir", type=str, required=True)
parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-Embedding-0.6B")
parser.add_argument("--output_path", type=str, required=True)
# << Tối ưu hóa các tham số >>
parser.add_argument("--epochs", type=int, default=8, help="Number of training epochs. Recommend: 5-10")
parser.add_argument("--batch_size", type=int, default=32, help="Training batch size. Recommend: 32 or 64 with QLoRA")
parser.add_argument("--learning_rate", type=float, default=3e-5, help="Learning rate. Recommend: 1e-4, 5e-5, 3e-5")
parser.add_argument("--max_seq_length", type=int, default=768, help="Max sequence length. Recommend: 768 based on analysis")
parser.add_argument("--eval_split", type=float, default=0.02, help="Evaluation split ratio. Recommend smaller split: 0.01 or 0.02")
parser.add_argument("--eval_steps", type=int, default=500, help="Number of steps between evaluations")
parser.add_argument("--loss_scale", type=float, default=20.0, help="Scale parameter for MultipleNegativesRankingLoss")

args = parser.parse_args()

# --- 2. Logging & Constants ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
DATA_DIR = Path(args.data_dir)
MODEL_NAME = args.model_name
OUTPUT_PATH = args.output_path
QUESTION_COL = 'question'
CONTEXT_COL = 'answer'

# --- 3. Load, CLEAN, and Prepare Dataset ---
logging.info("--- [Bước 1/4] Tải và Gộp Dữ liệu ---")
parquet_files = sorted([str(p) for p in DATA_DIR.glob("*.parquet")])
all_datasets = [load_dataset("parquet", data_files=file, split="train") for file in parquet_files]
raw_dataset_combined = concatenate_datasets(all_datasets)

# <<< NÂNG CẤP: BƯỚC LỌC DỮ LIỆU THÔNG MINH >>>
logging.info(f"--- [Bước 2/4] Dọn dẹp Dữ liệu ---")
logging.info(f"Tổng số mẫu trước khi lọc: {len(raw_dataset_combined)}")
MIN_WORDS_QUESTION = 3
MAX_WORDS_QUESTION = 100
MIN_WORDS_ANSWER = 10
MAX_WORDS_ANSWER = 1000

def is_within_length_bounds(example):
    q_len = len(str(example.get(QUESTION_COL, "")).split())
    a_len = len(str(example.get(CONTEXT_COL, "")).split())
    return (
        q_len >= MIN_WORDS_QUESTION and q_len <= MAX_WORDS_QUESTION and
        a_len >= MIN_WORDS_ANSWER and a_len <= MAX_WORDS_ANSWER
    )

cleaned_dataset = raw_dataset_combined.filter(
    is_within_length_bounds, 
    num_proc=4,
    desc="Filtering dataset by length"
)
logging.info(f"Tổng số mẫu sau khi lọc theo độ dài: {len(cleaned_dataset)}")

# <<< NÂNG CẤP: GOM NHÓM THEO NGÔN NGỮ TRÊN DỮ LIỆU ĐÃ SẠCH >>>
logging.info(f"--- [Bước 3/4] Gom nhóm theo Ngôn ngữ ---")
datasets_by_lang = defaultdict(list)
# Heuristic: Phát hiện ngôn ngữ dựa trên 10 mẫu đầu tiên để tiết kiệm thời gian
sample_text_vi = " ".join(cleaned_dataset.filter(lambda x: 'việt' in str(x[QUESTION_COL]).lower(), num_proc=4)[:10][QUESTION_COL])
sample_text_en = " ".join(cleaned_dataset.filter(lambda x: 'what' in str(x[QUESTION_COL]).lower(), num_proc=4)[:10][QUESTION_COL])

lang_id_vi, lang_id_en = 0, 1
try:
    if 'vi' not in detect(sample_text_vi): lang_id_vi, lang_id_en = 1, 0
except LangDetectException:
    logging.warning("Language detection failed, assuming default IDs.")

def assign_lang_id(example):
    text_to_check = str(example[QUESTION_COL]).lower()
    if any(char in 'áàảãạăắằẳẵặâấầẩẫậđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ' for char in text_to_check):
        return {'source_id': 0} # 0 cho Tiếng Việt
    return {'source_id': 1} # 1 cho Tiếng Anh

final_dataset = cleaned_dataset.map(assign_lang_id, num_proc=4, desc="Assigning language IDs")


# <<< THÊM MỚI: CHUYỂN ĐỔI CỘT source_id SANG ClassLabel >>>
from datasets import ClassLabel

# Định nghĩa các lớp: 0 là 'vietnamese', 1 là 'english'
class_labels = ClassLabel(num_classes=2, names=['vietnamese', 'english'])
final_dataset = final_dataset.cast_column('source_id', class_labels)
logging.info("Đã chuyển đổi cột 'source_id' sang định dạng ClassLabel để hỗ trợ stratified split.")
# <<< KẾT THÚC PHẦN THÊM MỚI >>>


# --- 4. Split and Prepare for Trainer ---
logging.info(f"--- [Bước 4/4] Tách Train/Eval và Chuẩn bị cho Trainer ---")

# Bây giờ lệnh này sẽ chạy thành công
split_dataset = final_dataset.train_test_split(
    test_size=args.eval_split, 
    seed=42, 
    stratify_by_column="source_id"
)

train_data = split_dataset['train']
num_train_samples = int(0.3 * len(train_data))
logging.info(f"Đang lấy mẫu {0.3 * 100}% từ bộ train, tương đương {num_train_samples} / {len(train_data)} mẫu.")

# Xáo trộn trước khi lấy mẫu để đảm bảo tính ngẫu nhiên
train_data = train_data.shuffle(seed=42).select(range(num_train_samples))
logging.info(f"Kích thước bộ train sau khi lấy mẫu: {len(train_data)}")
eval_data = split_dataset['test']
logging.info(f"Dữ liệu được tách: {len(train_data)} mẫu train, {len(eval_data)} mẫu eval.")

train_dataset_for_trainer = train_data.rename_columns({
    QUESTION_COL: "anchor",
    CONTEXT_COL: "positive"
})

eval_queries = {f"q_{i}": row[QUESTION_COL] for i, row in enumerate(eval_data)}
eval_corpus = {f"c_{i}": row[CONTEXT_COL] for i, row in enumerate(eval_data)}
eval_relevant_docs = {f"q_{i}": {f"c_{i}"} for i, row in enumerate(eval_data)}

evaluator = InformationRetrievalEvaluator(
    queries=eval_queries, corpus=eval_corpus, relevant_docs=eval_relevant_docs, name="eval_ir"
)

# --- 5. Load Model & Training Config ---
logging.info("--- [Bước 5] Khởi tạo Model và Cấu hình Training ---")
tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = SentenceTransformer(
    args.model_name,
    model_kwargs={
        "device_map": "auto",
        "attn_implementation": "flash_attention_2",
        "quantization_config": quantization_config
    },
    trust_remote_code=True
)
model.max_seq_length = args.max_seq_length
logging.info(f"Max sequence length được đặt thành: {args.max_seq_length}")

lora_config = LoraConfig(
    r=32, lora_alpha=64, lora_dropout=0.05, bias="none",
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    task_type=TaskType.FEATURE_EXTRACTION,
)
model.add_adapter(lora_config)
loss = MultipleNegativesRankingLoss(model, scale=args.loss_scale)
logging.info(f"Sử dụng MultipleNegativesRankingLoss với scale={args.loss_scale}")

training_args = SentenceTransformerTrainingArguments(
    output_dir=args.output_path,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    learning_rate=args.learning_rate,
    warmup_ratio=0.1,
    bf16=True,
    logging_steps=100,
    save_strategy="steps",
    save_steps=args.eval_steps,
    eval_strategy="steps",
    eval_steps=args.eval_steps,
    load_best_model_at_end=True,
    metric_for_best_model="eval_ir_cosine_accuracy@1",
    save_total_limit=3,
    run_name=f"{Path(args.model_name).name}-finetune-lora-cleaned",
    gradient_accumulation_steps=8,
)

# --- 6. Train ---
trainer = GroupedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_for_trainer,
    loss=loss,
    evaluator=evaluator,
)
logging.info("--- [Bước 6] Bắt đầu Huấn luyện với Dữ liệu đã được làm sạch và Gom nhóm ---")
trainer.train()

# --- 7. Save Final Model ---
final_output_dir = f"{args.output_path}/best_model"
logging.info(f"Huấn luyện hoàn tất. Lưu model tốt nhất tại: {final_output_dir}")
model.save(final_output_dir)
tokenizer.save_pretrained(final_output_dir)
logging.info("Quá trình huấn luyện đã kết thúc thành công.")