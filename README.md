# Finetuning Embedding Model

## Mục tiêu
- Huấn luyện mô hình embedding để phân cụm dữ liệu QA và biểu diễn ngữ nghĩa tốt hơn.

## Nguyên nhân thất bại trước đây
- Dữ liệu tuy được phân tích đầy đủ nhưng thiếu chiều sâu, chưa hiểu rõ về format và nội dung đầu vào.
- Dataset đa dạng, thiếu chiến lược huấn luyện, dẫn đến tốn chi phí (14 đô) nhưng kết quả clustering và eval kém.
- Các cột `anchor` và `positive` chứa giá trị `int`, `float`, hoặc `None`, gây lỗi khi train trên Gamma 300M.

## Quá trình huấn luyện

### 1. Google Colab (Gemma 300M)
- Train trên dataset đầy đủ.
- Vấn đề:
  - Dữ liệu không đồng nhất (không toàn chuỗi).
  - Model gặp lỗi khi xử lý dữ liệu.

### 2. Train trên GPU 6090 (chi phí 14 đô)
- Fine-tune Qwen3 với toàn bộ dataset:
  - Loss tối thiểu: 0.359, không giảm thêm.
  - Kết quả eval: phân cụm kém.

### 3. Fine-tune Gamma 300M (2 epochs)
- Loss cao hơn Qwen gấp đôi nhưng eval tốt hơn.
- Biểu đồ loss cho thấy model không học được gì.

### Lí do
- Quy trình và code chưa được chuẩn bị kỹ.
- Chưa hiểu dữ liệu về content và khả năng hội tụ.
- Chưa tối ưu config, chưa giải thích được việc chiếm dụng VRAM khi full fine-tuning.
## Khó khăn và hướng giải quyết
- **Khó khăn:** Train hết toàn bộ dữ liệu về dataskin QA/data về bệnh án da liễu, model gặp khó khăn trong học biểu diễn.
- **Hướng giải quyết:** Cần đổi chiến lược training. Tạm dừng full fine-tune, chuyển sang fine-tune bằng LoRA để có kết quả nhanh hơn, tiết kiệm VRAM và thời gian, đồng thời cải thiện chất lượng embedding.

### 4. GPU A6000 Pro (3 cards)
- Fine-tune LoRA 2 epochs, batch size 8x8, thời gian ~1h, data (bỏ data về pubmed và scin trước khi train).
- Kết quả: Loss ổn định nhưng accuracy ~0.2.

### 5. Huấn luyện gần đây
- Train với 9 file dữ liệu (trừ PubMed và scin), PubMed làm test.
- Accuracy: 91% – 99.7%.
- Model: SentenceTransformer (Qwen/Qwen3-Embedding-0.6B) + LoRA + 4-bit quantization.
- Mục tiêu: Học biểu diễn tốt hơn cho QA pairs.
- Loss function: `MultipleNegativesRankingLoss` cho Information Retrieval / Semantic Search.



## Cách chạy file train, test
```bash
1. git clone https://github.com/VLAResearch/LLM_datasets.git
2. pip install -r requirements.txt
3. python training_lora_emb.py

# Chạy file test 
Cách chạy file test:
1. MODEL_PATH = "./results/best_model"
2. EVAL_DATA_PATH = "./LLM_datasets/pubmed_test.parquet"
3. python test.py

## Tổng kết
- Quá trình fine-tuning ban đầu thất bại chủ yếu do **thiếu hiểu biết sâu về dữ liệu** và **chiến lược huấn luyện chưa phù hợp**.  
- Việc chuyển sang **LoRA + 4-bit quantization** đã giúp **tối ưu tài nguyên GPU**, **rút ngắn thời gian huấn luyện**, và **cải thiện rõ rệt độ chính xác (91%–99.7%)**.  
- Kinh nghiệm rút ra: Cần **phân tích dữ liệu kỹ lưỡng**, **xây dựng quy trình thử nghiệm rõ ràng**, và **theo dõi loss/eval trong từng giai đoạn** để đạt kết quả ổn định và tránh lãng phí tài nguyên.  
- Trong giai đoạn tiếp theo, có thể mở rộng hướng nghiên cứu sang **domain adaptation** hoặc **multi-dataset fine-tuning** nhằm tăng khả năng tổng quát hóa của mô hình embedding.

