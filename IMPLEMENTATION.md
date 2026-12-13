# Các giai đoạn thực hiện

Tài liệu mô tả các giai đoạn xây dựng UIT Bot. Mỗi giai đoạn gồm **công việc**, **đầu ra** và **tiêu chí hoàn thành**. Kiến trúc tổng thể xem tại [README.md](README.md).

## Tổng quan

| # | Giai đoạn | Mục tiêu |
|---|---|---|
| 0 | Chuẩn bị môi trường | Có môi trường làm việc và các tài khoản cần thiết |
| 1 | Xử lý dữ liệu | Chuyển 14 file PDF thành Markdown sạch, đúng nội dung. Đây là giai đoạn quyết định chất lượng của cả hệ thống |
| 2 | Chunking | Chia văn bản thành các đoạn có ý nghĩa, đủ metadata để truy xuất và trích dẫn |
| 3 | RAG baseline | Có chatbot chạy được từ đầu đến cuối với embedding model gốc (chưa fine-tune) |
| 4 | Bộ đánh giá | Có thước đo khách quan **trước khi** fine-tune |
| 5 | Fine-tune embedding | Cải thiện khả năng truy xuất với câu hỏi kiểu sinh viên |
| 6 | Thí nghiệm và so sánh | Chứng minh đóng góp của từng thành phần |
| 7 | Triển khai | Demo công khai trên Hugging Face Spaces |

```
0 ─► 1 ─► 2 ─► 3 ─► 4 ─► 5 ─► 6 ─► 7
               │         ▲
               └─────────┘  (bộ đánh giá phải xong TRƯỚC khi fine-tune)
```

---

## Giai đoạn 0: Chuẩn bị môi trường

**Công việc**
- ✅ Tạo môi trường Python 3.12 bằng `uv venv` (thư mục `.venv/`) và cài `requirements.txt`.
- ✅ Tạo cấu trúc thư mục:
  ```
  uit-bot/
  ├── knowledge/                    14 file PDF gốc
  ├── data/
  │   ├── raw_md/                   Markdown thô sau trích xuất / OCR (chưa soát)
  │   ├── processed/                Markdown đã soát tay, có YAML metadata
  │   ├── chunks.jsonl              Các đoạn văn bản + metadata
  │   ├── train/                    train.jsonl, val.jsonl (fine-tune embedding)
  │   └── eval/                     test.jsonl (bộ test, không commit)
  ├── artifacts/
  │   └── index/
  │       ├── base/                 Chỉ mục build bằng model gốc
  │       └── finetuned/            Chỉ mục build bằng model fine-tune
  ├── src/
  │   ├── config.py                 Đọc file config + .env
  │   ├── extract.py                PDF → data/raw_md/
  │   ├── chunk.py                  data/processed/ → data/chunks.jsonl
  │   ├── build_index.py            chunks.jsonl → artifacts/index/<base|finetuned>/
  │   ├── retriever.py              Vector / BM25 / hybrid (dùng chung cho app và evaluate)
  │   ├── prompts.py                Prompt cho LLM
  │   ├── rag.py                    Chain LangChain
  │   ├── gen_train.py              Sinh dữ liệu fine-tune → data/train/
  │   └── evaluate.py               Đánh giá một config → results/
  ├── notebooks/
  │   └── finetune_embedding.ipynb  Fine-tune trên Colab / Kaggle
  ├── configs/                      Mỗi cấu hình thí nghiệm là một file YAML
  │   ├── baseline_vector.yaml      A. Vector, model gốc
  │   ├── baseline_bm25.yaml        B. BM25
  │   ├── baseline_hybrid.yaml      C. Hybrid, model gốc
  │   ├── finetuned_vector.yaml     D. Vector, model fine-tune
  │   ├── finetuned_hybrid.yaml     E. Hybrid, model fine-tune
  │   └── production.yaml           Cấu hình chạy trên HF Space
  ├── results/
  │   ├── <tên config>.json         Chỉ số của từng cấu hình
  │   ├── summary.md                Bảng so sánh các cấu hình
  │   └── errors/                   Các câu trả lời sai (không commit)
  ├── app.py                        Giao diện Gradio
  └── requirements.txt
  ```
- ✅ `.gitignore`: bỏ qua `.venv/`, `.env`, `data/eval/`, `results/errors/`, `artifacts/`, cache.
- ✅ Khởi tạo git (nhánh `main`).
- ✅ Tài khoản Hugging Face `phongvt`, `HF_TOKEN` (quyền write) lưu trong `.env`.
- ✅ Chọn embedding model gốc: `AITeamVN/Vietnamese_Embedding`.
- ✅ Chọn LLM: `Qwen/Qwen3-1.7B` chạy local bằng `transformers` (tắt chế độ thinking), đã điền vào phần `llm` của các file `configs/`. Không cần API key. HF Inference Providers không dùng được vì tài khoản không còn credit free (lỗi 402).
- Kiểm tra truy cập GPU trên Colab hoặc Kaggle (bật GPU T4, chạy `!nvidia-smi`).

**Quy ước:** mọi script nhận một file config làm tham số và đọc qua `src/config.py`, ví dụ `python -m src.evaluate configs/baseline_hybrid.yaml`. Muốn chạy thí nghiệm mới chỉ cần thêm file config, không sửa code.

**Đầu ra:** repo có khung thư mục, `requirements.txt`, `.gitignore`, `.env` (không commit).

**Tiêu chí hoàn thành:** chạy thử được LLM (`Qwen/Qwen3-1.7B`) và embedding model (`AITeamVN/Vietnamese_Embedding`) trên máy.

**Kết quả chạy thử (MacBook M1 Pro, 16 GB):**

| Model | Thiết bị | Kết quả |
|---|---|---|
| `AITeamVN/Vietnamese_Embedding` | GPU M1 (`mps`) | ✅ Load 11 giây, vector 1024 chiều, chạy được qua LangChain `HuggingFaceEmbeddings`. Thử 4 câu hỏi: đúng 3, sai câu viết không dấu |
| `Qwen/Qwen3-1.7B` | GPU M1 (`mps`) | ✅ Load 8 giây, khoảng 12–22 token/giây. Trả lời đúng, có trích dẫn, biết nói "không có thông tin" khi tài liệu không có |
| `Qwen/Qwen3-1.7B` | CPU | ✅ Khoảng 2,3 token/giây. HF Space free (2 vCPU) có thể còn chậm hơn, cần lưu ý ở Giai đoạn 7 |

**Lưu ý khi dùng Qwen3 với LangChain:** `ChatHuggingFace` không truyền được `enable_thinking=False`, nên model luôn "suy nghĩ" bằng tiếng Anh trước khi trả lời. Cách xử lý (đã thử, chạy đúng): tự dựng prompt bằng `tokenizer.apply_chat_template(..., enable_thinking=False)` rồi đưa vào `HuggingFacePipeline` trong chain LCEL. Chi tiết trong `src/rag.py`.

---

## Giai đoạn 1: Xử lý dữ liệu

### 1.1. Phân nhóm file

| Nhóm | File | Cách xử lý |
|---|---|---|
| Có text, ít bảng | 20 | Trích xuất trực tiếp |
| Có text, nhiều bảng | 4, 5 | Trích xuất, kiểm tra kỹ bảng |
| Có text + sơ đồ quy trình | 6, 7 | Trích xuất text; sơ đồ viết lại thành các bước |
| Hướng dẫn, đã xóa hình | 27 | Trích xuất trực tiếp phần chữ |
| Scan, văn bản thường | 28, 29, 36 | OCR |
| Scan, có bảng / biểu mẫu | 16, 17 | OCR (file 16 bỏ lớp text cũ bị lỗi) |
| Scan, trang xoay + sơ đồ quy trình | 19, 32, 38 | Xoay trang, OCR, viết lại sơ đồ |

### 1.2. Công việc
1. **Chọn công cụ OCR:** thử 2–3 công cụ (Docling, Marker, PaddleOCR, Tesseract `vie`, vision-LLM) trên cùng 2–3 trang mẫu. Chọn công cụ giữ dấu và số liệu tốt nhất.
2. **Xử lý trang xoay:** phát hiện hướng trang (ví dụ Tesseract OSD) và xoay về đúng chiều trước khi OCR.
3. **Trích xuất** toàn bộ file sang Markdown thô bằng `src/extract.py`, ghi vào `data/raw_md/`. Sau đó chép sang `data/processed/` để soát tay, nhờ vậy chạy lại `extract.py` không ghi đè lên phần đã sửa.
4. **Bảng:** chuyển sang Markdown table, kiểm tra không lệch cột.
5. **Sơ đồ quy trình:** viết lại thành văn bản theo mẫu:
   ```
   [Mô tả sơ đồ: Quy trình cảnh báo sinh viên]
   Bước 1 (Phòng ĐTĐH): ...
   Bước 2 (Khoa): ... Nếu ... thì chuyển sang Bước 4, ngược lại ...
   ```
6. **File 27 (hướng dẫn ĐKHP):** các ảnh chụp màn hình đã được xóa, chỉ cần trích xuất phần chữ. Dùng pdfplumber với `x_tolerance=1.5`, vì PyMuPDF đọc file này bị dính chữ (ví dụ "hệthống", "sẽtiến").
7. **Biểu mẫu phụ lục (file 7, 17):** chỉ giữ tên biểu mẫu, mục đích và người nộp. Không chép các ô trống.
8. **Soát tay theo checklist:**
   - [ ] Dấu tiếng Việt đúng
   - [ ] Con số đúng (điểm, tín chỉ, mức tiền, thời hạn, tỷ lệ %)
   - [ ] Số Chương / Điều / Khoản đúng thứ tự
   - [ ] Bảng đủ hàng, đủ cột
   - [ ] Bỏ phần không cần (header lặp, chữ ký, con dấu, "Nơi nhận")
9. **Thêm metadata YAML** vào đầu mỗi file: `doc_id`, `title`, `so_hieu`, `ngay_ban_hanh`, `doi_tuong`, `effective`, `thay_the` (nếu có).

**Đầu ra:** `data/raw_md/*.md` (bản thô), `data/processed/*.md` (14 file đã soát) và bảng ghi chú lỗi OCR thường gặp (dùng trong báo cáo).

**Tiêu chí hoàn thành:** đọc lại mỗi file Markdown thấy đầy đủ, đúng so với PDF gốc. Toàn bộ sơ đồ và bảng đã được chuyển đổi.

---

## Giai đoạn 2: Chunking

**Công việc**
1. Viết `src/chunk.py` đọc `data/processed/`, cắt theo tiêu đề `Chương`, `Điều N.`. Điều nào dài quá khoảng 400–500 từ thì cắt tiếp theo Khoản.
2. Thêm **đường dẫn ngữ cảnh** vào đầu mỗi chunk:
   `Quy định về Khóa luận tốt nghiệp > Chương II > Điều 5. ...`
3. Giữ nguyên bảng trong một chunk. Bảng quá dài thì cắt theo hàng và lặp lại dòng tiêu đề.
4. Mỗi phần mô tả sơ đồ là một chunk riêng, `content_type: diagram`.
5. Văn bản không chia theo Điều (file 16, 27) thì cắt theo mục hoặc theo bước.
6. Gán `chunk_id` ổn định, ví dụ `<doc_id>_d<dieu>_k<khoan>`.
7. Thống kê số chunk và độ dài trung bình, xem lại các chunk quá ngắn hoặc quá dài.

**Đầu ra:** `data/chunks.jsonl`

**Tiêu chí hoàn thành:** không có chunk nào cắt ngang câu, bảng hoặc sơ đồ; mọi chunk có đủ metadata.

---

## Giai đoạn 3: RAG baseline

**Công việc**
1. `src/build_index.py`: embed chunk bằng model gốc (`AITeamVN/Vietnamese_Embedding`, bản fine-tune tiếng Việt của `BAAI/bge-m3`), lưu FAISS. Build BM25 (chữ thường, có thể tách từ bằng `pyvi` / `underthesea`). Ghi `index_info.json` (model, revision, số chunk, mã băm của `chunks.jsonl`, ngày build).
   ```bash
   python -m src.build_index configs/baseline_hybrid.yaml    # → artifacts/index/base/
   ```
2. `src/retriever.py`: vector, BM25 và hybrid (`EnsembleRetriever`), đọc tham số từ file config. Khi load index, kiểm tra `index_info.json` khớp với model trong config.
3. `src/prompts.py`: prompt với các quy tắc:
   - chỉ trả lời dựa trên tài liệu được cung cấp;
   - luôn trích dẫn tên văn bản và Điều;
   - nói rõ khi tài liệu không có thông tin, gợi ý phòng ban liên hệ;
   - phân biệt đối tượng áp dụng (chương trình chuẩn, Tài năng, Tiên tiến, Song ngành…).
4. `src/rag.py`: ghép chain bằng LCEL. Dựng prompt bằng chat template của tokenizer với `enable_thinking=False`, không dùng `ChatHuggingFace`.
5. `app.py`: giao diện Gradio, hiển thị câu trả lời và nguồn. Chạy với `configs/baseline_hybrid.yaml`.
6. Thử bằng tay khoảng 20 câu hỏi, ghi lại lỗi.

**Đầu ra:** chatbot chạy được trên máy cá nhân.

**Tiêu chí hoàn thành:** hỏi một câu và nhận được câu trả lời có trích dẫn đúng văn bản.

---

## Giai đoạn 4: Bộ đánh giá

**Công việc**
1. Soạn **100–150 câu hỏi**, phủ đủ 14 văn bản. Mỗi câu gồm:
   ```json
   {"id": "q001", "question": "...", "gold_chunk_ids": ["..."], "type": "van_noi", "doc_id": "..."}
   ```
2. Phân bổ theo loại câu hỏi:

   | Loại | Tỷ lệ gợi ý | Ví dụ |
   |---|---|---|
   | Trang trọng | 20% | "Điều kiện để được làm khóa luận tốt nghiệp là gì?" |
   | Văn nói | 30% | "nợ tiếng anh có làm KLTN được ko" |
   | Viết tắt / không dấu | 15% | "dkhp xong muon huy lop thi lam sao" |
   | Tình huống | 25% | "em bị cảnh báo 2 lần rồi thì sao ạ" |
   | Ngoài phạm vi | 10% | "thư viện mở cửa mấy giờ" |

3. **Nguồn câu hỏi:** tự viết và xin câu hỏi thật từ sinh viên. **Không dùng LLM sinh câu hỏi cho bộ test.**
4. Viết `src/evaluate.py`:
   - Retrieval: Recall@1/3/5, MRR@10, tính chung và theo từng loại câu hỏi.
   - Câu trả lời: đúng/sai, trích dẫn đúng, từ chối đúng (chấm tay hoặc LLM-as-judge, có kiểm tra lại mẫu).
   - Ghi chỉ số vào `results/<tên config>.json`, các câu sai vào `results/errors/<tên config>.jsonl`.
5. Chạy đánh giá cho 3 cấu hình baseline:
   ```bash
   python -m src.evaluate configs/baseline_vector.yaml
   python -m src.evaluate configs/baseline_bm25.yaml
   python -m src.evaluate configs/baseline_hybrid.yaml
   ```
6. **Đóng băng bộ test**, không sửa trong suốt quá trình thí nghiệm.

**Đầu ra:** `data/eval/test.jsonl`, `src/evaluate.py`, `results/baseline_vector.json`, `results/baseline_bm25.json`, `results/baseline_hybrid.json`.

**Tiêu chí hoàn thành:** có bảng số liệu baseline cho cả 3 cấu hình.

---

## Giai đoạn 5: Fine-tune embedding

**Công việc**
1. **Sinh câu hỏi** (`src/gen_train.py`, ghi ra `data/train/train.jsonl` và `data/train/val.jsonl`): với mỗi chunk, nhờ LLM sinh 5–10 câu hỏi theo nhiều phong cách (trang trọng, văn nói, viết tắt, không dấu, tình huống). Qwen3-1.7B có thể sinh câu hỏi kém đa dạng; nếu vậy, chạy bước này trên Colab / Kaggle với model Qwen lớn hơn. Nếu dùng API bên ngoài, đọc điều khoản sử dụng trước khi dùng output để train.
2. **Lọc:** bỏ câu trùng, bỏ câu chép gần nguyên văn chunk, soát ngẫu nhiên khoảng 10%.
3. **Hard negatives:** dùng model gốc tìm top-k, chọn các chunk xếp hạng cao nhưng sai (`sentence_transformers.util.mine_hard_negatives`). Loại các false negative (chunk cũng chứa câu trả lời). Ưu tiên negative từ các văn bản dễ nhầm với nhau: KLTN và ĐATN; Tài năng, Tiên tiến và Song ngành.
4. **Chia tập** theo chunk: train / val. Bộ test của giai đoạn 4 để riêng hoàn toàn.
5. **Train** trên Colab / Kaggle bằng `notebooks/finetune_embedding.ipynb`. Notebook gồm 6 phần: cài đặt, tải dữ liệu, đo baseline, train, đánh giá, lưu model. Tham số gợi ý:

   | Tham số | Giá trị gợi ý |
   |---|---|
   | Loss | `MultipleNegativesRankingLoss` (dùng bản `Cached…` nếu thiếu VRAM) |
   | Epoch | 1–3 |
   | Learning rate | 1e-5 – 3e-5 |
   | Batch size | 16–64 |
   | Warmup | 10% |
   | `max_seq_length` | 512 |
   | Batch sampler | `NO_DUPLICATES` |
   | Evaluator | `InformationRetrievalEvaluator` trên tập val |

6. **Đánh giá** trên bộ test, so sánh theo từng loại câu hỏi. Kiểm tra câu hỏi trang trọng không bị kém đi.
7. Nếu chưa đạt: xem lại chất lượng dữ liệu (bước 1–3) trước khi chỉnh hyperparameter.
8. Push model lên Hugging Face Hub (`phongvt/uit-embedding-ft`) kèm model card.

**Đầu ra:** `data/train/train.jsonl`, `data/train/val.jsonl`, notebook đã chạy, model trên Hub.

**Tiêu chí hoàn thành:** model fine-tune có Recall@3 và MRR trên bộ test cao hơn model gốc, đặc biệt ở nhóm câu hỏi văn nói và viết tắt.

---

## Giai đoạn 6: Thí nghiệm và so sánh

**Công việc**
1. Build index bằng model fine-tune:
   ```bash
   python -m src.build_index configs/finetuned_hybrid.yaml   # → artifacts/index/finetuned/
   ```
2. Chạy đánh giá cho các cấu hình:

   | Cấu hình | Mô tả | File config |
   |---|---|---|
   | A | Vector (model gốc) | `baseline_vector.yaml` |
   | B | BM25 | `baseline_bm25.yaml` |
   | C | Hybrid (model gốc) | `baseline_hybrid.yaml` |
   | D | Vector (model fine-tune) | `finetuned_vector.yaml` |
   | E | Hybrid (model fine-tune) | `finetuned_hybrid.yaml` |
   | F | *(tùy chọn)* E + reranker | tạo thêm file config |
   | G | *(tùy chọn)* model nhỏ fine-tune so với model lớn chưa fine-tune | tạo thêm file config |

3. Lập bảng kết quả trong `results/summary.md`: Recall@1/3/5, MRR@10, theo loại câu hỏi, thời gian truy xuất trên CPU.
4. **Phân tích lỗi:** lấy các câu trả lời sai trong `results/errors/`, phân loại nguyên nhân:
   - lỗi dữ liệu (OCR, chunking);
   - lỗi truy xuất (không lấy đúng chunk);
   - lỗi sinh câu trả lời (lấy đúng chunk nhưng LLM trả lời sai);
   - nhầm văn bản (ví dụ trả lời theo quy định Tài năng cho câu hỏi về chương trình chuẩn).
5. Chọn cấu hình tốt nhất, cập nhật `configs/production.yaml` theo cấu hình đó.

**Đầu ra:** `results/*.json`, `results/summary.md`, phân tích lỗi, `configs/production.yaml` đã cập nhật.

**Tiêu chí hoàn thành:** có bảng so sánh đầy đủ và kết luận cấu hình dùng để triển khai.

---

## Giai đoạn 7: Triển khai

**Công việc**
1. **Model repo:** embedding model fine-tune (đã push ở giai đoạn 5).
2. **Dataset repo** (`phongvt/uit-regulations`): `data/chunks.jsonl` và nội dung `artifacts/index/finetuned/` (`faiss.index`, `faiss_meta.json`, `bm25.pkl`, `index_info.json`).
3. **Space repo** (`phongvt/uit-bot`): `app.py`, `src/config.py`, `src/retriever.py`, `src/prompts.py`, `src/rag.py`, `configs/production.yaml`, `requirements-space.txt` (chỉ các thư viện cần cho serving), `README.md` có YAML header (`sdk: gradio`). Khi khởi động, app tải index từ dataset repo về `artifacts/index/finetuned/`.
4. Thêm Secret `HF_TOKEN` trong Space nếu repo model / dataset để private. LLM chạy ngay trong Space nên không cần API key.
5. Khi khởi động, app kiểm tra `index_info.json` khớp với config.
6. Giao diện: câu trả lời, nguồn trích dẫn, câu hỏi gợi ý, dòng lưu ý *"Thông tin mang tính tham khảo, vui lòng xác nhận với phòng ban liên quan"*.
7. Thử trên Space: thời gian khởi động (tải embedding model và Qwen3-1.7B), thời gian trả lời của Qwen3-1.7B trên CPU. Nếu quá chậm, giảm `max_new_tokens` hoặc chuyển sang bản lượng tử hóa (GGUF, chạy bằng llama.cpp).

**Không đưa lên Hub:** `.env`, token, PDF gốc (trừ khi nhà trường cho phép), checkpoint trung gian, bộ test.

**Đầu ra:** link Space công khai.

**Tiêu chí hoàn thành:** người khác mở link, hỏi và nhận được câu trả lời có trích dẫn.

---

## Những lỗi thường gặp

| Lỗi | Hậu quả | Cách tránh |
|---|---|---|
| Bỏ qua bước soát dữ liệu | OCR sai một con số là chatbot trả lời sai | Soát theo checklist ở giai đoạn 1 |
| Chunk cố định theo số ký tự | Cắt ngang Điều, bảng, sơ đồ | Chunk theo cấu trúc văn bản |
| Bộ test do LLM sinh | Kết quả cao giả | Tự viết và lấy câu hỏi thật |
| Chia train/test ngẫu nhiên theo câu | Rò rỉ dữ liệu, kết quả cao giả | Chia theo chunk |
| Quên build lại index sau fine-tune | Tìm kiếm sai mà không báo lỗi | Kiểm tra `index_info.json` |
| Train quá nhiều epoch | Overfit vào dữ liệu sinh | 1–3 epoch, learning rate thấp |
| Không có baseline | Không chứng minh được fine-tune có tác dụng | Hoàn thành giai đoạn 4 trước giai đoạn 5 |
| Nhầm văn bản có đối tượng khác nhau | Trả lời sai đối tượng áp dụng | Metadata `doi_tuong` + quy tắc trong prompt |
