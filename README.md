# UIT Bot: Chatbot hỏi đáp quy định của Trường Đại học Công nghệ Thông tin

Chatbot trả lời câu hỏi của sinh viên về quy chế, quy định và quy trình đào tạo của Trường ĐH Công nghệ Thông tin (ĐHQG-HCM). Hệ thống dùng **RAG** (Retrieval-Augmented Generation) trên **LangChain**, kết hợp **fine-tune embedding model** để hiểu tốt hơn cách sinh viên đặt câu hỏi.

> Các giai đoạn thực hiện được mô tả chi tiết trong [IMPLEMENTATION.md](IMPLEMENTATION.md).

## 1. Mục tiêu

- Trả lời câu hỏi của sinh viên về quy chế, quy định, quy trình của trường.
- Mỗi câu trả lời có **trích dẫn nguồn** (tên văn bản, Điều, Khoản).
- Hiểu được câu hỏi văn nói, viết tắt, không dấu ("rớt môn thì sao", "dkhp", "kltn").
- Không bịa thông tin: nếu tài liệu không có thì nói rõ.
- Demo công khai miễn phí trên Hugging Face Spaces.

## 2. Những thành phần

| Thành phần | Vai trò |
|---|---|
| **RAG** | Tìm đoạn văn bản liên quan rồi đưa cho LLM trả lời |
| **Fine-tuning** | Fine-tune **embedding model** để tìm đúng tài liệu với câu hỏi kiểu sinh viên. Không dạy kiến thức cho model |
| **LangChain** | Ghép các bước của pipeline RAG |
| **Xử lý PDF** | Trích xuất text, OCR file scan, chuyển bảng và sơ đồ thành văn bản |
| **LLM** | Sinh câu trả lời từ tài liệu tìm được (Qwen3-4B lượng tử 4-bit, chạy bằng llama.cpp) |
| **Giao diện / Deploy** | Chat và demo online |

## 3. Kho dữ liệu

14 file PDF (153 trang) trong [`knowledge/`](knowledge/).

| File | Nội dung | Dạng |
|---|---|---|
| `4-quy-dinh-ve-he-tai-nang` | Quy định về đào tạo Chương trình Tài năng | Text |
| `5-quy-dinh-ve-ngoai-ngu` | Quy định về đào tạo ngoại ngữ đối với hệ đại học chính quy | Text |
| `6-quy-dinh-ve-kltn` | Quy định về khóa luận tốt nghiệp cho bậc đại học hệ chính quy | Text + sơ đồ |
| `7-quy-dinh-ve-thi-tap-trung` | Quy định về tổ chức thi tập trung | Text + bảng, sơ đồ |
| `16-quy-dinh-ve-hoc-phi` | Thông báo về thời điểm và mức thu học phí gia hạn | Scan |
| `17-quy-dinh-ve-ho-tro-cbkh` | Quy định về chính sách hỗ trợ công bố khoa học cho sinh viên, học viên cao học và nghiên cứu sinh | Scan |
| `19-quy-trinh-ve-nop-kltn` | Quy trình nộp khóa luận tốt nghiệp sau khi bảo vệ trước Hội đồng | Scan + sơ đồ |
| `20-quy-dinh-ve-he-tien-tien` | Quy định về đào tạo Chương trình Tiên tiến | Text |
| `27-quy-trinh-dkhp` | Hướng dẫn đăng ký học phần (phiên bản mới) | Text (đã xóa hình) |
| `28-quy-dinh-ve-dao-tao-song-nganh` | Quy định về đào tạo song ngành trình độ đại học hệ chính quy | Scan |
| `29-quy-dinh-ve-datn-doanh-nghiep` | Quy định về đồ án tốt nghiệp tại doanh nghiệp | Scan |
| `32-quy-trinh-canh-bao-sv` | Quy trình cảnh báo sinh viên về kết quả đăng ký học phần và kết quả học tập | Scan + sơ đồ |
| `36-quy-dinh-ve-datn` | Quy định về đồ án tốt nghiệp | Scan |
| `38-quy-trinh-xu-ly-hoc-vu` | Quy trình xử lý học vụ sinh viên hệ đại học chính quy | Scan + sơ đồ |

**Lưu ý:**
- 8 file scan cần OCR (một số trang bị xoay ngang). Bảng chuyển sang Markdown, sơ đồ viết lại thành các bước bằng lời.
- File `27-quy-trinh-dkhp` đã được xóa các ảnh chụp màn hình để đơn giản hóa, chỉ giữ phần chữ.

## 4. Kiến trúc hệ thống

```
OFFLINE
  PDF → Trích xuất / OCR → Markdown sạch → Chunk theo Điều → chunks.jsonl
                                                                 │
                       ┌─────────────────────────────────────────┤
                       ▼                                         ▼
          Fine-tune embedding model                 Build index
                       │                                         │
                       └──────────► Hugging Face Hub ◄───────────┘

ONLINE (Hugging Face Space)
  Câu hỏi → Hybrid search → Top-5 chunk
          → Prompt + context → LLM → Câu trả lời + nguồn
```

**Luồng xử lý một câu hỏi:**
1. Sinh viên nhập câu hỏi trên giao diện Gradio.
2. Embedding model (đã fine-tune) và BM25 tìm các đoạn văn bản liên quan.
3. Ghép các đoạn tìm được vào prompt, gửi cho LLM.
4. LLM trả lời dựa trên tài liệu, kèm trích dẫn nguồn.

## 5. Cấu trúc thư mục

```
uit-bot/
├── knowledge/                    14 file PDF gốc
├── data/
│   ├── raw_md/                   Markdown thô sau trích xuất / OCR (chưa soát)
│   ├── processed/                Markdown đã soát tay, có YAML metadata
│   ├── chunks.jsonl              Các đoạn văn bản + metadata
│   ├── smoke_questions.txt       20 câu hỏi chạy thử bằng tay (không phải bộ test)
│   ├── train/                    raw/ (câu hỏi thô) → train.jsonl, val.jsonl, stats.json, review_sample.csv
│   └── eval/                     test.csv (soạn / sửa) → test.jsonl (bộ test, không commit)
├── artifacts/
│   └── index/
│       ├── base/                 Chỉ mục build bằng model gốc (faiss.index, bm25.pkl, chunks.jsonl, index_info.json)
│       └── finetuned/            Chỉ mục build bằng model fine-tune
├── src/
│   ├── config.py                 Đọc file config + .env
│   ├── extract.py                PDF → data/raw_md/
│   ├── check_processed.py        Kiểm tra tự động data/processed/ sau khi soát tay
│   ├── chunk.py                  data/processed/ → data/chunks.jsonl
│   ├── build_index.py            chunks.jsonl → artifacts/index/<base|finetuned>/
│   ├── retriever.py              Vector / BM25 / hybrid (dùng chung cho app và evaluate)
│   ├── prompts.py                Prompt cho LLM
│   ├── rag.py                    Chain LangChain
│   ├── gen_train.py              Lọc câu hỏi, đào hard negative, chia train/val → data/train/
│   ├── label.py                  Tra chunk_id để gắn nhãn bộ test
│   ├── testset.py                Kiểm tra data/eval/test.csv → test.jsonl
│   └── evaluate.py               Đánh giá một config → results/
├── notebooks/
│   └── finetune_embedding.ipynb  Fine-tune trên Google Colab, push lên Hub
├── configs/                      Mỗi cấu hình thí nghiệm là một file YAML
│   ├── extract.yaml              Trích xuất PDF (cách xử lý từng file, OCR)
│   ├── check_processed.yaml      Kiểm tra processed/ (trang trống đã biết, cụm chữ bỏ qua)
│   ├── chunk.yaml                Chia chunk (max_words, min_words, dòng bỏ qua)
│   ├── gen_train.yaml            Chuẩn bị dữ liệu fine-tune (ngưỡng lọc, chia tập, hard negative)
│   ├── baseline_vector.yaml      A. Vector, model gốc
│   ├── baseline_bm25.yaml        B. BM25
│   ├── baseline_hybrid.yaml      C. Hybrid, model gốc
│   ├── baseline_hybrid_equal.yaml  C2. Hybrid, model gốc, trọng số [0.5, 0.5]
│   ├── baseline_hybrid_q4b.yaml  C3. Như C2, LLM Qwen3-4B 4-bit, prompt bản 2
│   ├── finetuned_vector.yaml     D. Vector, model fine-tune
│   ├── finetuned_hybrid.yaml     E. Hybrid, model fine-tune
│   ├── finetuned_hybrid_p2.yaml  E2. Như E, prompt bản 2
│   ├── finetuned_hybrid_q4b.yaml E3. Như E2, LLM Qwen3-4B 4-bit (llama.cpp)
│   ├── finetuned_hybrid_api.yaml E4. Như E3, LLM là service bên ngoài (chuẩn OpenAI, base_url + api_key)
│   ├── finetuned_hybrid_q4b_rr.yaml E5. Như E3, thêm reranker bge-reranker-v2-m3 và ngưỡng điểm (thí nghiệm)
│   └── production.yaml           Cấu hình chạy trên HF Space
├── results/
│   ├── <tên config>.json         Chỉ số của từng cấu hình
│   ├── summary.md                Bảng so sánh các cấu hình
│   ├── errors/                   Các câu truy xuất trượt (không commit)
│   └── answers/                  Câu trả lời để chấm tay (không commit)
├── app.py                        Giao diện Gradio
├── requirements.txt
├── .env                          HF_TOKEN, LLM_API_KEY… (không commit; mẫu ở .env.example)
├── .env.example                  Mẫu các biến môi trường cần đặt
└── .gitignore                    Bỏ qua .venv/, .env, data/eval/, results/errors/, results/answers/, artifacts/, .claude/, cache
```

## 6. Các repo trên Hugging Face

| Repo | Loại | Nội dung |
|---|---|---|
| `phongvt/uit-embedding-ft` | Model | Embedding model đã fine-tune |
| `phongvt/uit-regulations` | Dataset | Các đoạn văn bản quy định đã xử lý kèm thông tin nguồn (văn bản, Điều, trang); chỉ mục tìm kiếm theo ngữ nghĩa và theo từ khóa; thông tin model đã dùng để tạo chỉ mục, giúp kiểm tra chỉ mục khớp với model |
| `phongvt/uit-bot` | Space | Ứng dụng Gradio: `app.py`, code serving, config, `requirements.txt` |

- Thứ tự đẩy lên: model, rồi build index bằng model đó và đẩy dataset, cuối cùng là Space.
- LLM (`Qwen/Qwen3-4B` lượng tử 4-bit, GGUF, chạy bằng llama.cpp; chọn ở Giai đoạn 6) chạy ngay trong Space nên không cần API key. `HF_TOKEN` (khi repo model / dataset để private) đặt trong **Secrets** của Space, không đưa vào code.
- Không đẩy lên Hub: file `.env`, PDF gốc, checkpoint trung gian, bộ test.

### Dùng LLM qua service bên ngoài (tùy chọn)

`configs/finetuned_hybrid_api.yaml` (`provider: openai`) gọi bất kỳ service nào theo chuẩn OpenAI `POST {base_url}/chat/completions`: OpenAI, OpenRouter, Groq, vLLM, Ollama… Không cần cài thêm thư viện (gọi bằng `httpx`), có stream. Đặt trong `.env` (hoặc Secrets của Space), không ghi key vào file config:

```bash
LLM_BASE_URL=https://api.openai.com/v1    # vd. Ollama: http://localhost:11434/v1
LLM_API_KEY=...                           # để trống nếu service không cần key
LLM_MODEL=...
```

```bash
python app.py configs/finetuned_hybrid_api.yaml
```

Lưu ý: câu hỏi của người dùng và các đoạn quy định được gửi tới service đó. Kết quả với gpt-6-luna xem mục 7.

## 7. Kết quả đánh giá

Bộ test 120 câu (108 câu trong phạm vi, 12 câu ngoài phạm vi). Chi tiết và các thí nghiệm khác xem [IMPLEMENTATION.md](IMPLEMENTATION.md), Giai đoạn 6.

| Truy xuất | LLM | Đúng (%) | Trích dẫn đúng (%) | Từ chối đúng câu ngoài phạm vi (%) | Giây/câu |
|---|---|---|---|---|---|
| Không RAG | Qwen3-4B Q4 | 18,1 | 0 | 0 | 2,4 |
| Không RAG | gpt-6-luna | 15,7 | 0 | 62,5 | 4,8 |
| Retriever (BM25 + vector) + embedding gốc | Qwen3-4B Q4 | 71,3 | 81,5 | 54,2 | 9,2 |
| Retriever (BM25 + vector) + embedding fine-tune | Qwen3-4B Q4 | 75,0 | 87,0 | 58,3 | 8,8 |
| Retriever (BM25 + vector) + embedding fine-tune + reranker + ngưỡng từ chối | Qwen3-4B Q4 | 73,6 | 88,0 | 66,7 | 11,8 |
| Retriever (BM25 + vector) + embedding fine-tune | gpt-6-luna | **91,7** | **92,6** | **100** | 5,1 |

- Giây/câu của Qwen3-4B đo trên Mac (Metal); trên CPU 2 luồng như Space là 31–66 giây/câu. gpt-6-luna gọi qua API bên ngoài.
- Các dòng được chấm ở những đợt khác nhau; chênh dưới 2–3 điểm coi như ngang nhau.
- Reranker (`BAAI/bge-reranker-v2-m3`) chấm lại 10 chunk đầu của retriever, mỗi chunk một điểm liên quan từ 0 đến 1, rồi giữ 5 chunk điểm cao nhất. Ngưỡng từ chối là điểm tối thiểu 0,01: nếu chunk tốt nhất vẫn dưới ngưỡng, bot trả lời "Các văn bản hiện có không đề cập đến vấn đề này…" mà không gọi LLM.
- Thêm RAG tăng độ đúng hơn 50 điểm; fine-tune embedding tăng thêm khoảng 4 điểm và giảm nhầm văn bản; reranker cải thiện truy xuất nhưng không tăng độ đúng. Production dùng Qwen3-4B để chạy được ngay trong Space, không tốn phí theo lượt hỏi và không gửi câu hỏi của người dùng ra ngoài.
