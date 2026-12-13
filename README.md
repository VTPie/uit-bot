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
| **LLM** | Sinh câu trả lời từ tài liệu tìm được |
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
├── knowledge/                 14 file PDF gốc
├── data/
│   ├── raw_md/                Markdown thô sau trích xuất / OCR
│   ├── processed/             Markdown đã soát tay, có metadata
│   ├── chunks.jsonl           Các đoạn văn bản + metadata
│   ├── train/                 Dữ liệu fine-tune embedding
│   └── eval/                  Bộ test (không commit)
├── artifacts/index/           Chỉ mục tìm kiếm (base/, finetuned/)
├── src/                       Code: trích xuất, chunking, build index, retriever, RAG, đánh giá
├── notebooks/                 Notebook fine-tune embedding (Colab / Kaggle)
├── configs/                   Cấu hình từng thí nghiệm và cấu hình production
├── results/                   Kết quả đánh giá
├── app.py                     Giao diện Gradio
└── requirements.txt
```

## 6. Các repo trên Hugging Face

| Repo | Loại | Nội dung |
|---|---|---|
| `phongvt/uit-embedding-ft` | Model | Embedding model đã fine-tune |
| `phongvt/uit-regulations` | Dataset | Các đoạn văn bản quy định đã xử lý kèm thông tin nguồn (văn bản, Điều, trang); chỉ mục tìm kiếm theo ngữ nghĩa và theo từ khóa; thông tin model đã dùng để tạo chỉ mục, giúp kiểm tra chỉ mục khớp với model |
| `phongvt/uit-bot` | Space | Ứng dụng Gradio: `app.py`, code serving, config, `requirements.txt` |

- Thứ tự đẩy lên: model, rồi build index bằng model đó và đẩy dataset, cuối cùng là Space.
- LLM (`Qwen/Qwen3-1.7B`) chạy ngay trong Space nên không cần API key. `HF_TOKEN` (khi repo model / dataset để private) đặt trong **Secrets** của Space, không đưa vào code.
- Không đẩy lên Hub: file `.env`, PDF gốc, checkpoint trung gian, bộ test.
