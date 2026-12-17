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
- ✅ Tạo cấu trúc thư mục (xem [README.md, mục 5](README.md#5-cấu-trúc-thư-mục)).
- ✅ Khởi tạo git (nhánh `main`).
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
| Có text, nhiều bảng | 4, 5 | Trích xuất, kiểm tra kỹ bảng (file 4: trang 16–20; file 5: trang 3, 6, 7, 9, 10) |
| Có text + sơ đồ quy trình | 6, 7 | Trích xuất text; sơ đồ viết lại thành các bước. Sơ đồ file 6 trang 10–11 và file 7 trang 5, 10, 14, 17 là **ảnh chèn**, không có chữ, phải nhìn ảnh để viết lại. Sơ đồ file 6 trang 9 là hình vector, lấy được chữ nhưng các ô bị trộn thứ tự |
| Hướng dẫn, đã xóa hình | 27 | Trích xuất phần chữ bằng pdfplumber (xem bước 6 ở 1.2). Trang 2 và 7 trống |
| Scan, văn bản thường | 29, 36 | OCR |
| Scan, có bảng / biểu mẫu | 16, 17 | OCR. File 16 bỏ lớp text cũ (lỗi font, ví dụ `TRUONG D~I HQC`). File 17 trang 7–10 là biểu mẫu khổ ngang in xoay, cần xoay thêm 90° |
| Scan + sơ đồ quy trình | 19, 28, 32, 38 | OCR, viết lại sơ đồ. File 28 trang 9 là sơ đồ khổ ngang in xoay, cần xoay thêm 90° |

**Kết quả khảo sát (14/12/2026):** 14 file, 153 trang, trong đó 61 trang scan phải OCR (file 16, 17, 19, 28, 29, 32, 36, 38). Mọi file scan bằng máy RICOH (17, 19, 28, 29, 32, 36, 38) đều có cờ `/Rotate 270` ở tất cả các trang; pymupdf tự áp dụng cờ này khi render nên các trang đứng thẳng. Sau khi render, Tesseract OSD chỉ phát hiện 5 trang cần xoay thêm: file 17 trang 7–10 và file 28 trang 9.

### 1.2. Công việc
1. ✅ **Chọn công cụ OCR:** đã chốt **Docling + Apple Vision** (`OcrMacOptions`, ngôn ngữ `vi-VT`). Kết quả so sánh và lưu ý xem mục 1.3.
2. ✅ **Xử lý trang xoay:** render trang bằng pymupdf (tự áp dụng cờ `/Rotate` của PDF), sau đó chạy Tesseract OSD (`--psm 0`) trên ảnh và xoay thêm nếu OSD báo cần. Đã làm trong `src/extract.py`; khi chạy, script tự xoay đúng 5 trang như khảo sát ở 1.1 (file 17 trang 7–10, file 28 trang 9).
3. ✅ **Trích xuất** toàn bộ file sang Markdown thô bằng `src/extract.py`, ghi vào `data/raw_md/`. Script chỉ chép sang `data/processed/` những file chưa có ở đó, nên chạy lại không ghi đè phần đã soát tay.
   ```bash
   python -m src.extract configs/extract.yaml                        # cả 14 file, khoảng 75 giây trên M1 Pro
   python -m src.extract configs/extract.yaml --only 16 27           # chỉ chạy vài file
   python -m src.extract configs/extract.yaml --no-copy              # chạy thử, không chép sang processed/
   python -m src.extract configs/extract.yaml --overwrite-processed  # ghi đè processed/ (mất phần sửa tay)
   ```
   - Cách xử lý từng file khai báo trong `configs/extract.yaml`: `docling` (file có text; chỉ OCR vùng ảnh), `docling_ocr` (file scan; OCR toàn trang), `pdfplumber` (file 27).
   - Làm sạch tự động:
     - Chuẩn hóa NFC, bỏ số trang và header/footer lặp.
     - `Chương` thành `## Chương`, tên Điều thành `### Điều N.` (các Điều trong phần Quyết định ở đầu văn bản giữ là đoạn văn); heading khác do Docling nhận ra thành `####`.
     - Bỏ quốc hiệu, tiêu ngữ và tên cơ quan ở đầu văn bản ("ĐẠI HỌC QUỐC GIA TP.HCM", "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN", "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc"). Chỉ bỏ dòng khớp trọn vẹn, nên câu trong thân văn bản có nhắc tên Trường không bị ảnh hưởng.
     - Bỏ khối "Nơi nhận" và chữ ký (từ "Nơi nhận" hoặc "KT./TL. HIỆU TRƯỞNG" tới hết trang, nếu phần còn lại ngắn và không chứa Chương / Điều), kèm dòng tên người ký.
     - Bỏ chữ OCR từ con dấu: khối chữ trong ảnh quá ngắn (dưới 120 ký tự) hoặc ngắn mà chứa "HIỆU TRƯỞNG", "TRƯỞNG PHÒNG", "Đã ký".
     - Bỏ bảng mục lục (file 4, 5, 20, 28, 29, 36) và tiêu đề "MỤC LỤC" / "NỘI DUNG" ngay trước nó. Mục lục chỉ lặp tên Điều kèm số trang bản in, không có nội dung riêng, lại dễ được truy xuất thay cho Điều thật. Bảng bị coi là mục lục khi ít nhất 3 dòng và một nửa số dòng mở đầu bằng Chương / Điều / Phụ lục, đồng thời có dấu chấm dẫn hoặc số trang (ở ô riêng hoặc dính cuối ô). Tiêu đề so trên chữ bỏ dấu để bắt cả lỗi OCR như "MỌC LỤC".
   - Khi sửa script rồi chạy lại: chạy với `--no-copy`, so `processed/` với bản `raw_md/` cũ để biết file nào đã sửa tay. File chưa sửa thì chép đè; file đã sửa thì áp thay đổi trực tiếp lên `processed/` (sao lưu trước).
   - Mỗi trang bắt đầu bằng `<!-- page: N -->` để giữ số trang cho trích dẫn. Đầu file có YAML: `doc_id`, `source`, `method`, `ocr` (kèm phiên bản macOS), `rotated_pages`, `extracted_at`.
   - Chữ trong ảnh / sơ đồ: Docling OCR được nhưng không đưa vào Markdown, nên script lấy riêng, xếp theo hàng, đặt dưới nhãn `> [Hình: chữ OCR thô từ ảnh, cần viết lại thành các bước]`.
   - Kết quả kiểm tra: số Điều liên tục ở mọi văn bản chia theo Điều; 3 trang trống đều không mất nội dung (file 27 trang 2, 7 trống từ bản gốc; file 6 và 29 trang 13 có câu nối được Docling gộp lên trang trước).
4. ✅ **Bảng:** chuyển sang Markdown table, kiểm tra không lệch cột.
   - Bảng bị cắt qua hai trang được gộp thành một bảng (bỏ dòng tiêu đề lặp), dấu `<!-- page: N -->` của trang sau dời xuống ngay sau bảng. Đã gộp: file 4 (điểm ngoại ngữ, điểm bài báo khoa học), file 7 (4 bảng "Nội dung quy trình" và bảng lưu trữ ở Điều 21), file 16 (bảng mục 2.1), file 17 (Bảng 1, bảng phân công ở Điều 7), file 29 (Quy trình phối hợp).
   - Vì dời dấu trang nên file 7 trang 19 và file 29 trang 9 không còn nội dung riêng; hàng của bảng được trích dẫn theo trang bắt đầu bảng.
5. ✅ **Sơ đồ quy trình:** các sơ đồ dạng ảnh (khối `> [Hình: chữ OCR thô ...]`) được viết lại thành **bảng các bước** thay cho đoạn văn, nhìn ảnh gốc để chép:
   ```
   <!-- content_type: diagram -->

   **Lưu đồ quy trình nộp KLTN sau khi bảo vệ** (t: ngày bảo vệ KLTN; các mốc tính theo ngày)

   | Bước | Thời điểm | Đơn vị thực hiện | Công việc | Bước tiếp theo |
   |---|---|---|---|---|
   | Bắt đầu | t + 1 | SV | Bắt đầu quy trình | Bước 1 |
   | 1 | từ t + 1 | SV | Nộp KLTN | Bước 2a |
   | 2a | t + 1 đến trước t + 14 | GVHD | Kiểm tra, xác nhận KLTN | Xét "Đạt yêu cầu?" |
   | Rẽ nhánh | t + 1 đến trước t + 14 | GVHD | KLTN đạt yêu cầu? | Có: Bước 3. Không: Bước 2b |
   ```
   - Ô quyết định (hình thoi) thành hàng "Rẽ nhánh", ghi rõ nhánh Có / Không ở cột "Bước tiếp theo"; điểm đầu, cuối là "Bắt đầu", "Kết thúc".
   - Dòng in đậm đứng trước bảng ghi tên sơ đồ và ý nghĩa các mốc thời gian, lấy theo định nghĩa của chính văn bản (ví dụ file 28: t1, t2, t3).
   - Đã làm 12 sơ đồ: file 6 (3), file 7 (5; không có trục thời gian nên bỏ cột "Thời điểm", thời hạn xem bảng "Nội dung quy trình" ngay sau), file 19, 28, 29, 38 (mỗi file 1).
   - Sơ đồ dạng làn mà Docling đã ra đúng thành bảng (hàng là mốc thời gian, cột là đơn vị) thì giữ nguyên bảng: file 29 (phụ lục gia hạn), file 32 (mục IV, V).
6. ✅ **File 27 (hướng dẫn ĐKHP):** đã làm trong `src/extract.py` (hàm `fix_plumber_lines`). Các ảnh chụp màn hình đã được xóa, chỉ cần trích xuất phần chữ. Dùng pdfplumber với `x_tolerance=1.5`, vì PyMuPDF đọc file này bị dính chữ (ví dụ "hệthống", "sẽtiến", "ởngay"). pdfplumber tách chữ đúng nhưng đẩy ký hiệu đầu dòng `o` xuống một dòng riêng, nên cần một bước hậu xử lý để đưa nó về đầu dòng. Trang 2 và 7 trống.
7. ✅ **Biểu mẫu phụ lục:** không giữ nguyên biểu mẫu (ô trống, OCR sai nhiều, dễ lọt vào top-k), cũng không xóa hẳn (vẫn cần đoạn văn để trả lời "cần nộp giấy tờ gì", "mẫu nào do ai lập"). Thay mỗi biểu mẫu bằng một **thẻ**:
   ```
   ### Phụ lục 1. Đề xuất mức hỗ trợ công bố khoa học
   <!-- content_type: form -->

   - Người lập: Khoa (Trưởng Khoa ký). Gửi: Ban Giám hiệu, Phòng ĐTSĐH&KHCN.
   - Mục đích: ...
   - Nội dung: các cột / mục chính.
   - Bản gốc: trang 7.
   ```
   - Câu mang tính quy định trong biểu mẫu (hạn nộp, số bản, giấy tờ kèm theo, lưu ý) chép nguyên vào thẻ.
   - Giữ dấu `<!-- page: N -->` để trích dẫn đúng trang. Khi có `source_url` thì thêm link tới văn bản gốc.
   - ✅ File 17: Phụ lục 1–9 đã thay bằng thẻ, có đoạn tổng quan nêu mẫu nào do Khoa / Phòng lập và người học chỉ cần điền form trực tuyến.
   - File 7: "Phụ lục các biểu mẫu" đã là bảng mã, tên và link biểu mẫu, giữ nguyên.
   - **Không phải biểu mẫu, giữ đủ nội dung:** file 4 Phụ lục I (quy đổi thành tích) và Phụ lục II (danh sách cuộc thi); phụ lục quy trình của file 6, 28, 29 (viết lại theo bước 5).
8. ✅ **Soát tay theo checklist:**
   - [x] Dấu tiếng Việt đúng
   - [x] Con số đúng (điểm, tín chỉ, mức tiền, thời hạn, tỷ lệ %)
   - [x] Số Chương / Điều / Khoản đúng thứ tự
   - [x] Khoản / điểm con đúng chỗ: Docling dàn phẳng các cấp thành `- ` nhưng giữ nhãn `1.`, `a)`, nên chỉ cần thứ tự dòng đúng. File scan có thể đảo thứ tự (ví dụ file 28 Điều 5 ra thứ tự Khoản 1, 3, 2, 4, 5 và các điều kiện của Khoản 3 bị rải sau Khoản 2, 4). Không tự thụt lề.
   - [x] Bảng đủ hàng, đủ cột, đủ giá trị (ví dụ file 17 Bảng 1: cột Hạng mất số, hạng 6 mất mức 8 triệu). Bảng bị cắt qua hai trang thì gộp lại thành một bảng ở trang bắt đầu.
   - [x] Script đã bỏ đúng phần không cần (header lặp, quốc hiệu, chữ ký, con dấu, "Nơi nhận", mục lục) và không bỏ nhầm nội dung
   - [x] Thứ tự đoạn đúng (file scan đôi khi bị đảo, ví dụ file 16: mục "1. Đối tượng áp dụng" nằm trước câu dẫn "Phòng Kế hoạch Tài chính thông báo…")
   - [x] Heading đúng: heading `####` do Docling đoán chưa đáng tin (ví dụ file 28 tên Chương II bị cắt đôi); file 19 có `### Điều 3.` nhận nhầm từ phần Quyết định

   **Tiến độ soát tay:** xong cả 14 file (153/153 trang). Sau khi soát tay, chạy thêm một vòng kiểm tra tự động trên `data/processed/` và sửa các lỗi tìm được:
   - **Cấu trúc:** dấu trang đủ 1..N; số Chương / Điều liên tục; Khoản, điểm không đảo hay lặp số; bảng không lệch cột, không bị cắt qua trang; không còn khối `> [Hình: ...]`.
   - **Ký tự:** chuẩn NFC; không còn `&amp;`, `&lt;`, gạch mềm (U+00AD), ký tự vùng riêng (icon), dấu `−`.
   - **Chính tả:** mọi âm tiết có dấu đều đúng cấu trúc tiếng Việt (phụ âm đầu + vần, dấu thanh hợp với âm cuối p/t/c/ch); so các cặp từ cùng bộ chữ khác dấu (ví dụ "đổi với" / "đối với") rồi xem ngữ cảnh. Các con số, ngày tháng viết tay (số hiệu văn bản, ngày ký) đã đối chiếu ảnh gốc.
   - **Thứ tự dòng:** sửa 16 cặp dòng bị đảo ở file 28, 29, 32, 36, 38, đối chiếu ảnh gốc.

   Các kiểm tra trên gom trong `src/check_processed.py`. Chạy lại sau mỗi lần sửa tay `data/processed/`:
   ```bash
   python -m src.check_processed configs/check_processed.yaml            # cả 14 file; có LỖI thì thoát với mã 1
   python -m src.check_processed configs/check_processed.yaml --only 28  # chỉ vài file
   python -m src.check_processed configs/check_processed.yaml --review   # thêm danh sách cặp từ nghi nhầm dấu để xem tay
   ```
   - **LỖI** (chắc chắn sai): thiếu khóa YAML, dấu trang, trang trống, số Chương / Điều / Khoản / điểm, bảng lệch cột hoặc bị cắt qua trang, heading (rỗng, quá dài, giống câu hoặc công thức, thiếu dòng trống), ký tự lạ, âm tiết sai, hai dòng liền nhau đánh số ngược, mục số lẫn kiểu (`#### 3.` hoặc `#### 8.1.` là heading nhưng `4.` / `8.2.` ngay sau là dòng thường: chunk.py sẽ gán mục sau vào đường dẫn của mục trước), gạch đầu dòng cấp 2 bị OCR thành ký tự (`- o `).
   - **CẦN XEM** (nghi ngờ, không làm script thất bại): chữ lặp, ngoặc lệch, khoảng trắng thừa, khoảng trắng trước dấu câu.
   - Trang trống đã biết lý do, chữ lặp đúng nghĩa và lỗi có sẵn trong bản gốc khai báo trong `configs/check_processed.yaml` (`empty_pages_ok`, `ignore_phrases`).
   - Hiện tại: 14 file, 0 lỗi, 0 chỗ cần xem. Đã thử cài lỗi vào bản sao (mất dấu trang, sai âm tiết, nhảy số Điều, lệch cột, ký tự ẩn, đảo hai khoản…), script bắt được hết.

   **Quy ước sau khi soát** (Giai đoạn 2 dựa vào):
   - Điều 1, 2, 3 trong phần Quyết định ở đầu văn bản là dòng thường (`- Điều N.`), không phải `### Điều`.
   - Văn bản quy trình: mỗi bước chính là `#### Bước N: ...` (file 6, 19, 28, 29, 32, 38). Bước con (4a, 4b, 5a…) là đoạn văn thường dưới bước chính. Riêng file 7, Bước 1–5 nằm trong Khoản 3 Điều 16 (sau đó còn Khoản 4–8) nên giữ là dòng thường, không làm heading.
   - Công thức (`KQHT(i) = ...`, `Điểm KLTN = ...`) là dòng thường, không làm heading.
   - Viết dấu kiểu mới, thống nhất với phần còn lại (`khóa`, `xóa`).
   - **Lỗi có sẵn trong văn bản gốc, giữ nguyên:** file 5 dẫn "Bảng 6" (có lẽ là Bảng 5); file 7 "phải có có", "SV vi phạm vi phạm"; file 17 "chia đều có" (có lẽ là "cho"), "SCIMAGOR"; file 38 "VPCTTĐB" (nơi khác là VPCCTĐB).

   **Còn lại của Giai đoạn 1:** bảng ghi chú lỗi OCR thường gặp.
9. ✅ **Thêm metadata YAML** vào đầu mỗi file: `doc_id`, `title`, `so_hieu`, `ngay_ban_hanh`, `doi_tuong`, `effective`, `thay_the` (nếu có). `extract.py` đã điền sẵn `doc_id`, `source`, `method`, `ocr`, `pages`, `extracted_at`; các trường còn lại điền tay (đã điền cho cả 14 file, số hiệu và ngày đối chiếu ảnh gốc).
   ```yaml
   title: "Quy định Đồ án tốt nghiệp tại doanh nghiệp"
   so_hieu: "697/QĐ-ĐHCNTT"
   ngay_ban_hanh: "2024-07-12"
   effective: "2024-07-12"
   doi_tuong: "Sinh viên học chương trình đào tạo có học phần Đồ án tốt nghiệp tại doanh nghiệp (ĐATNDN); ..."
   thay_the:
     - "244/QĐ-ĐHCNTT ngày 22/03/2024: Quy định Thực tập tốt nghiệp tại doanh nghiệp"
   ghi_chu: "Phụ lục quy trình gia hạn ghi áp dụng từ HK1 2024-2025; ..."
   ```
   - `title`: tên văn bản được ban hành (tên Quy định / Quy trình, không phải "Quyết định về việc ban hành…"), bỏ đuôi "của Trường Đại học Công nghệ Thông tin". Dùng làm đầu đường dẫn ngữ cảnh ở Giai đoạn 2.
   - `so_hieu`: số hiệu của văn bản ban hành, bỏ khoảng trắng (`1032 /QĐ-ĐHCNTT` thành `1032/QĐ-ĐHCNTT`). File 27 không có số hiệu: `null`.
   - `ngay_ban_hanh`: ngày ký, dạng `YYYY-MM-DD` (file 27 chỉ có tháng: `2023-08`).
   - `effective`: bằng ngày ký nếu văn bản ghi "có hiệu lực kể từ ngày ký"; ghi theo học kỳ nếu văn bản ghi như vậy (file 4: `HK1 2026-2027`, file 20: `HK2 2025-2026`).
   - `doi_tuong`: tóm tắt mục đối tượng / phạm vi áp dụng, kèm khóa tuyển nếu văn bản giới hạn (file 5: từ khóa 2026; file 20: từ khóa 2023; file 36: từ khóa 2024).
   - `thay_the`: danh sách văn bản bị thay thế, ghi số hiệu, ngày và tên; `[]` nếu không có. Hiện chỉ file 17 (thay 561/QĐ-ĐHCNTT) và file 29 (thay 244/QĐ-ĐHCNTT, quy định Thực tập tốt nghiệp tại doanh nghiệp). Các câu chung chung như "các quy định trước đây trái với quy định này đều bãi bỏ" không ghi vào đây.
   - `ghi_chu` (tùy chọn): điều cần biết khi trích dẫn, ví dụ ngày áp dụng của phụ lục khác ngày hiệu lực (file 19, 29), văn bản ghi năm không thống nhất (file 28), không có trang Quyết định (file 6).
   - Chưa có `source_url` (link văn bản gốc trên daa.uit.edu.vn); thêm khi có link.

**Đầu ra:** `data/raw_md/*.md` (bản thô), `data/processed/*.md` (14 file đã soát) và bảng ghi chú lỗi OCR thường gặp (dùng trong báo cáo).

**Tiêu chí hoàn thành:** đọc lại mỗi file Markdown thấy đầy đủ, đúng so với PDF gốc. Toàn bộ sơ đồ và bảng đã được chuyển đổi.

### 1.3. Chọn công cụ OCR (14/12/2026)

**Cách thử:** 6 cấu hình trên 3 trang mẫu, render 300 dpi:

| Trang mẫu | Đặc điểm |
|---|---|
| A: file 36, trang 1 | Văn bản thường, nhiều số hiệu và ngày tháng |
| B: file 16, trang 1 | 2 bảng, trong đó 1 bảng có ô gộp |
| C: file 32, trang 3 | Sơ đồ quy trình dạng làn (swimlane) |

Bản chuẩn được chép tay từ ảnh, không tính phần chữ viết tay (số hiệu, ngày ký). Hai thước đo:
- **Từ đúng:** F1 theo từ, không xét thứ tự; phản ánh lỗi dấu và lỗi chữ.
- **Số/mã đúng:** số mục giữ đúng y nguyên trong danh sách con số, ngày tháng, mã văn bản, tỷ lệ %.

**Kết quả:**

| Công cụ | Từ đúng (A / B / C) | Số/mã đúng (A / B / C) | Bảng | Sơ đồ |
|---|---|---|---|---|
| **Docling + Apple Vision** | 0,97 / 0,91\* / 0,96 | **12/13 · 39/39 · 13/13** | ✅ Đúng cả bảng gộp ô | ✅ Thành bảng: hàng là mốc thời gian, cột là đơn vị |
| Apple Vision (chạy riêng) | 0,95 / 0,96 / 0,98 | 13/13 · 36/39 · 13/13 | ❌ Chỉ có các dòng chữ | Chỉ có các dòng chữ |
| Marker | 0,94 / 0,93 / 0,93 | 12/13 · 36/39 · 9/13 | ⚠️ Bảng đơn đúng, bảng gộp ô bị vỡ | ❌ Vỡ |
| Tesseract `vie` (psm 3) | 0,93 / 0,87 / 0,83 | 8/13 · 28/39 · 10/13 | ❌ | ❌ Nhiều ký tự rác |
| Docling + Tesseract | 0,93 / 0,82 / 0,75 | 6/13 · 28/39 · 7/13 | ⚠️ | ⚠️ |
| Tesseract `vie` (psm 6) | 0,89 / 0,75 / 0,84 | 11/13 · 15/39 · 9/13 | ❌ | ❌ |

\* Điểm thấp hơn thực tế vì Docling chép nội dung ô gộp vào từng ô con nên bị tính là thừa từ. Với RAG, cách này lại có lợi vì mỗi hàng của bảng tự đủ nghĩa.

**Lỗi còn lại của Docling + Apple Vision** (cần bắt khi soát tay): sai dấu (`TRƯƠNG` → TRƯỜNG, `kế từ` → kể từ, `chê` → chế, `Kêt` → Kết), `P.DTĐH` → P.ĐTĐH, chữ viết tay đọc sai (`2H1`), đảo thứ tự đoạn (đoạn "2.1" nằm trước bảng thứ nhất; tiêu đề "Bước 1" nằm sau đoạn diễn giải của nó). Ngược lại, Tesseract sai ngay ở số hiệu văn bản: `134/2006/QĐ-TT`, `86 7/9Đ-DHQG`, `I7`, `546/QĐð`.

**Tốc độ:** khoảng 1–3 giây mỗi trang trên M1 Pro.

**Chưa thử:** PaddleOCR, EasyOCR (Docling + Apple Vision đã đủ tốt) và vision-LLM (để dành làm phương án dự phòng cho các sơ đồ là ảnh chèn trong file 6, 7).

**Lưu ý: Apple Vision chỉ chạy trên macOS.**
- Không ảnh hưởng Giai đoạn 2–7: các giai đoạn sau chỉ đọc `data/processed/` và `chunks.jsonl`, HF Space không chạy OCR.
- Ảnh hưởng: không tái lập đúng kết quả OCR trên Linux / Windows / Colab; thêm văn bản mới cần máy Mac; kết quả có thể thay đổi nhẹ theo phiên bản macOS; Apple Vision là phần mềm đóng nên báo cáo chỉ ghi được phiên bản macOS.
- Cách giảm rủi ro:
  - Commit cả `data/raw_md/` để ai cũng xem được đầu ra OCR gốc.
  - Cho chọn công cụ OCR qua config (`ocr_engine: ocrmac | tesseract`); không có macOS thì `extract.py` chuyển sang Tesseract và in cảnh báo.
  - Ghi nguồn gốc vào metadata mỗi file, ví dụ `ocr: docling+ocrmac, macOS 27.2`.
  - Trong `requirements.txt`, khai báo `ocrmac; sys_platform == "darwin"` để cài trên Linux / Colab không bị lỗi.

---

## Giai đoạn 2: Chunking

**Trạng thái:** ✅ xong (15/12/2026). `src/chunk.py` + `configs/chunk.yaml`, kết quả 223 chunk trong `data/chunks.jsonl`.

```bash
python -m src.chunk configs/chunk.yaml                    # chạy check_processed trước, có LỖI thì dừng; ghi data/chunks.jsonl
python -m src.chunk configs/chunk.yaml --only 28 --show   # in chunk của vài file để soát (không ghi file)
```

**Công việc**
1. ✅ `src/chunk.py` dựng **cây mục** từ heading rồi cắt theo cây:
   - Cấp: Phần (Quyết định ban hành / Chương / Phụ lục / Danh mục từ viết tắt) > Điều (`### Điều N.`) hoặc biểu mẫu (`### Phụ lục N.`) > mục La Mã (`#### I.`) > mục số (`#### 1.`, `#### 8.1.`) > mục chữ (`#### a.`) > `#### Bước N`. Heading phụ đề nằm ngay dưới heading chính được gộp vào (`## Chương I` + `#### NHỮNG QUY ĐỊNH CHUNG`, `#### Phụ lục` + `#### QUY TRÌNH Gia hạn…`).
   - **Không gộp** hai Điều, hai Chương, hai phụ lục, hai biểu mẫu vào một chunk; Điều ngắn (36 từ) vẫn là một chunk.
   - Mục ngắn hơn `max_words` (450 từ, không tính đường dẫn ngữ cảnh) là một chunk. Dài hơn thì cắt theo mục con; các mục con ngắn liền nhau được gộp cho đều độ dài (ví dụ `I. Mục đích` + `II. Phạm vi` + `III. Giải thích từ ngữ`, hoặc `Bước 3` – `Bước 5`). Đoạn không có mục con thì cắt theo Khoản (`1.`) / Bước, rồi điểm (`a)`), rồi theo câu. Phần ngắn hơn `min_words` đứng trước một mục dài được gộp vào mục đó.
   - Phần **Quyết định ban hành** (quốc hiệu, số hiệu, căn cứ, Điều 1–3) là một chunk `content_type: decision`: trả lời được "văn bản nào thay thế", "có hiệu lực từ khi nào".
   - Bỏ dòng "(Ban hành kèm theo Quyết định số …)" ở đầu quy định / phụ lục (đã có trong metadata; file 28 còn ghi sai năm 2023). Quốc hiệu của văn bản không có trang Quyết định (file 6, 16) cũng bỏ.
   - Kiểm tra trong script: mọi dòng nội dung nằm trong đúng một chunk (không mất, không lặp); `chunk_id` không trùng. Đã thử bỏ một chunk, script báo lỗi.
2. ✅ **Đường dẫn ngữ cảnh** ở dòng đầu mỗi chunk, bắt đầu bằng `title`: `Quy định đào tạo ngoại ngữ … > Chương II. … > Điều 13. …`. Mỗi chunk mang `so_hieu`, `ngay_ban_hanh`, `effective`, `thay_the`, `doi_tuong`, `source`.
3. ✅ **Bảng** nằm trọn trong một chunk (bảng dài hơn `max_words` sẽ cắt theo hàng và lặp dòng tiêu đề; hiện chưa bảng nào phải cắt). Khoảng trắng đệm trong bảng được bỏ khi ghi chunk để đỡ tốn token.
4. ✅ **Sơ đồ**: 12 chunk `content_type: diagram` (marker + tên in đậm + bảng các bước). Đường dẫn lấy đến cấp Điều / mục La Mã / phụ lục rồi thêm tên sơ đồ, không theo heading `Bước` gần nhất (file 28: `PHỤ LỤC 1 > Lưu đồ quy trình đăng ký…`). Mục chỉ chứa sơ đồ (`#### 2. Sơ đồ tóm tắt`) không để lại heading trơ trọi trong chunk chữ; dòng thường kiểu `1. Lưu đồ quy trình`, `2. Sơ đồ tóm tắt:` nằm ngay trên sơ đồ cũng bỏ (sơ đồ đã có tên in đậm).
5. ✅ **Văn bản không chia theo Điều** (16, 19, 27, 32, 38) và phụ lục quy trình (6, 28, 29): theo mục / bước như trên; bước con (4a, 5b…) đi cùng bước chính. File 27 ngắn (360 từ) nên là một chunk; file 16 hai chunk.
6. ✅ **`chunk_id`** dựng từ đường dẫn: `<doc_id>_d4_k3-k6` (Điều 4, Khoản 3–6), `_pl1_s2_b3-b5` (Phụ lục 1, mục 2, Bước 3–5), `_miv_sodo1` (sơ đồ trong mục IV), `_qd` (Quyết định ban hành), `_phuluc1_pl3` (biểu mẫu Phụ lục 3 của file 17); `p1`, `p2` khi phần cắt ra không bắt đầu bằng Khoản / Bước. Id ổn định khi dữ liệu và `max_words` không đổi; **đổi `max_words` thì id các chunk bị cắt sẽ đổi**, nên bộ test (Giai đoạn 4) nên ghi nhãn theo `doc_id` + Điều / trang thay vì `chunk_id`.
7. ✅ **Thống kê** (script in sau mỗi lần chạy):

   | | |
   |---|---|
   | Số chunk | 223: 191 chữ, 11 Quyết định ban hành (file 6, 16, 27 không có), 12 sơ đồ, 9 biểu mẫu (file 17) |
   | Số từ / chunk (kể cả đường dẫn) | min 36, p10 68, trung vị 208, TB 220, p90 382, max 485 |
   | Chunk ngắn nhất | file 7 Điều 26 (36 từ), file 36 Điều 10 (38 từ): Điều chỉ có 1–2 câu, giữ nguyên |

   485 từ tiếng Việt khoảng 700 token, thấp hơn nhiều so với giới hạn của bge-m3 (8192), nên không bị cắt khi embedding.

**Định dạng một dòng trong `chunks.jsonl`:**
```json
{"chunk_id": "5-quy-dinh-ve-ngoai-ngu_d4_k3-k6", "doc_id": "5-quy-dinh-ve-ngoai-ngu",
 "title": "Quy định đào tạo ngoại ngữ đối với hệ đại học chính quy", "so_hieu": "956/QĐ-ĐHCNTT",
 "ngay_ban_hanh": "2026-08-10", "effective": "2026-08-10", "thay_the": [], "doi_tuong": "...", "source": "knowledge/5-quy-dinh-ve-ngoai-ngu.pdf",
 "content_type": "text", "path": ["Quy định đào tạo ngoại ngữ …", "Chương II. …", "Điều 4. …"], "context": "Quy định … > Chương II. … > Điều 4. …",
 "page_start": 4, "page_end": 4, "has_table": false, "n_words": 357,
 "text": "<context>\n\n<nội dung>"}
```
`text` (đường dẫn + nội dung) là phần đưa vào embedding và BM25; `page_start` dùng để trích dẫn trang.

**Đầu ra:** `data/chunks.jsonl`

**Tiêu chí hoàn thành:** không có chunk nào cắt ngang câu, bảng hoặc sơ đồ; mọi chunk có đủ metadata. ✅ Đã kiểm: các chỗ cắt đều nằm ở ranh giới Khoản / Bước / mục; chunk nào kết thúc không có dấu câu đều là cuối mục (ví dụ dòng cuối danh mục viết tắt "- SV: Sinh viên").

**Soát lại (15/12/2026).** Đối chiếu `chunks.jsonl` với `processed/` bằng một script độc lập với `chunk.py` (mỗi dòng của chunk tìm về dòng nguồn): không có dòng lạ, không mất dòng (ngoài các dòng bỏ có chủ ý: quốc hiệu file 16, tên Chương file 6 đã ghép vào tiêu đề, dòng tên sơ đồ), số trang khớp, Điều trong đường dẫn khớp Điều của nội dung, thứ tự dòng giữ nguyên, bảng đủ cột. Đọc lại 56 chunk bị cắt / gộp. Đã sửa:
- `processed/` có 3 chỗ mục số lẫn kiểu làm sai đường dẫn: file 5 Điều 11 (Khoản 4 "Việt - Nhật" bị gán vào "3. Đối với sinh viên CTTT") và file 4 Phụ lục I ("2. Công thức tính ĐTBTT" bị gán vào "1. Nguyên tắc chung"): tách thành `#### 4.` / `#### 2.`; file 36 Điều 1: `#### 2. Mục đích` hạ thành dòng thường như các Khoản 1, 3, 4. Thêm luật kiểm tra tương ứng vào `check_processed.py`.
- `chunk.py` bỏ dòng tên sơ đồ trơ trọi trong chunk chữ (file 7, 19, 29).
- File 28 Phụ lục 1: bản gốc ghi "Xem hình ở trang 7." theo số trang in của văn bản; đã sửa thành "trang 9" (trang của file PDF, cũng là số trang chunk dùng để trích dẫn) để bot không dẫn nhầm.
- Điều 12 của file 29 và 36 giống hệt nhau (hai văn bản cùng mẫu), không phải lỗi.

---

## Giai đoạn 3: RAG baseline ✅ (15/12/2026)

**Chạy**
```bash
python -m src.build_index configs/baseline_hybrid.yaml        # → artifacts/index/base/ (khoảng 35 giây trên M1)
python -m src.rag configs/baseline_hybrid.yaml "câu hỏi"       # hỏi từ dòng lệnh
python -m src.rag configs/baseline_hybrid.yaml -f data/smoke_questions.txt --out <file>.jsonl
python -m src.rag configs/baseline_bm25.yaml --no-llm "câu hỏi"  # chỉ xem truy xuất
python app.py configs/baseline_hybrid.yaml                     # giao diện ở http://localhost:7860
```

**Công việc**
1. ✅ `src/build_index.py`:
   - **BM25** (`rank_bm25`, k1 = 1.5, b = 0.75). Token gồm: âm tiết viết thường; cặp âm tiết liền nhau (bắt từ ghép như `khóa_luận`, thay cho tách từ bằng `pyvi` / `underthesea`, không thêm thư viện); bản bỏ dấu của mọi token, để câu gõ không dấu vẫn khớp.
   - **FAISS** `IndexFlatIP` trên vector đã chuẩn hóa (tích vô hướng = cosine): 223 vector 1024 chiều. Đo bằng tokenizer thật của model: trung bình 302 token / chunk, dài nhất 884 (giới hạn 8192).
   - **`index_info.json`**: model, revision (commit trên HF), số chunk, sha256 của `chunks.jsonl`, tham số BM25, ngày build. Thư mục index có bản chép `chunks.jsonl` để tự đủ khi đưa lên Hub.
   - Config không có `embedding` (`baseline_bm25`) chỉ build BM25 và giữ phần vector đã có nếu chunks không đổi.
2. ✅ `src/retriever.py`: vector, BM25, hybrid (`EnsembleRetriever`: RRF có trọng số, gộp theo `chunk_id`). Khi load: kiểm tra sha256 chunks của index; model của index phải khớp config, lệch thì báo lỗi và yêu cầu build lại; cảnh báo nếu `data/chunks.jsonl` đã đổi sau lần build. `search(q, k)` lấy số chunk tùy ý (dùng cho evaluate).
   - **Lỗi đã gặp:** segfault (mã 139) khi nạp Qwen3 sau khi đã dùng FAISS. Nguyên nhân: `faiss-cpu` và `torch` mỗi bên mang một bản `libomp.dylib`; faiss nạp trước thì torch hỏng. Cách xử lý: luôn import torch trước faiss (`import_faiss()` trong `retriever.py`).
3. ✅ `src/prompts.py`: system prompt 5 quy tắc. Mỗi tài liệu đưa vào prompt có tên văn bản, số hiệu, ngày ban hành / hiệu lực, dòng `Áp dụng cho` (từ `doi_tuong`), `Vị trí`, và dòng `Trích dẫn` dựng sẵn (tên văn bản + Điều / Phụ lục / mục) để model chép lại thay vì tự đặt số Điều. Câu hỏi đặt cả trước và sau phần tài liệu.
4. ✅ `src/rag.py`: chain LCEL `{docs: retriever, question} | assign(answer = prompt | llm | parser)`, trả về cả câu trả lời lẫn các chunk. Prompt dựng bằng chat template với `enable_thinking=False`. Tham số sinh đặt trong `generation_config` của model (`temperature` ≤ 0 thì sinh greedy). Có `invoke` và `stream`.
5. ✅ `app.py`: Gradio. Câu trả lời hiện dần; danh sách nguồn (văn bản, số hiệu, Điều, khoản / bước, trang); câu hỏi gợi ý; dòng lưu ý. Mỗi câu hỏi được trả lời độc lập, chưa dùng lịch sử hội thoại.
6. ✅ Thử 20 câu hỏi (`data/smoke_questions.txt`: 18 câu trong phạm vi, phủ 14 văn bản, và 2 câu ngoài phạm vi). Bộ câu này do Claude soạn để chạy thử, **không dùng làm bộ test** của Giai đoạn 4.

**Kết quả chạy thử** (`baseline_hybrid`, MacBook M1 Pro, `mps`): nạp 2 model khoảng 20 giây; mỗi câu 2–20 giây (câu đầu tiên khoảng 45 giây do khởi động). Chấm tay theo văn bản gốc:

| Lượt | Đúng nội dung (18 câu trong phạm vi) | Ngoài phạm vi (2 câu) | Lỗi chính |
|---|---|---|---|
| Prompt v1 | 9 | 2 từ chối đúng | 8 câu trả lời đúng vẫn bị chèn câu "Các văn bản hiện có không đề cập…"; chép lại câu hỏi; tự đặt số Điều cho các quy trình không chia Điều |
| Prompt v2 (hiện tại) | 11 | 2 từ chối đúng | Hết chèn câu từ chối, trích dẫn đúng văn bản và Điều. Các lỗi còn lại ở bảng dưới |

**Lỗi còn lại** (đầu vào cho Giai đoạn 4–6):

| Loại | Câu hỏi | Mô tả |
|---|---|---|
| Lẫn đối tượng | điều kiện làm KLTN; nợ tiếng Anh có làm KLTN; bị cảnh báo 2 lần | Dùng quy định riêng của CTTT hoặc song ngành như quy định chung, không ghi "Đối với sinh viên …" dù prompt yêu cầu |
| Đọc sai bảng | bài báo hội nghị được hỗ trợ bao nhiêu | Trả lời 6 triệu. Đúng: A* 25, A 20, B 6, C 4, Scopus 2 triệu (Điều 4, Bảng 1) |
| Suy luận | dùng điện thoại khi thi | Đúng là đình chỉ thi, điểm 0 (Điều 23: "sử dụng phương tiện kỹ thuật thu, phát, truyền tin…"); bot kể cả 3 mức xử lý |
| Nhầm vai trò | CVHT làm gì khi SV bị cảnh báo | Kể các bước của Khoa, P.CTSV thay vì Bước 2 của CVHT |
| Truy xuất | "chuan dau ra ngoai ngu de xet tot nghiep la gi" (không dấu) | Vector trượt cả top-5, bot bịa nội dung. Riêng BM25 lấy đúng văn bản Ngoại ngữ |
| Định dạng | buộc thôi học có báo phụ huynh không; khóa luận viết bằng tiếng Anh | Đôi khi vẫn chép lại câu hỏi |

**Trọng số hybrid:** với `weights: [0.6, 0.4]` và RRF `c = 60`, chunk hạng 10 của vector được 0,6/70 ≈ 0,0086 điểm, cao hơn chunk hạng 1 của BM25 (0,4/61 ≈ 0,0066). Do đó top-5 hybrid luôn nằm trong top-10 của vector; BM25 chỉ đổi thứ tự. Đo trên 20 câu: 0/100 chunk trong top-5 đến riêng từ BM25; với `[0.5, 0.5]` là 8/100. Đã thêm `configs/baseline_hybrid_equal.yaml` (trọng số `[0.5, 0.5]`, dùng chung index `base`) để Giai đoạn 4 so sánh.

**Sửa dữ liệu trong lúc chạy thử:** file 20 có mục `8.2.`, `13.2.` là dòng thường trong khi `8.1.`, `13.1.` là heading, nên đã đổi thành `####`; 10 dòng `- o ` (gạch đầu dòng cấp 2 bị OCR thành chữ "o", file 4 và 20) đổi thành `+ `. `check_processed.py` thêm 2 luật tương ứng (mục số dạng `8.1.` lẫn kiểu; ký hiệu gạch đầu dòng bị OCR thành ký tự).

**Lưu ý**
- `temperature: 0.1` có lấy mẫu, nên cùng một câu hỏi có thể ra câu trả lời khác nhau giữa các lần chạy. Khi chấm câu trả lời ở Giai đoạn 4 nên dùng `temperature: 0` (greedy) để kết quả lặp lại được.
- Hướng có thể thử ở Giai đoạn 6: bật `enable_thinking` (chậm hơn, có thể đọc bảng và suy luận tốt hơn), model lớn hơn (Qwen3-4B), reranker.

**Tiêu chí hoàn thành:** hỏi một câu và nhận được câu trả lời có trích dẫn đúng văn bản. ✅ Ví dụ: "Đi thi trễ bao nhiêu phút thì không được vào phòng thi?" → 15 phút (Quy định tổ chức thi các môn học hệ đại học chính quy, Điều 13).

---

## Giai đoạn 4: Bộ đánh giá ✅ (15/12/2026)

**Chạy**
```bash
python -m src.label "câu hỏi"                    # tra chunk ứng viên để gắn gold (--doc 6: mục lục; --show <chunk_id>)
python -m src.testset                            # kiểm tra data/eval/test.csv → data/eval/test.jsonl
python -m src.evaluate configs/baseline_hybrid.yaml            # chỉ số truy xuất
python -m src.evaluate configs/baseline_hybrid.yaml --answers  # sinh câu trả lời (temperature 0) để chấm tay
python -m src.evaluate --grade results/answers/baseline_hybrid.csv
python -m src.evaluate --summary                 # bảng so sánh → results/summary.md
```

**Công việc**
1. ✅ **Bộ test** `data/eval/test.csv` (nguồn để sửa, mở bằng Excel / Google Sheets) → `data/eval/test.jsonl` (do `src/testset.py` ghi). Cột: `id`, `question`, `type`, `gold_chunk_ids` (cách nhau bằng dấu cách, trống với câu ngoài phạm vi), `dap_an` (đáp án ngắn để chấm tay), `source` (`claude` | `tu_viet` | `sinh_vien`), `ghi_chu`.
   - **120 câu do Claude soạn nháp** (theo yêu cầu của chủ dự án, `source = claude`), chủ dự án đã duyệt và giữ nguyên: 108 câu trong phạm vi phủ 14 văn bản, 12 câu ngoài phạm vi. Loại câu: trang_trong 23, van_noi 37, viet_tat_khong_dau 19, tinh_huong 29, ngoai_pham_vi 12. 16 câu cần từ 2 chunk trở lên. Người soạn chỉ đọc chunk (`--doc`, `--show`), không chạy retriever để chọn câu.
   - `ghi_chu` (39 câu) ghi các điểm người soạn chưa chắc về nhãn, giữ lại để tham khảo khi phân tích lỗi.
   - **Rủi ro:** câu do LLM soạn dễ "sạch" và gần chữ của văn bản hơn câu thật, nên điểm có thể cao hơn thực tế. Giai đoạn 5 cũng sinh câu hỏi bằng LLM: nếu bộ test vẫn chủ yếu là câu của Claude, mức tăng sau fine-tune có thể bị thổi phồng. `evaluate` báo Hit@5 theo `source` để so sánh.
   - Văn bản 19 (QĐ 583, 2023) và Phụ lục văn bản 6 (QĐ 159, 2024) lệch nhau về mốc nộp KLTN sau bảo vệ (t+1 / t+7, hạn nhập điểm t+17 / t+20). Bản nháp tránh hỏi các mốc này; nếu muốn thử bot xử lý mâu thuẫn thì thêm câu riêng.
   - Bộ test ghi nhãn bằng `chunk_id`. Nếu chunk lại (đổi `max_words`, sửa heading) thì chạy lại `python -m src.testset`: id không còn tồn tại sẽ báo lỗi để sửa nhãn.
2. ✅ `src/label.py`: tra chunk ứng viên từ vector + BM25 (`[0.5, 0.5]`, mỗi nhánh 10), mục lục chunk của một văn bản, in đủ nội dung chunk. Chỉ là gợi ý: chunk đúng có thể không có trong danh sách.
3. ✅ `src/testset.py`: kiểm tra id, câu trùng, `type`, `source`, chunk_id tồn tại, câu ngoài phạm vi không có gold; in phân bổ theo loại / nguồn / văn bản.
4. ✅ `src/evaluate.py`:
   - Truy xuất (câu trong phạm vi): Hit@1/3/5 (có ít nhất 1 gold trong top k), Recall@1/3/5 (tỷ lệ gold trong top k), MRR@10, thời gian / câu; chung, theo loại, theo nguồn. Hai chunk giống hệt nhau (`29_d12` = `36_d12`) tính là một.
   - Ghi `results/<config>.json` (kèm sha256 bộ test và thông tin index) và `results/errors/<config>.jsonl` (câu trượt top 5: gold, top 5, hạng của gold trong top 10).
   - `--answers`: sinh câu trả lời với `temperature = 0` → `results/answers/<config>.csv` (không commit), cột `tu_choi` tự điền; người chấm điền `dung` (1 / 0.5 / 0), `trich_dan` (1 / 0). `--grade` tính: độ đúng, trích dẫn đúng, từ chối nhầm, từ chối đúng (câu ngoài phạm vi), độ đúng khi gold có / không có trong top 5 (tách lỗi truy xuất và lỗi sinh).
   - `--summary` ghi `results/summary.md`.
5. ✅ Chạy 4 cấu hình baseline (trên bản nháp, chỉ số truy xuất).
6. ✅ **Đóng băng bộ test:** sha256 của `test.jsonl` là `a3ee831bce2c…` (đã ghi trong mọi `results/*.json`; `--summary` cảnh báo nếu các cấu hình được chấm trên các phiên bản khác nhau). `test.csv` và `test.jsonl` để chỉ đọc (`chmod a-w`). Không sửa bộ test trong các thí nghiệm sau; nếu buộc phải sửa thì chạy lại mọi cấu hình đã chấm.
7. ⏭ Sinh và chấm tay câu trả lời: để sang Giai đoạn 6, làm cho cấu hình baseline tốt nhất và cấu hình fine-tune tốt nhất. (Đã làm ở Giai đoạn 6.)

**Kết quả truy xuất** (bộ test đã đóng băng: 120 câu, 108 trong phạm vi; M1 Pro, `mps`):

| Cấu hình | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@10 | ms/câu |
|---|---|---|---|---|---|---|
| baseline_bm25 | 57,4 | 76,8 | 80,6 | 79,8 | 68,3 | 1,2 |
| baseline_vector | 51,8 | 81,5 | 83,3 | 81,5 | 66,8 | 23,6 |
| baseline_hybrid `[0.6, 0.4]` | 61,1 | 83,3 | 85,2 | 84,0 | 72,2 | 21,8 |
| baseline_hybrid_equal `[0.5, 0.5]` | 61,1 | 84,3 | **89,8** | **88,6** | **73,1** | 21,4 |

Hit@5 theo loại câu:

| Cấu hình | tinh_huong (29) | trang_trong (23) | van_noi (37) | viet_tat_khong_dau (19) |
|---|---|---|---|---|
| baseline_bm25 | 93,1 | 73,9 | 78,4 | 73,7 |
| baseline_vector | 100 | 100 | 86,5 | **31,6** |
| baseline_hybrid | 96,5 | 95,7 | 86,5 | 52,6 |
| baseline_hybrid_equal | 96,5 | 95,7 | 86,5 | **79,0** |

**Nhận xét:**
- Vector gần như hoàn hảo với câu có dấu nhưng trượt 2/3 câu không dấu; BM25 ngược lại. Hybrid `[0.5, 0.5]` giữ được cả hai: hơn `[0.6, 0.4]` 4,6 điểm Hit@5 (5 câu), chủ yếu nhờ câu không dấu (79,0 so với 52,6), đúng như phân tích trọng số ở Giai đoạn 3. → Chọn **`[0.5, 0.5]`**, đã cập nhật `configs/finetuned_hybrid.yaml`. (`production.yaml` cập nhật sau Giai đoạn 6.)
- 11 câu `baseline_hybrid_equal` còn trượt: câu văn nói diễn đạt xa chữ văn bản (vd. "làm nhóm 3 người", "khen thưởng gì nữa"), câu không dấu có viết tắt ("datn o dn", "gv nhap diem"), và câu bị kéo sang văn bản có chủ đề gần (KLTN của CTTT so với KLTN chung). Đây là chỗ fine-tune embedding (Giai đoạn 5) có thể giúp.
- 108 câu là mẫu nhỏ: chênh 1 câu = 0,9 điểm. Chênh dưới khoảng 3 điểm nên coi là ngang nhau.

**Đầu ra:** `data/eval/test.csv`, `data/eval/test.jsonl` (không commit), `src/label.py`, `src/testset.py`, `src/evaluate.py`, `results/baseline_*.json`, `results/summary.md`.

**Tiêu chí hoàn thành:** bộ test đã được duyệt và đóng băng; có bảng số liệu baseline cho cả 4 cấu hình trên bộ test đó; chọn trọng số hybrid cho `finetuned_hybrid.yaml`. ✅

---

## Giai đoạn 5: Fine-tune embedding ✅ (16/12/2026)

**Chạy**
```bash
python -m src.gen_train configs/gen_train.yaml      # raw/*.jsonl → train.jsonl, val.jsonl, stats.json, review_sample.csv
zip -j data/train/uit_train_data.zip data/train/train.jsonl data/train/val.jsonl data/chunks.jsonl
# → mở notebooks/finetune_embedding.ipynb trên Google Colab (GPU T4), Run all, chọn file zip; model được push lên Hub
```

**Công việc**
1. ✅ **Sinh câu hỏi:** theo lựa chọn của chủ dự án, **Claude soạn** (5 agent, mỗi agent một nhóm văn bản) thay cho LLM chạy bằng code, ghi vào `data/train/raw/claude_G1..G5.jsonl` (mỗi dòng `chunk_id`, `question`, `type`). 1.075 câu, phủ đủ 223 chunk: chunk nội dung 6 câu (văn bản 16, 27: 8 câu), chunk `_qd` / sơ đồ 3 câu, biểu mẫu 2–3 câu. Loại câu: trang_trong, van_noi, viet_tat_khong_dau, tinh_huong (tỷ lệ gần 1 : 2 : 1 : 2 mỗi chunk). Câu về văn bản riêng của một chương trình (CTTN, CTTT, song ngành, ĐATN tại doanh nghiệp) luôn nêu chương trình, để model không học gắn câu hỏi chung vào quy định riêng. Người soạn **không được đọc** `data/eval/`, `results/`, `data/smoke_questions.txt`.
2. ✅ **Lọc** (`src/gen_train.py`, tham số trong `configs/gen_train.yaml`): câu < 3 âm tiết, câu trùng, câu chép gần nguyên văn chunk (> 60% cụm 4 âm tiết có trong chunk: bỏ 3 câu), câu quá giống một câu test (cosine theo model gốc > 0,92 hoặc Jaccard âm tiết không dấu > 0,7: bỏ 3 câu). Còn 1.069 câu. `review_sample.csv`: 98 câu ngẫu nhiên (10% train) để soát tay, có cột `ok` để đánh dấu.
3. ✅ **Hard negative** (tự viết thay cho `mine_hard_negatives` để loại false negative theo cấu trúc văn bản): chunk xếp hạng cao nhất trong top 30 của model gốc, trừ chunk giống hệt chunk đúng, chunk cùng mục hoặc mục cha / con (vd. Điều 20 và sơ đồ tóm tắt của Điều 20), chunk gần trùng nội dung (cosine giữa hai chunk > 0,85: 24 cặp, vd. quy trình nộp KLTN ở văn bản 6 và 19, Điều 7 của ĐATN và ĐATN doanh nghiệp), và chunk có điểm > 95% điểm chunk đúng. Không còn ứng viên thì lấy chunk cao nhất thuộc văn bản khác (114/981 câu). 548/981 negative cùng văn bản với chunk đúng (vd. KLTN Điều 15 ↔ Điều 12, ĐATN ↔ ĐATN doanh nghiệp).
4. ✅ **Chia tập theo chunk:** val = 18 chunk nội dung (khoảng 10% mỗi văn bản có từ 5 chunk, seed 42), 88 câu; train = 205 chunk, 981 bộ ba (anchor, positive, negative). Hai chunk giống hệt nhau luôn cùng một bên. Bộ test Giai đoạn 4 tách hẳn: không đưa vào train / val, không tải lên Colab.
5. ✅ **Train trên Google Colab** (T4 miễn phí) bằng `notebooks/finetune_embedding.ipynb`: cài đặt, kiểm tra GPU → cấu hình → kiểm tra token `HF_TOKEN` (secret của Colab, quyền write) và tạo repo trước khi train → tải zip → baseline trên val → train → đánh giá lại → push lên Hub. Tham số: `CachedMultipleNegativesRankingLoss` (mini batch 4), 2 epoch, lr 2e-5, batch 32, warmup 10%, `max_seq_length` 512 khi train, gradient checkpointing, `NO_DUPLICATES`, giữ epoch có MRR@10 val tốt nhất, fp16. Base model ghim revision `dea33aa…` như index base.
   - Sự cố đã sửa trong notebook: hết bộ nhớ T4 với mini batch 8 và không checkpointing (đã bật gradient checkpointing, mini batch 4); `push_to_hub` báo 409 vì repo đã tạo ở bước kiểm tra (đổi sang `upload_folder`); model lưu ra mang `max_seq_length` 512 của lúc train (notebook giờ trả về 8192 trước khi lưu; bản đã push được xử lý bằng `max_seq_length: 8192` trong config).
   - Tập val (88 câu, 18 chunk không dùng để train):

     | | Hit@1 | Hit@3 | Hit@5 | MRR@10 | nDCG@10 |
     |---|---|---|---|---|---|
     | Model gốc | 54,5 | 76,1 | 85,2 | 67,0 | 72,1 |
     | Fine-tune | 59,1 | 86,4 | 92,0 | 72,7 | 78,1 |

6. ✅ **Model trên Hub:** `phongvt/uit-embedding-ft`, commit `1ca88a6a…` (ghim trong `configs/finetuned_*.yaml`), gồm model card tự sinh và `uit_training_info.json`. Model card có vài ví dụ dữ liệu train, không có câu nào của val hay bộ test. **Repo để public** theo quyết định của chủ dự án (16/12/2026): không cần token để tải model (thuận tiện cho Space ở Giai đoạn 7).
7. ✅ **Đánh giá trên bộ test (trên máy):**
   ```bash
   python -m src.build_index configs/finetuned_hybrid.yaml    # → artifacts/index/finetuned/
   python -m src.evaluate configs/finetuned_vector.yaml
   python -m src.evaluate configs/finetuned_hybrid.yaml
   python -m src.evaluate --summary
   ```

   | Cấu hình | Hit@1 | Hit@3 | Hit@5 | Recall@3 | Recall@5 | MRR@10 | Câu trượt top 5 |
   |---|---|---|---|---|---|---|---|
   | baseline_vector | 51,8 | 81,5 | 83,3 | 77,9 | 81,5 | 66,8 | 18 |
   | baseline_hybrid_equal | 61,1 | 84,3 | 89,8 | 82,1 | 88,6 | 73,1 | 11 |
   | **finetuned_vector** | **78,7** | **92,6** | **93,5** | 90,9 | **92,6** | **85,1** | **7** |
   | finetuned_hybrid [0.5, 0.5] | 72,2 | 87,0 | 92,6 | 85,3 | 92,3 | 81,7 | 8 |

   Recall@3 / MRR@10 theo loại câu:

   | Loại | baseline_vector | baseline_hybrid_equal | finetuned_vector | finetuned_hybrid |
   |---|---|---|---|---|
   | trang_trong (23) | 92,0 / 79,9 | 83,3 / 74,3 | **96,4 / 93,5** | 87,7 / 82,0 |
   | van_noi (37) | 83,8 / 70,7 | 83,8 / 71,6 | **94,6 / 91,1** | 83,8 / 82,5 |
   | tinh_huong (29) | 94,8 / 81,6 | 93,1 / 86,2 | **100 / 94,2** | 94,8 / 92,2 |
   | viet_tat_khong_dau (19) | 23,7 / 20,7 | 60,5 / 54,3 | 63,2 / 49,1 | **71,0 / 63,6** |

   - Câu trang trọng **không kém đi** (tăng ở cả vector và hybrid).
   - Sau fine-tune, **vector một mình tốt hơn hybrid** ở mọi loại câu trừ không dấu / viết tắt: BM25 nay kéo chunk sai lên trên. Câu không dấu vẫn là điểm yếu của vector (6/7 câu vector trượt là loại này), nơi BM25 (bỏ dấu khi tách từ) còn giúp.
   - 7 câu `finetuned_vector` trượt: 6 câu không dấu có viết tắt (vd. "dtb 2 hk lien ke chenh nhau bao nhieu thi bi canh bao", "sv tien tien muon dk lam kltn") và 1 câu văn nói ("sửa bài hoài ko được thầy duyệt").
   - Chọn cấu hình (vector, hay hybrid với trọng số nghiêng về vector) để ở Giai đoạn 6. Không nên dò trọng số trên chính bộ test đã đóng băng; nếu dò, dùng tập val của Giai đoạn 5.

**Lưu ý:** mức tăng trên bộ test (MRR@10 vector +18,3 điểm) lớn hơn nhiều so với trên val (+5,7). Dữ liệu train và bộ test đều do Claude soạn (khác agent, người soạn train không thấy bộ test, câu quá giống câu test đã bị lọc), nhưng cùng một "tác giả" nên phong cách gần nhau. Mức tăng trên bộ test có thể cao hơn mức tăng với câu hỏi thật của sinh viên.

**Đầu ra:** `data/train/raw/`, `data/train/train.jsonl`, `data/train/val.jsonl`, `data/train/stats.json`, `data/train/review_sample.csv`, `configs/gen_train.yaml`, `src/gen_train.py`, `notebooks/finetune_embedding.ipynb`, model đã fine-tune.

**Tiêu chí hoàn thành:** model fine-tune có Recall@3 và MRR trên bộ test cao hơn model gốc, đặc biệt ở nhóm câu hỏi văn nói và viết tắt. ✅ (văn nói Recall@3 83,8 → 94,6, MRR 70,7 → 91,1; viết tắt Recall@3 23,7 → 63,2 với vector, 71,0 với hybrid)

---

## Giai đoạn 6: Thí nghiệm và so sánh 🟡 (16/12/2026, chờ chủ dự án soát điểm chấm)

**Chạy**
```bash
python -m src.evaluate configs/<config>.yaml             # truy xuất (A–E đã chạy ở Giai đoạn 4, 5)
python -m src.evaluate configs/<config>.yaml --answers   # sinh câu trả lời → results/answers/<config>.csv
python -m src.evaluate --grade results/answers/<config>.csv
python -m src.evaluate --summary                          # → results/summary.md
```

**Công việc**
1. ✅ Build index fine-tune và đánh giá truy xuất A–E: xem Giai đoạn 4, 5. F (reranker): ban đầu bỏ qua (Recall@5 đã 92–93; reranker làm chậm trên CPU của Space), sau đó thử ở bước 10. G: bỏ qua.
2. ✅ **Dò trọng số hybrid trên tập val của Giai đoạn 5** (88 câu, chunk model chưa thấy khi train), không dò trên bộ test:

   | Embedding | vector | [0.8, 0.2] | [0.7, 0.3] | [0.6, 0.4] | [0.5, 0.5] |
   |---|---|---|---|---|---|
   | gốc: Hit@5 / MRR@10 | 85,2 / 66,9 | 87,5 / 68,4 | 87,5 / 68,6 | 87,5 / 67,7 | **94,3 / 71,9** |
   | fine-tune: Hit@5 / MRR@10 | 92,0 / 73,2 | 94,3 / 76,7 | 94,3 / 77,4 | 93,2 / 78,0 | **96,6 / 78,5** |

   Trên val, `[0.5, 0.5]` vẫn tốt nhất với cả hai model (câu viết tắt Hit@5: 88,9 so với 66,7 của vector), ngược với bộ test (vector fine-tune nhỉnh hơn hybrid: MRR 85,1 so với 81,7). Không đổi trọng số.
3. ✅ **Thời gian trên CPU** (M1, giới hạn 2 luồng như Space CPU basic; Space chậm hơn M1): truy xuất 43–45 ms/câu với vector và hybrid (BM25: 1 ms), Hit@5 giống hệt khi chạy mps. Qwen3-1.7B sinh câu trả lời trên CPU: 4–11 giây/câu (3 câu thử). Đo lại trên Space ở Giai đoạn 7.
4. ✅ **Sinh câu trả lời** (Qwen3-1.7B, temperature 0, mps; 7–9 giây/câu) cho 3 cấu hình: `baseline_hybrid_equal` (baseline tốt nhất), `finetuned_vector`, `finetuned_hybrid`. 360 câu trả lời, 340 sau khi bỏ trùng.
5. 🟡 **Chấm câu trả lời:** theo quyết định của chủ dự án, Claude chấm (6 agent, mỗi agent một lô, **chấm mù**: không biết câu trả lời của cấu hình nào; câu trả lời giống hệt nhau chỉ chấm một lần) theo thang trong `src/evaluate.py`, kèm loại lỗi. Điểm đã ghi vào `results/answers/*.csv`; bản gốc `cham_claude.jsonl` và `cham_key.json` (mã câu → cấu hình). **Chủ dự án soát** `results/answers/soat_cham.csv`: 188 câu chấm 0 / 0,5, 15 câu agent tự đánh dấu giáp ranh, 20 câu chấm 1 ngẫu nhiên; điền `sua_dung`, `sua_trich_dan` nếu không đồng ý.

   | Cấu hình | Đúng | Trích dẫn đúng | Từ chối nhầm | Từ chối đúng (ngoài phạm vi, 12 câu) | Đúng khi gold trong top 5 | Đúng khi trượt |
   |---|---|---|---|---|---|---|
   | baseline_hybrid_equal | 53,7 | 58,3 | 3,7 | 54,2 | 57,7 | 18,2 |
   | finetuned_vector | **58,8** | 58,3 | 3,7 | 58,3 | 61,9 | 14,3 |
   | finetuned_hybrid | 56,9 | 57,4 | **1,8** | **79,2** | 61,0 | 6,2 |

   Độ đúng theo loại câu (%):

   | Cấu hình | trang_trong | van_noi | tinh_huong | viet_tat_khong_dau |
   |---|---|---|---|---|
   | baseline_hybrid_equal | 71,7 | 66,2 | 43,1 | 23,7 |
   | finetuned_vector | **80,4** | **70,3** | 41,4 | 36,8 |
   | finetuned_hybrid | 71,7 | 62,2 | **44,8** | **47,4** |

   Chênh lệch giữa các cấu hình nhỏ so với độ dao động của 108 câu (finetuned_vector hơn baseline ở 25 câu, kém ở 19 câu; finetuned_hybrid hơn finetuned_vector ở 17 câu, kém ở 20 câu).
6. ✅ **Phân tích lỗi** (điểm bị mất, câu trong phạm vi; loại lỗi do người chấm gán):

   | Cấu hình | Sinh | Truy xuất | Nhầm văn bản | Tổng điểm mất / 108 |
   |---|---|---|---|---|
   | baseline_hybrid_equal | 35,0 | 11,5 | 3,5 | 50 |
   | finetuned_vector | 32,0 | 12,0 | 0,5 | 44,5 |
   | finetuned_hybrid | 33,0 | 10,0 | 3,5 | 46,5 |

   - **Khâu sinh là nút thắt chính:** khoảng 85% điểm mất xảy ra khi chunk đúng đã nằm trong top 5, và lỗi sinh chiếm khoảng 70% điểm mất. Ngay cả khi có gold, Qwen3-1.7B chỉ đúng khoảng 60%. Fine-tune embedding tăng độ đúng 3–5 điểm; phần còn lại phải cải thiện ở LLM.
   - Lỗi sinh thường gặp: kết luận ngược với quy định vừa trích (vd. "không phải hoàn trả học bổng", "vấn đáp vẫn được phúc khảo"), đọc lệch dòng bảng (IELTS 6.5 → 10 thay vì 9; mức hỗ trợ SCIE Q2), không áp quy định vào tình huống cụ thể (câu tình huống chỉ đúng 41–45%), bỏ sót ý ở điều thứ hai khi đáp án cần hai Điều, thêm chi tiết bịa ở ý phụ (giải nghĩa sai viết tắt NĐHD, ĐVCM).
   - **Trích dẫn** chỉ đúng khoảng 58%: không ghi nguồn, ghi "[1]" thay vì tên văn bản (prompt đã cấm), hoặc đúng văn bản nhưng sai Điều.
   - **Câu ngoài phạm vi:** Qwen3 hay bịa (wifi, thẻ sinh viên, câu lạc bộ lập trình, chuyển trường) hoặc từ chối nhưng vẫn kèm khẳng định ("không bắt buộc mặc đồng phục"); có lần lộ nguyên câu chỉ dẫn của prompt ("Đã trả lời được thì không thêm câu này"). Câu từ chối cũng hay bị gắn vào cuối câu trả lời đã có nội dung, gây mâu thuẫn.
   - **Nhầm văn bản:** ĐATN với ĐATN doanh nghiệp (công thức điểm 40/10/50), KLTN chung với KLTN CTTT, điều kiện chuyển vào với chuyển ra CTTT. finetuned_vector ít lỗi này nhất (0,5 điểm).
   - **Lỗi dữ liệu:** 12 câu sai ở cả 3 cấu hình (q038, q041, q058, q069, q072, q076, q078, q085, q094, q095, q102, q107). Câu q040 (CTTT chưa đạt Anh văn 3): đáp án theo Quy định CTTT (1451/QĐ, 11/2025: 12 tín chỉ, ENG03) nhưng Quy định đào tạo ngoại ngữ mới hơn (956/QĐ, 10/08/2026, Điều 11 khoản 3) ghi 16 tín chỉ, IEL03. Hai văn bản mâu thuẫn; văn bản mới hơn có thể thay thế. Bộ test đã đóng băng nên chưa sửa nhãn; ảnh hưởng khoảng 1 câu mỗi cấu hình.
7. ✅ **Chọn cấu hình triển khai: `finetuned_hybrid`** (embedding fine-tune, hybrid `[0.5, 0.5]`), đã cập nhật `configs/production.yaml` (ghim revision model, trọng số `[0.5, 0.5]`; khác `finetuned_hybrid.yaml` ở `device: cpu` và `prompt_version`, xem bước 8). Lý do: độ đúng câu trả lời ngang finetuned_vector trong phạm vi dao động, nhưng bền hơn với câu không dấu / viết tắt (val Hit@5 96,6 so với 92,0; câu trả lời đúng 47 so với 37%) mà sinh viên thật hay viết, từ chối câu ngoài phạm vi tốt hơn (79 so với 58%) và ít từ chối nhầm hơn. Thời gian truy xuất như nhau.
8. ✅ **Sửa prompt (bản 2, `src/prompts.py`)** theo các lỗi ở bước 6: quy tắc đọc bảng, đối chiếu tình huống rồi mới kết luận, ưu tiên văn bản của chương trình được nhắc, bắt buộc ghi nguồn, câu từ chối chỉ dùng khi không trả lời được (bỏ câu chỉ dẫn model từng chép nguyên văn), bảng viết tắt (lấy từ định nghĩa trong văn bản và cách viết của sinh viên), bỏ đánh số tài liệu [1], [2]. Chọn phiên bản bằng `llm.prompt_version` trong config: các config cũ ghi `1` (kết quả đã có tái lập được; đã kiểm tra bản 1 cho ra prompt giống hệt), `finetuned_hybrid_p2` và `production` ghi `2`. System prompt 464 → 866 token.
   - **Thử trên bộ dev, không dùng bộ test:** 40 câu tập val Giai đoạn 5 (10 câu mỗi loại) + 10 câu ngoài phạm vi mới (khác chủ đề câu ngoài phạm vi của bộ test), chấm mù cả hai bản theo chunk gold. Bản 2: đúng 63,7 so với 62,5; trích dẫn đúng 75,0 so với 47,5; từ chối đúng ngoài phạm vi 50 so với 50. Không chỉnh thêm theo dev, chạy bộ test một lần.
   - **Trên bộ test** (`finetuned_hybrid` bản 1 và `finetuned_hybrid_p2` bản 2, cùng truy xuất; 240 câu trả lời chấm mù chung một đợt, 4 agent):

     | Prompt | Đúng | Trích dẫn đúng | Từ chối đúng (ngoài phạm vi) | trang_trong | van_noi | tinh_huong | viet_tat | Nhầm văn bản (số câu) | Giây/câu | Độ dài (ký tự) |
     |---|---|---|---|---|---|---|---|---|---|---|
     | Bản 1 | 58,8 | 57,4 | **79,2** | 69,6 | 64,9 | **48,3** | **50,0** | 8 | **7,2** | 492 |
     | Bản 2 | 56,9 | **77,8** | 66,7 | **73,9** | **67,6** | 43,1 | 36,8 | **3** | 11,6 | 749 |

     Bản 2 hơn bản 1 ở 16 câu, kém ở 17 câu: **độ đúng không đổi**. Bản 2 trích dẫn đúng hơn hẳn (+20 điểm) và ít nhầm văn bản hơn, nhưng câu trả lời dài hơn, chậm hơn khoảng 60%, từ chối câu ngoài phạm vi kém hơn (12 câu, chênh 1,5 câu), câu viết tắt kém hơn dù có bảng viết tắt.
   - **Độ ổn định của việc chấm:** câu trả lời bản 1 được chấm hai lần bởi hai đợt agent khác nhau: trùng điểm 108/120 câu; độ đúng 56,9 (lần 1) và 58,8 (lần 2). Chênh lệch dưới khoảng 2 điểm giữa các cấu hình không có ý nghĩa.
   - Bảng điểm chính (bước 5) giữ lần chấm 1 cho 3 cấu hình đầu; `finetuned_hybrid_p2` lấy từ lần chấm 2 (`cham2_claude.jsonl`, `cham2_key.json`).
   - Kết luận: Qwen3-1.7B là giới hạn chính; sửa prompt cải thiện hình thức (trích dẫn) nhưng không cải thiện độ đúng. → thử model lớn hơn ở bước 9. Mọi thay đổi tiếp theo nên thử trên bộ dev trước, vì bộ test đã được xem kết quả nhiều lần.

9. ✅ **Đổi LLM sang Qwen3-4B lượng tử 4-bit (GGUF) chạy bằng llama.cpp.** `Qwen/Qwen3-4B-GGUF`, file `Qwen3-4B-Q4_K_M.gguf` (bản GGUF chính thức của Qwen, Apache-2.0, 2,33 GB), tắt "suy nghĩ" như với 1.7B. Thêm `provider: llamacpp` vào `src/rag.py` (lớp `LlamaCppLLM`: prompt vẫn dựng bằng chat template của tokenizer Hugging Face, hỗ trợ invoke và stream), `llama-cpp-python` vào `requirements.txt`, config `finetuned_hybrid_q4b.yaml` (truy xuất như `finetuned_hybrid`, prompt bản 2).
   - **Bộ dev** (chấm mù chung với 1.7B cùng prompt bản 2): đúng 78,8 so với 68,8; câu tình huống 75 so với 50; từ chối đúng ngoài phạm vi 75 so với 45.
   - **Bộ test** (240 câu trả lời chấm mù chung một đợt với `finetuned_hybrid_p2`):

     | LLM (prompt bản 2) | Đúng | Trích dẫn đúng | Từ chối đúng (ngoài phạm vi) | Đúng khi gold trong top 5 | trang_trong | van_noi | tinh_huong | viet_tat | Giây/câu (Metal) |
     |---|---|---|---|---|---|---|---|---|---|
     | Qwen3-1.7B (bf16, transformers) | 55,6 | 77,8 | **66,7** | 59,0 | 73,9 | 64,9 | 44,8 | 31,6 | 11,6 |
     | **Qwen3-4B Q4_K_M (llama.cpp)** | **76,9** | **88,0** | 58,3 | **82,5** | **87,0** | **77,0** | **86,2** | **50,0** | **8,8** |

     4B hơn 1.7B ở 45 câu, kém ở 8 câu. Lỗi sinh giảm từ 51 xuống 28 câu. Khi chunk đúng có trong top 5, độ đúng từ 59 lên 82,5: khâu sinh không còn là nút thắt duy nhất. Câu ngoài phạm vi vẫn còn bị bịa (5/12: wifi, chuyển trường, vay vốn, môn GDTC). Độ ổn định chấm: câu trả lời 1.7B bản 2 chấm hai đợt trùng 115/120.
   - **Tốc độ chỉ dùng CPU** (M1, 2 luồng, không Metal, mô phỏng Space CPU basic): 31–66 giây/câu (5 câu). Space còn chậm hơn M1, nên **cần đo lại trên Space ở Giai đoạn 7**; nếu quá chậm: bật streaming trên giao diện, giảm `final_k` / `max_new_tokens`, hoặc nâng phần cứng Space.
   - **Thử bật `enable_thinking` (chỉ trên bộ dev):** tham số Qwen khuyến nghị cho chế độ này (temperature 0.6, top_p 0.95, top_k 20), `max_new_tokens` 4096; phần `<think>` tách bỏ trước khi chấm. Chấm mù chung với bản tắt suy nghĩ: đúng 83,8 so với 81,2; trích dẫn 85,0 so với 77,5; từ chối đúng ngoài phạm vi 90 so với 75 (10 câu); bật hơn ở 7 câu, kém ở 3. Mức chênh độ đúng chỉ tương đương 1 câu, nằm trong độ dao động của việc chấm (cùng câu trả lời bản tắt, hai đợt chấm cho 78,8 và 81,2). Model suy nghĩ bằng tiếng Anh, trung bình 476 token (tối đa 1871), nên chậm gấp khoảng 3,5 lần: 25,7 giây/câu trên Metal, khoảng 95 giây/câu trên CPU 2 luồng. → **Giữ `enable_thinking: false`**; không chạy bộ test.
   - **Thêm `provider: openai`** (`src/rag.py`, lớp `OpenAICompatChat`): gọi service bên ngoài theo chuẩn OpenAI `/chat/completions` bằng `httpx` (không thêm thư viện), có invoke và stream, `base_url` / `api_key` / `model` lấy từ biến môi trường dạng `${LLM_BASE_URL}`; gửi thẳng message system / user thay vì chat template. Config mẫu `finetuned_hybrid_api.yaml`, mẫu biến môi trường `.env.example`. Đã thử với server giả lập (invoke, stream, không key, `extra_body`, lỗi 401, thiếu biến); chưa đánh giá với service thật.
   - **Thử `gpt-6-luna` qua service bên ngoài (chỉ trên bộ dev):** `finetuned_hybrid_api.yaml`, `extra_body: {reasoning_effort: low}`, gọi qua một dịch vụ trung gian theo chuẩn OpenAI (chủ dự án đặt `LLM_BASE_URL` trong `.env`). Chấm mù chung với Qwen3-4B Q4:

     | LLM (dev, 40 câu trong phạm vi + 10 ngoài phạm vi) | Đúng | Trích dẫn đúng | Từ chối đúng (ngoài phạm vi) | tinh_huong | van_noi | Giây/câu |
     |---|---|---|---|---|---|---|
     | Qwen3-4B Q4 (llama.cpp) | 77,5 | 75,0 | 70 | 70 | 65 | 7,3 (Metal); 31–66 (CPU 2 luồng) |
     | **gpt-6-luna** (API) | **93,8** | **90,0** | **100** | **100** | **90** | 6,7 (1 câu 83 giây) |

     gpt-6-luna hơn ở 15 câu, không kém câu nào; không bịa câu ngoài phạm vi nào (Qwen3-4B bịa 5 câu). Mức chênh lớn hơn nhiều so với độ dao động của việc chấm (Qwen3-4B qua 3 đợt chấm: 77,5–81,2). 3 câu cả hai cùng sai, chủ yếu do truy xuất (vd. thời hạn nộp KLTN "không quá 10 ngày" nằm ở Điều 9 nhưng bot lấy Phụ lục quy trình "t+20"). Chủ dự án đồng ý gửi bộ test qua service này (16/12/2026); kết quả ở mục dưới. Đánh đổi: dữ liệu câu hỏi đi qua bên thứ ba, phụ thuộc mạng / hạn mức, tốn phí (khoảng $0,0006 mỗi câu theo giá công bố), cần chống lạm dụng nếu Space công khai.
   - **gpt-6-luna trên bộ test** (240 câu trả lời chấm mù chung một đợt với Qwen3-4B Q4; `evaluate` nay ghi từng câu ra `*.partial.jsonl` để chạy tiếp được khi mất mạng):

     | LLM (prompt bản 2) | Đúng | Trích dẫn đúng | Từ chối đúng (ngoài phạm vi) | Đúng khi gold trong top 5 | trang_trong | van_noi | tinh_huong | viet_tat | Giây/câu |
     |---|---|---|---|---|---|---|---|---|---|
     | Qwen3-4B Q4 (llama.cpp) | 75,0 | 87,0 | 58,3 | 80,5 | 84,8 | 75,7 | 84,5 | 47,4 | 8,8 (Metal) |
     | **gpt-6-luna** (API, `reasoning_effort: low`) | **91,7** | **92,6** | **100** | **98,5** | **95,7** | **91,9** | **98,3** | **76,3** | **5,1** |

     gpt-6-luna hơn ở 37 câu, kém ở 4. Không bịa câu ngoài phạm vi nào (Qwen3-4B bịa 5/12). Khi chunk đúng có trong top 5, gần như luôn trả lời đúng (98,5): **nút thắt giờ là truy xuất** (7/11 câu mất điểm do truy xuất, như thời hạn nộp KLTN lấy nhầm Phụ lục, điều kiện KLTN của CTTT, lịch thi báo trước 30 ngày). Độ ổn định chấm: câu trả lời Qwen3-4B chấm hai đợt trùng 116/120 (76,9 và 75,0).
   - **Chọn cho production:** Qwen3-4B Q4 (`configs/production.yaml`: `provider: llamacpp`, `device: cpu`, `n_threads: 2`, prompt bản 2). Truy xuất vẫn là `finetuned_hybrid`.

10. ✅ **Thử reranker + ngưỡng điểm (17/12/2026).** Cross-encoder `BAAI/bge-reranker-v2-m3` (Apache-2.0, 2,27 GB, đọc hết chunk dài nhất 884 token) chấm lại 10 chunk đầu của hybrid, giữ 5 chunk điểm cao nhất. Ngưỡng `min_score`: chunk tốt nhất dưới ngưỡng thì từ chối luôn bằng câu cố định (`NO_DOCS_ANSWER`), không gọi LLM. Code: lớp `Reranker` và `UITRetriever.below_threshold` trong `src/retriever.py`, nhánh bỏ qua LLM trong `src/rag.py`, mục `reranker:` trong config `finetuned_hybrid_q4b_rr.yaml`; `evaluate` báo số câu bị ngưỡng chặn.
    - **Chọn tham số trên val Giai đoạn 5 và bộ dev** (không dùng bộ test): 10 ứng viên tốt hơn 20 / 30 (val: Hit@1 65,9 → 72,7, MRR@10 77,9 → 82,3, nhưng Hit@5 95,5 → 93,2). Ngưỡng 0,01: trên dev chặn 9/10 câu ngoài phạm vi (điểm ≤ 0,008), chặn nhầm 1/88 câu val.
    - **Truy xuất trên bộ test** (Qwen3-4B Q4, cùng index):

      | Cấu hình | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Câu trượt top 5 | Hit@5 viết tắt |
      |---|---|---|---|---|---|---|
      | finetuned_hybrid_q4b | 72,2 | 87,0 | 92,6 | 81,7 | 8 | 79,0 |
      | finetuned_hybrid_q4b_rr | 72,2 | **92,6** | **96,3** | **83,4** | **4** | **84,2** |

    - **Câu trả lời** (240 câu chấm mù chung một đợt; câu trả lời của q4b chấm lại trùng 116/120 với đợt trước):

      | Cấu hình | Đúng | Trích dẫn | Từ chối đúng (12 câu) | Từ chối nhầm | Đúng khi gold trong top 5 | tinh_huong | viet_tat | Giây/câu (Metal) |
      |---|---|---|---|---|---|---|---|---|
      | finetuned_hybrid_q4b | **75,9** | 87,0 | 58,3 (7) | **0,9** | **81,0** | **84,5** | **50,0** | **8,8** |
      | finetuned_hybrid_q4b_rr | 73,6 | 88,0 | **66,7 (8)** | 3,7 | 77,0 | 72,4 | 44,7 | 11,8 |

    - **Độ đúng không tăng** (rr hơn ở 16 câu, kém ở 20 câu). Reranker đưa được chunk đúng vào top 5 cho 5 câu trước đó trượt, và cả 5 câu đều thành đúng (vd. q024 "phải hoàn thành hết học phần mới làm KLTN", q082 IELTS 5,5 của CTTT). Nhưng phần lớn các câu đổi điểm có chunk đúng vẫn ở hạng 1 ở cả hai bên: chỉ cần các chunk phụ đổi đi là Qwen3-4B trả lời khác (vd. q038 IELTS 6,5 quy đổi 8,0 thay vì 9,0; q102 đọc lệch dòng bảng). Reranker cũng hay kéo chunk cùng chủ đề của chương trình khác (CTTT, song ngành) vào top 5, nên câu tình huống kém đi.
    - **Ngưỡng không đáng giá:** chặn 6/12 câu ngoài phạm vi, nhưng LLM vốn đã từ chối đúng phần lớn số câu đó, nên chỉ thêm được 1 câu. Đổi lại, ngưỡng chặn nhầm 4/108 câu trong phạm vi, cả 4 đều là câu không dấu (vd. q026 "diem datn o dn tinh sao…" có chunk đúng ở hạng 1 nhưng điểm chỉ 0,003): bge-reranker cho điểm rất thấp với câu gõ không dấu. Các câu ngoài phạm vi lọt qua ngưỡng đều gần chủ đề quy chế (chuyển trường 0,31; môn GDTC 0,24; vay vốn 0,06).
    - **Chi phí:** thêm 2,3 GB RAM; rerank 10 ứng viên mất 1,2 giây/câu trên Metal, 3–4 giây/câu trên CPU 2 luồng (M1).
    - **Kết luận: không đưa vào production.** Giữ `finetuned_hybrid_q4b_rr.yaml` làm thí nghiệm. Hướng tiếp theo nếu muốn tận dụng reranker: phục hồi dấu hoặc mở rộng viết tắt cho câu hỏi trước khi rerank; chỉ dùng reranker để chọn chunk mà không đặt ngưỡng; hoặc fine-tune reranker bằng dữ liệu Giai đoạn 5.

11. ✅ **Mốc so sánh: chỉ gọi LLM, không RAG (17/12/2026).** Hỏi thẳng 120 câu test, không đưa tài liệu, system prompt ngắn ("trả lời về quy chế Trường ĐH CNTT, không biết thì nói không biết"), temperature 0. Câu trả lời trong `results/answers/norag_17b.csv`, `norag_q4b.csv`, `norag_luna.csv`; 1.7B và 4B chấm mù chung một đợt (`cham6_*`), gpt-6-luna chấm riêng (`cham7_*`). gpt-6-luna gọi qua API OpenAI-compatible (`api.shopaikey.com`, `reasoning_effort: low`), chủ dự án đồng ý gửi câu hỏi của bộ test qua service này.

    | LLM, không RAG | Đúng | Trích dẫn | Từ chối đúng (12 câu) | Câu trong phạm vi nói "không biết" | Điểm mất do bịa / do không biết hoặc trả lời chung chung |
    |---|---|---|---|---|---|
    | Qwen3-1.7B | 8,8 | 0 | 45,8 | 68/108 | 26,5 / 68 |
    | Qwen3-4B Q4 | 18,1 | 0 | 0 | 16/108 | 60 / 22 |
    | gpt-6-luna (API) | 15,7 | 0 | 62,5 | 15/108 | 25 / 63,5 |

    Không có tài liệu, model không biết quy chế riêng của trường: 1.7B phần lớn nói "không biết", 4B tự tin hơn nên bịa nhiều hơn (vd. "thời gian làm khóa luận là 3 tháng", 1.7B "6 đến 12 tháng"; không câu ngoài phạm vi nào được từ chối). Model lớn như gpt-6-luna cũng không khá hơn: thường trả lời chung chung ("hỏi giảng viên / Phòng Đào tạo"), khi khẳng định thì vẫn sai (khóa luận "15 tuần", IELTS 6.5 quy đổi 8,0, hệ số học phí gia hạn 1,5). Kiến thức về quy chế phải đến từ tài liệu, không đến từ kích thước model.

12. ✅ **Mốc RAG với embedding gốc + Qwen3-4B (17/12/2026)**, để đo riêng tác dụng của fine-tune embedding khi dùng LLM của production. Config `baseline_hybrid_q4b.yaml` (= `baseline_hybrid_equal` nhưng LLM Qwen3-4B Q4, prompt bản 2). Chấm mù 240 câu trả lời chung một đợt với `finetuned_hybrid_q4b` (`cham8_*`; câu trả lời production chấm lại trùng 114/120 với đợt trước).

    | Embedding (Qwen3-4B Q4, prompt v2) | Hit@5 | Đúng | Trích dẫn | Từ chối đúng (12 câu) | Đúng khi gold trong top 5 | Nhầm văn bản (điểm mất) |
    |---|---|---|---|---|---|---|
    | gốc (`baseline_hybrid_q4b`) | 89,8 | 71,3 | 81,5 | 54,2 | 76,8 | 6,0 |
    | fine-tune (`finetuned_hybrid_q4b`) | **92,6** | **75,0** | **87,0** | **58,3** | **80,5** | **2,5** |

    Fine-tune embedding tăng độ đúng 3,7 điểm (hơn ở 20 câu, kém ở 17 câu), gần với mức tăng đo bằng 1.7B (+3,2). Mức tăng nhỏ, sát độ dao động của việc chấm, nhưng cùng chiều ở mọi chỉ số; rõ nhất là ít nhầm văn bản hơn (6,0 → 2,5 điểm mất: embedding gốc hay kéo chunk của CTTT, ĐATN doanh nghiệp vào câu hỏi chung) và trích dẫn đúng hơn (+5,5).

**Tổng hợp qua các bước với Qwen3-4B Q4** (LLM của production; prompt bản 2 là prompt chính thức; bộ test 108 câu trong phạm vi + 12 câu ngoài phạm vi). Chỉ số truy xuất không phụ thuộc LLM nên lấy từ Giai đoạn 4–6. Dòng 2 và 3 chấm cùng một đợt (`cham8`); các dòng khác chấm ở đợt khác, chênh dưới 2–3 điểm coi như ngang nhau.

| # | Giai đoạn | Cấu hình | Hit@5 | MRR@10 | Đúng | Trích dẫn | Từ chối đúng | Giây/câu (Metal) |
|---|---|---|---|---|---|---|---|---|
| 0 | GĐ 0 | Chỉ gọi Qwen3-4B, không RAG | – | – | 18,1 | 0 | 0 | 2,4 |
| – | GĐ 4 | (chỉ truy xuất) BM25, embedding gốc | 80,6 | 68,3 | | | | |
| – | GĐ 4 | (chỉ truy xuất) vector, embedding gốc | 83,3 | 66,8 | | | | |
| 1 | GĐ 3–4 | RAG: hybrid [0.5, 0.5], embedding gốc | 89,8 | 73,1 | 71,3 | 81,5 | 54,2 | 9,2 |
| 2 | GĐ 5 | RAG: hybrid, embedding fine-tune (**production**) | 92,6 | 81,7 | **75,0** | **87,0** | 58,3 | 8,8 |
| 3 | GĐ 6 | + reranker và ngưỡng điểm | **96,3** | **83,4** | 73,6 | 88,0 | **66,7** | 11,8 |

- **Thêm RAG: +53 điểm** (18,1 → 71,3), đóng góp lớn nhất. Không có tài liệu, Qwen3-4B tự tin bịa (khóa luận "3 tháng"), không từ chối được câu ngoài phạm vi nào.
- **Fine-tune embedding: +3,7 điểm**, chủ yếu nhờ bớt nhầm văn bản; truy xuất tăng rõ hơn (MRR +8,6).
- **Reranker và ngưỡng: không tăng** (đợt chấm của nó: 73,6 so với 75,9 của production), xem bước 10.
- Đối chiếu: các bước tương ứng với Qwen3-1.7B (bước 4–8) cho 8,8 (không RAG) → 53,7 (RAG, embedding gốc) → 56,9 (fine-tune); cùng RAG và embedding fine-tune, đổi 1.7B sang 4B tăng khoảng 20 điểm.

**So sánh với gpt-6-luna** (gọi qua API OpenAI-compatible của bên thứ ba `api.shopaikey.com`, `reasoning_effort: low`; chủ dự án đồng ý gửi câu hỏi của bộ test qua service này cho các lần chạy dưới đây). Code: provider `openai` trong `src/rag.py`, config `finetuned_hybrid_api.yaml` (xem bước 9); câu trả lời và điểm trong `results/answers/finetuned_hybrid_api.csv`, `norag_luna.csv`.

| Cấu hình | LLM | Đúng | Trích dẫn | Từ chối đúng (12 câu) | Đúng khi gold trong top 5 | trang_trong | van_noi | tinh_huong | viet_tat | Giây/câu |
|---|---|---|---|---|---|---|---|---|---|---|
| Không RAG | Qwen3-4B Q4 | 18,1 | 0 | 0 | – | 10,9 | 25,7 | 19,0 | 10,5 | 2,4 |
| Không RAG | gpt-6-luna | 15,7 | 0 | 62,5 | – | 23,9 | 6,8 | 22,4 | 13,2 | 4,8 |
| RAG, embedding fine-tune | Qwen3-4B Q4 | 75,0 | 87,0 | 58,3 | 80,5 | 84,8 | 75,7 | 84,5 | 47,4 | 8,8 (CPU 2 luồng: 31–66) |
| RAG, embedding fine-tune | **gpt-6-luna** | **91,7** | **92,6** | **100** | **98,5** | **95,7** | **91,9** | **98,3** | **76,3** | 5,1 |

Hai dòng RAG chấm mù chung một đợt (`cham4`; luna hơn ở 37 câu, kém ở 4 câu). Hai dòng không RAG chấm ở hai đợt khác nhau (`cham6`, `cham7`). Chưa chạy luna với embedding gốc.

- **Không RAG, model lớn cũng không biết quy chế:** luna (15,7) ngang Qwen3-4B (18,1). Khác ở cách sai: luna thận trọng hơn (từ chối đúng 7,5/12 câu ngoài phạm vi; câu trong phạm vi thường khuyên chung chung "hỏi Phòng Đào tạo"), Qwen3-4B tự tin bịa. Khi khẳng định, luna vẫn sai (khóa luận "15 tuần", IELTS 6.5 quy đổi 8,0).
- **Có RAG, luna hơn Qwen3-4B 16,7 điểm:** cùng tài liệu, luna đọc và áp dụng gần như không sai (98,5% khi chunk đúng có trong top 5), không bịa câu ngoài phạm vi nào, mạnh hơn hẳn ở câu tình huống và câu viết tắt. Mức tăng nhờ RAG của luna (+76) lớn hơn của Qwen3-4B (+57): model càng mạnh càng tận dụng được tài liệu.
- **Nút thắt của luna là truy xuất:** trong 11 câu luna mất điểm, 7 câu do không lấy được chunk đúng (vd. hạn nộp KLTN lấy Phụ lục "t+20" thay vì Điều 9 "không quá 10 ngày").
- **Vì sao production vẫn là Qwen3-4B:** chạy ngay trong Space, không tốn tiền theo lượt hỏi, câu hỏi của người dùng không đi qua bên thứ ba, không phụ thuộc mạng (khi chạy test với luna đã mất mạng hai lần). Đổi lại chậm hơn nhiều trên CPU và kém luna khoảng 17 điểm. Nếu chuyển sang luna cần: khóa API trong Secrets của Space, giới hạn lượt hỏi và hạn mức chi tiêu, chấp nhận rủi ro dữ liệu và việc model phía sau proxy có thể thay đổi.

**Đầu ra:** `results/*.json`, `results/summary.md`, `results/answers/*.csv` (gitignored), phân tích lỗi ở trên, `configs/production.yaml` đã cập nhật.

**Tiêu chí hoàn thành:** có bảng so sánh đầy đủ và kết luận cấu hình dùng để triển khai. ✅ (chờ chủ dự án soát điểm chấm; nếu sửa nhiều, cập nhật bảng ở bước 5)

---

## Giai đoạn 7: Triển khai

**Công việc**
1. **Model repo:** embedding model fine-tune (đã push ở giai đoạn 5).
2. **Dataset repo** (`phongvt/uit-regulations`): `data/chunks.jsonl` và nội dung `artifacts/index/finetuned/` (`faiss.index`, `faiss_meta.json`, `bm25.pkl`, `index_info.json`).
3. **Space repo** (`phongvt/uit-bot`): `app.py`, `src/config.py`, `src/retriever.py`, `src/prompts.py`, `src/rag.py`, `configs/production.yaml`, `requirements-space.txt` (chỉ các thư viện cần cho serving, gồm `llama-cpp-python`; nên dùng wheel dựng sẵn cho CPU, vì build từ mã nguồn trên Space rất lâu), `README.md` có YAML header (`sdk: gradio`). Khi khởi động, app tải index từ dataset repo về `artifacts/index/finetuned/`.
4. Thêm Secret `HF_TOKEN` trong Space nếu repo model / dataset để private. LLM chạy ngay trong Space nên không cần API key.
5. Khi khởi động, app kiểm tra `index_info.json` khớp với config.
6. Giao diện: câu trả lời, nguồn trích dẫn, câu hỏi gợi ý, dòng lưu ý *"Thông tin mang tính tham khảo, vui lòng xác nhận với phòng ban liên quan"*.
7. Thử trên Space: thời gian khởi động (tải embedding model và file GGUF Qwen3-4B Q4_K_M 2,33 GB), thời gian trả lời trên CPU (trên M1 chỉ dùng CPU 2 luồng: 31–66 giây/câu). Nếu quá chậm: giao diện đã stream câu trả lời; giảm `final_k` / `max_new_tokens`, hoặc nâng phần cứng Space. Không quay lại Qwen3-1.7B nếu chưa cân nhắc: độ đúng giảm từ 76,9 xuống 55,6 (Giai đoạn 6).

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
