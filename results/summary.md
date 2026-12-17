# Kết quả đánh giá

Bộ test: 120 câu (108 câu trong phạm vi), sha256 `a3ee831bce2c`.

## Truy xuất (%)

| Cấu hình | Chế độ | Trọng số | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@10 | ms/câu |
|---|---|---|---|---|---|---|---|---|
| baseline_bm25 | bm25 |  | 57.4 | 76.8 | 80.6 | 79.8 | 68.3 | 1.2 |
| baseline_hybrid | hybrid | [0.6, 0.4] | 61.1 | 83.3 | 85.2 | 84.0 | 72.2 | 21.8 |
| baseline_hybrid_equal | hybrid | [0.5, 0.5] | 61.1 | 84.3 | 89.8 | 88.6 | 73.1 | 21.7 |
| baseline_hybrid_q4b | hybrid | [0.5, 0.5] | 61.1 | 84.3 | 89.8 | 88.6 | 73.1 | 22.7 |
| baseline_vector | vector |  | 51.8 | 81.5 | 83.3 | 81.5 | 66.8 | 23.6 |
| finetuned_hybrid | hybrid | [0.5, 0.5] | 72.2 | 87.0 | 92.6 | 92.3 | 81.7 | 21.5 |
| finetuned_hybrid_api | hybrid | [0.5, 0.5] | 72.2 | 87.0 | 92.6 | 92.3 | 81.7 | 44.1 |
| finetuned_hybrid_p2 | hybrid | [0.5, 0.5] | 72.2 | 87.0 | 92.6 | 92.3 | 81.7 | 24.7 |
| finetuned_hybrid_q4b | hybrid | [0.5, 0.5] | 72.2 | 87.0 | 92.6 | 92.3 | 81.7 | 22.4 |
| finetuned_hybrid_q4b_rr | hybrid + rerank | [0.5, 0.5] | 72.2 | 92.6 | 96.3 | 95.8 | 83.4 | 1223.3 |
| finetuned_vector | vector |  | 78.7 | 92.6 | 93.5 | 92.6 | 85.1 | 21.0 |

## Hit@5 theo loại câu hỏi (%)

| Cấu hình | tinh_huong (n=29) | trang_trong (n=23) | van_noi (n=37) | viet_tat_khong_dau (n=19) |
|---|---|---|---|---|
| baseline_bm25 | 93.1 | 73.9 | 78.4 | 73.7 |
| baseline_hybrid | 96.5 | 95.7 | 86.5 | 52.6 |
| baseline_hybrid_equal | 96.5 | 95.7 | 86.5 | 79.0 |
| baseline_hybrid_q4b | 96.5 | 95.7 | 86.5 | 79.0 |
| baseline_vector | 100.0 | 100.0 | 86.5 | 31.6 |
| finetuned_hybrid | 100.0 | 95.7 | 91.9 | 79.0 |
| finetuned_hybrid_api | 100.0 | 95.7 | 91.9 | 79.0 |
| finetuned_hybrid_p2 | 100.0 | 95.7 | 91.9 | 79.0 |
| finetuned_hybrid_q4b | 100.0 | 95.7 | 91.9 | 79.0 |
| finetuned_hybrid_q4b_rr | 100.0 | 100.0 | 97.3 | 84.2 |
| finetuned_vector | 100.0 | 100.0 | 97.3 | 68.4 |

## Câu trả lời (chấm tay, %)

| Cấu hình | Đã chấm | Đúng | Trích dẫn đúng | Từ chối nhầm | Từ chối đúng (ngoài phạm vi) | Đúng khi gold trong top 5 | Đúng khi trượt |
|---|---|---|---|---|---|---|---|
| baseline_hybrid_equal | 108/108 | 53.7 | 58.3 | 3.7 | 54.2 | 57.7 | 18.2 |
| baseline_hybrid_q4b | 108/108 | 71.3 | 81.5 | 1.8 | 54.2 | 76.8 | 22.7 |
| finetuned_hybrid | 108/108 | 56.9 | 57.4 | 1.8 | 79.2 | 61.0 | 6.2 |
| finetuned_hybrid_api | 108/108 | 91.7 | 92.6 | 0.9 | 100.0 | 98.5 | 6.2 |
| finetuned_hybrid_p2 | 108/108 | 56.9 | 77.8 | 3.7 | 66.7 | 60.0 | 18.8 |
| finetuned_hybrid_q4b | 108/108 | 76.8 | 88.0 | 0.9 | 58.3 | 82.5 | 6.2 |
| finetuned_hybrid_q4b_rr | 108/108 | 73.6 | 88.0 | 3.7 | 66.7 | 77.0 | 31.2 |
| finetuned_vector | 108/108 | 58.8 | 58.3 | 3.7 | 58.3 | 61.9 | 14.3 |
