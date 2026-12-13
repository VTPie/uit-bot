"""Giai đoạn 4 và 6: đánh giá một cấu hình trên bộ test.

Input : một file trong configs/ + data/eval/test.jsonl
Output: results/<tên config>.json          (Recall@1/3/5, MRR@10, theo loại câu hỏi)
        results/errors/<tên config>.jsonl  (các câu sai, dùng để phân tích lỗi)

Chạy: python -m src.evaluate configs/baseline_hybrid.yaml
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
