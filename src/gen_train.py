"""Giai đoạn 5: sinh dữ liệu fine-tune embedding.

Input : data/chunks.jsonl
Output: data/train/train.jsonl  (anchor, positive, negative)
        data/train/val.jsonl    (question, gold_chunk_ids)

- Sinh 5–10 câu hỏi kiểu sinh viên cho mỗi chunk bằng LLM.
- Lọc câu trùng, câu chép nguyên văn.
- Đào hard negatives bằng model gốc.
- Chia train / val theo chunk.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
