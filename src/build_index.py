"""Giai đoạn 3 và 6: build chỉ mục tìm kiếm từ chunks.jsonl.

Input : data/chunks.jsonl + một file trong configs/
Output: <index_dir trong config>/
        faiss.index, faiss_meta.json, bm25.pkl, index_info.json

Chạy: python -m src.build_index configs/baseline_hybrid.yaml
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
