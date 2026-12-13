"""Giai đoạn 2: chia Markdown đã soát thành chunk.

Input : data/processed/*.md (có YAML metadata ở đầu file)
Output: data/chunks.jsonl

- Quy định: cắt theo Điều, Điều dài thì cắt theo Khoản.
- Quy trình: cắt theo mục, mỗi mô tả sơ đồ là một chunk (content_type=diagram).
- Hướng dẫn / thông báo: cắt theo mục hoặc theo bước.
- Mỗi chunk bắt đầu bằng đường dẫn ngữ cảnh: "<văn bản> > Chương … > Điều …".
- Không cắt ngang bảng hoặc mô tả sơ đồ.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
