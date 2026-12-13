"""Giai đoạn 1: trích xuất PDF sang Markdown thô.

Input : knowledge/*.pdf
Output: data/raw_md/<tên file>.md

- File có text: đọc trực tiếp (file 27 dùng pdfplumber, x_tolerance=1.5).
- File scan: xoay trang về đúng chiều rồi OCR.
- Làm sạch tự động: chuẩn hóa Unicode NFC, bỏ header/footer, nối dòng,
  đánh dấu Chương / Điều / Khoản thành heading Markdown.

Kết quả ở data/raw_md/ chưa soát tay. Bản đã soát đặt ở data/processed/,
để chạy lại script này không ghi đè lên phần đã sửa tay.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
