"""Prompt cho LLM.

Quy tắc:
- Chỉ trả lời dựa trên tài liệu được cung cấp.
- Luôn trích dẫn tên văn bản và Điều.
- Nói rõ khi tài liệu không có thông tin, gợi ý phòng ban liên hệ.
- Phân biệt đối tượng áp dụng (chương trình chuẩn, Tài năng, Tiên tiến, Song ngành…).

Model nhỏ (Qwen3-1.7B) làm theo quy tắc ngắn, cụ thể tốt hơn đoạn văn dài, nên system prompt
viết thành danh sách gạch đầu dòng và có một ví dụ cách trích dẫn.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document

SYSTEM_PROMPT = """Bạn là UIT Bot, trợ lý trả lời câu hỏi của sinh viên Trường Đại học Công nghệ Thông tin (ĐHQG-HCM) về quy chế, quy định, quy trình của Trường.

Quy tắc:
1. Chỉ dùng thông tin trong phần TÀI LIỆU, giữ đúng con số, thời hạn, mức tiền như trong tài liệu. Không phải tài liệu nào cũng liên quan đến câu hỏi: đọc hết rồi chỉ dùng tài liệu liên quan.
2. Mỗi văn bản chỉ áp dụng cho đối tượng ghi ở dòng "Áp dụng cho". Khi dùng quy định riêng của một chương trình (Tài năng, Tiên tiến, song ngành…), mở đầu ý đó bằng "Đối với sinh viên <tên chương trình>:". Nếu câu hỏi không nói sinh viên thuộc chương trình nào mà các văn bản quy định khác nhau, nêu từng trường hợp.
3. Cuối mỗi ý ghi nguồn bằng cách chép nguyên dòng "Trích dẫn" của tài liệu đã dùng, ví dụ: (Quy định về Khóa luận tốt nghiệp cho bậc đại học hệ chính quy, Điều 4). Không tự đặt số Điều, không ghi số thứ tự tài liệu như [1], [2].
4. Trả lời bằng tiếng Việt, ngắn gọn, đi thẳng vào câu hỏi. Không chép lại câu hỏi, không viết "Câu hỏi:" hay "Trả lời:". Dùng gạch đầu dòng khi có nhiều ý hoặc nhiều bước.
5. Chỉ khi KHÔNG tài liệu nào có thông tin trả lời câu hỏi, mới trả lời đúng một câu "Các văn bản hiện có không đề cập đến vấn đề này." kèm gợi ý đơn vị liên hệ: Phòng Đào tạo Đại học (học vụ, đăng ký học phần, thi, khóa luận, tốt nghiệp), Phòng Công tác Sinh viên (khen thưởng, kỷ luật, học bổng, hồ sơ sinh viên), Phòng Kế hoạch Tài chính (học phí), Văn phòng Các chương trình Đặc biệt (Chương trình Tiên tiến, Tài năng); vấn đề không thuộc các đơn vị này thì đề nghị sinh viên hỏi đơn vị phụ trách. Đã trả lời được thì không thêm câu này."""

USER_TEMPLATE = """CÂU HỎI: {question}

TÀI LIỆU:

{context}

---

Dựa vào TÀI LIỆU trên, trả lời câu hỏi: {question}"""


def locator(path: list[str]) -> str | None:
    """Vị trí ngắn để trích dẫn: 'Điều 4', 'Phụ lục 1', 'mục IV', 'Quyết định ban hành'."""
    sub = path[1:]
    for p in sub:
        if m := re.match(r"Điều\s+(\d+)", p):
            return f"Điều {m.group(1)}"
    for p in sub:
        if m := re.match(r"(?i)phụ lục\s*([IVX]+|\d+)?", p):
            return f"Phụ lục {m.group(1)}" if m.group(1) else p  # phụ lục không số: dùng cả tên phụ lục
    if sub:
        if m := re.match(r"([IVX]+|\d+)\.", sub[0]):
            return f"mục {m.group(1)}"
        if sub[0] == "Quyết định ban hành":
            return sub[0]
    return None


def citation(m: dict) -> str:
    loc = locator(m.get("path", []))
    return f"({m['title']}, {loc})" if loc else f"({m['title']})"


def vn_date(s: str | None) -> str | None:
    """'2025-11-26' -> '26/11/2025', '2023-08' -> '08/2023'; giá trị khác (HK2 2025-2026) giữ nguyên."""
    if not s:
        return None
    parts = s.split("-")
    if len(parts) in (2, 3) and all(x.isdigit() for x in parts) and len(parts[0]) == 4:
        return "/".join(reversed(parts))
    return s


def format_doc(i: int, doc: Document) -> str:
    m = doc.metadata
    info = []
    if m.get("so_hieu"):
        info.append(f"số {m['so_hieu']}")
    if m.get("ngay_ban_hanh"):
        info.append(f"ban hành {vn_date(m['ngay_ban_hanh'])}")
    if m.get("effective") and m.get("effective") != m.get("ngay_ban_hanh"):
        info.append(f"hiệu lực từ {vn_date(m['effective'])}")
    lines = [f"[{i}] {m['title']}" + (f" ({', '.join(info)})" if info else "")]
    if m.get("doi_tuong"):
        lines.append(f"Áp dụng cho: {m['doi_tuong']}")
    sub = m.get("path", [])[1:]
    if sub:
        lines.append(f"Vị trí: {' > '.join(sub)}")
    lines.append(f"Trích dẫn: {citation(m)}")
    body = doc.page_content
    if m.get("context") and body.startswith(m["context"]):
        body = body[len(m["context"]):].lstrip("\n")
    return "\n".join(lines) + "\n\n" + body


def format_docs(docs: list[Document]) -> str:
    return "\n\n---\n\n".join(format_doc(i, d) for i, d in enumerate(docs, 1))


def build_messages(question: str, docs: list[Document]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=format_docs(docs), question=question.strip())},
    ]


def part_label(chunk_id: str) -> str | None:
    """Phần của một mục bị chia nhỏ, lấy từ đuôi chunk_id: _k1-k3 -> 'khoản 1-3', _b6-b9 -> 'bước 6-9', _p2 -> 'phần 2'."""
    tail = chunk_id.rsplit("_", 1)[-1]
    if m := re.fullmatch(r"([kb])(\d+[a-z]?)(?:-[kb](\d+[a-z]?))?", tail):
        name = {"k": "khoản", "b": "bước"}[m.group(1)]
        return f"{name} {m.group(2)}" + (f"-{m.group(3)}" if m.group(3) else "")
    if m := re.fullmatch(r"p(\d+)", tail):
        return f"phần {m.group(1)}"
    return None


def source_label(doc: Document) -> str:
    """Nhãn nguồn hiển thị trên giao diện: tên văn bản, vị trí, trang."""
    m = doc.metadata
    where = " > ".join(m.get("path", [])[1:])
    if part := part_label(m["chunk_id"]):
        where = f"{where} ({part})" if where else part
    pages = f"trang {m['page_start']}" if m["page_start"] == m["page_end"] else f"trang {m['page_start']}-{m['page_end']}"
    so = f" ({m['so_hieu']})" if m.get("so_hieu") else ""
    return f"{m['title']}{so}" + (f" — {where}" if where else "") + f", {pages}"
