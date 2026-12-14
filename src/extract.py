"""Giai đoạn 1: trích xuất PDF sang Markdown thô.

Input : knowledge/*.pdf
Output: data/raw_md/<tên file>.md (ghi đè mỗi lần chạy)
        data/processed/<tên file>.md (chỉ chép sang khi chưa có, để soát tay)

Cách trích xuất của từng file khai báo trong configs/extract.yaml:
- docling     : file có lớp text; Docling dựng bảng và bố cục, chỉ OCR vùng ảnh.
- docling_ocr : file scan; xoay trang (cờ /Rotate của PDF + Tesseract OSD),
                rồi Docling OCR toàn trang bằng Apple Vision (hoặc Tesseract).
- pdfplumber  : file 27; pdfplumber với x_tolerance=1.5 để không dính chữ.

Làm sạch tự động: chuẩn hóa Unicode NFC, bỏ số trang và header/footer lặp,
bỏ quốc hiệu / tiêu ngữ / tên cơ quan ở đầu văn bản, bỏ khối "Nơi nhận" + chữ ký
và chữ OCR từ con dấu, bỏ bảng mục lục, chuẩn hóa heading:
- "Chương ..." thành "## Chương ...", "Điều N. <tên điều>" thành "### Điều N. ...";
- các heading khác Docling nhận ra thành "#### ...";
- Khoản ("1.", "a)") giữ nguyên dạng dòng, chunking sẽ tách sau.
Mỗi trang bắt đầu bằng dấu "<!-- page: N -->" để giữ số trang cho trích dẫn.

Chạy:
    python -m src.extract configs/extract.yaml
    python -m src.extract configs/extract.yaml --only 16 27   # chỉ chạy vài file
    python -m src.extract configs/extract.yaml --no-copy      # chạy thử, không chép sang processed/
    python -m src.extract configs/extract.yaml --overwrite-processed   # ghi đè processed/ (mất phần sửa tay)
"""

from __future__ import annotations

import argparse
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import pymupdf

from src.config import load_config, resolve

PAGE_MARK = "<!-- page: {} -->"


# ---------------------------------------------------------------------------
# Xoay trang
# ---------------------------------------------------------------------------

def osd_rotation(page: pymupdf.Page, min_conf: float) -> int:
    """Góc cần xoay thêm (0/90/180/270) theo Tesseract OSD, tính trên trang đã áp dụng cờ /Rotate."""
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        page.get_pixmap(dpi=150).save(f.name)
        out = subprocess.run(
            ["tesseract", f.name, "-", "--psm", "0"], capture_output=True, text=True
        ).stdout
    rot = re.search(r"Rotate: (\d+)", out)
    conf = re.search(r"Orientation confidence: ([\d.]+)", out)
    if not rot or not conf or float(conf.group(1)) < min_conf:
        return 0
    return int(rot.group(1)) % 360


def upright_copy(pdf: Path, cfg: dict[str, Any], tmpdir: Path) -> tuple[Path, list[int]]:
    """Tạo bản PDF đã xoay đúng chiều. Trả về (đường dẫn, danh sách trang đã xoay thêm)."""
    if not cfg["ocr"].get("auto_rotate", True):
        return pdf, []
    if shutil.which("tesseract") is None:
        print("  ! Không tìm thấy tesseract, bỏ qua bước tự xoay trang (brew install tesseract)")
        return pdf, []
    doc = pymupdf.open(pdf)
    rotated = []
    for page in doc:
        extra = osd_rotation(page, cfg["ocr"].get("osd_min_confidence", 5.0))
        if extra:
            # pymupdf: rotation tính theo chiều kim đồng hồ, cộng dồn với cờ /Rotate sẵn có.
            page.set_rotation((page.rotation + extra) % 360)
            rotated.append(page.number + 1)
    if not rotated:
        return pdf, []
    out = tmpdir / pdf.name
    doc.save(out)
    return out, rotated


# ---------------------------------------------------------------------------
# Docling
# ---------------------------------------------------------------------------

def ocr_engine(cfg: dict[str, Any]) -> str:
    engine = cfg["ocr"].get("engine", "ocrmac")
    if engine == "ocrmac" and sys.platform != "darwin":
        print("  ! Apple Vision (ocrmac) chỉ có trên macOS, chuyển sang Tesseract. Kết quả sẽ kém hơn.")
        return "tesseract"
    return engine


def make_converter(cfg: dict[str, Any], full_page_ocr: bool):
    """Docling luôn bật OCR để đọc được chữ trong ảnh chèn (sơ đồ).

    - full_page_ocr=False (file có lớp text): chỉ OCR vùng ảnh, chữ thường đọc từ lớp text.
    - full_page_ocr=True (file scan): OCR toàn trang, bỏ qua lớp text cũ nếu có.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        OcrMacOptions,
        PdfPipelineOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
    opts.images_scale = cfg["ocr"].get("images_scale", 2.0)
    if ocr_engine(cfg) == "ocrmac":
        opts.ocr_options = OcrMacOptions(
            lang=cfg["ocr"].get("ocrmac_lang", ["vi-VT"]), force_full_page_ocr=full_page_ocr
        )
    else:
        opts.ocr_options = TesseractCliOcrOptions(
            lang=cfg["ocr"].get("tesseract_lang", ["vie"]), force_full_page_ocr=full_page_ocr
        )
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


PICTURE_NOTE = "> [Hình: chữ OCR thô từ ảnh, cần viết lại thành các bước]"
# Khối chữ trong ảnh ngắn hơn ngưỡng này là con dấu / chữ ký / logo, không phải sơ đồ.
# Khảo sát 14 file: con dấu và chữ ký dài 16–100 ký tự, sơ đồ ngắn nhất 156 ký tự.
MIN_PICTURE_CHARS = 120
# Khối có chữ kiểu chữ ký thì bỏ nếu chưa dài tới mức một sơ đồ thật.
RE_SIGNATURE_WORDS = re.compile(r"HI[ỆẸÊEỂ]U\s*TR|TRƯỞNG PHÒNG|Đã ký", re.IGNORECASE)
MAX_SIGNATURE_CHARS = 250


def picture_text(doc, pic) -> tuple[str, bool]:
    """Chữ OCR nằm trong một ảnh, xếp từ trên xuống, trái sang phải.

    Docling giữ chữ trong ảnh làm phần tử con của ảnh nhưng không đưa vào Markdown,
    nên phải lấy riêng. Trả về (khối chữ, đã_bỏ): khối rỗng nếu ảnh không có chữ
    hoặc là con dấu / chữ ký (đã_bỏ=True khi có chữ nhưng bị bỏ).
    """
    from docling_core.types.doc import TextItem

    items = []
    for item, _ in doc.iterate_items(root=pic, with_groups=False, traverse_pictures=True):
        if isinstance(item, TextItem) and item.text.strip() and item.prov:
            b = item.prov[0].bbox.to_top_left_origin(doc.pages[item.prov[0].page_no].size.height)
            items.append((b.t, b.l, item.text.strip()))
    n_chars = sum(len(t) for *_, t in items)
    if n_chars == 0:
        return "", False
    all_text = " ".join(t for *_, t in items)
    if n_chars < MIN_PICTURE_CHARS or (
        RE_SIGNATURE_WORDS.search(all_text) and n_chars < MAX_SIGNATURE_CHARS
    ):
        return "", True
    # Gom thành hàng: các ô có cạnh trên chênh nhau dưới 8pt coi là cùng hàng.
    items.sort()
    rows: list[list[tuple[float, float, str]]] = []
    for it in items:
        if rows and abs(it[0] - rows[-1][0][0]) < 8:
            rows[-1].append(it)
        else:
            rows.append([it])
    lines = [" | ".join(t for _, _, t in sorted(r, key=lambda x: x[1])) for r in rows]
    return "\n".join([PICTURE_NOTE] + [f"> {l}" for l in lines]), False


def docling_pages(converter, pdf: Path) -> tuple[list[str], int]:
    """Markdown từng trang và số khối chữ trong ảnh đã bỏ (con dấu, chữ ký)."""
    from docling_core.types.doc import PictureItem

    doc = converter.convert(str(pdf)).document
    n = pymupdf.open(pdf).page_count
    pages, dropped = [], 0
    for i in range(1, n + 1):
        md = doc.export_to_markdown(page_no=i)
        # Thay lần lượt từng chỗ đánh dấu ảnh bằng chữ OCR trong ảnh đó (nếu có).
        pics = [it for it, _ in doc.iterate_items(page_no=i) if isinstance(it, PictureItem)]
        for pic in pics:
            if "<!-- image -->" not in md:
                break
            block, was_dropped = picture_text(doc, pic)
            dropped += was_dropped
            md = md.replace("<!-- image -->", block, 1)
        pages.append(md)
    return pages, dropped


# ---------------------------------------------------------------------------
# pdfplumber (file 27)
# ---------------------------------------------------------------------------

def pdfplumber_pages(pdf: Path) -> list[str]:
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf) as p:
        for page in p.pages:
            pages.append(fix_plumber_lines((page.extract_text(x_tolerance=1.5) or "").splitlines()))
    return pages


def fix_plumber_lines(lines: list[str]) -> str:
    """Sửa lỗi bố cục của pdfplumber.

    - Ký hiệu đầu dòng "o" bị đẩy xuống thành một dòng riêng ngay sau dòng đầu của mục:
      bỏ dòng "o" và đánh dấu dòng trước nó là một mục danh sách.
    - "o " ở đầu dòng thành "- ".
    - "- " ở đầu dòng (mục con trong tài liệu gốc) thụt vào thành "  - ".
    - Dòng bắt đầu bằng chữ thường là phần tiếp của dòng trước: nối lại.
    """
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line == "o":
            if out and not out[-1].startswith("- "):
                out[-1] = "- " + out[-1]
            continue
        if line.startswith("- "):
            line = "  " + line
        elif line.startswith("o "):
            line = "- " + line[2:]
        if out and line[0].islower():
            out[-1] = f"{out[-1]} {line}"
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Làm sạch
# ---------------------------------------------------------------------------

RE_HEADING = re.compile(r"^#+\s*")
RE_CHUONG = re.compile(r"^(?:-\s*)?(CHƯƠNG|Chương)\s+([IVXLC]+|\d+)\b\.?\s*(.*)$")
RE_DIEU = re.compile(r"^(?:-\s*)?\**Đi[ềêếeé]u\s+(\d+)\s*[.:]\**\s*(.*)$")
RE_PAGE_NO = re.compile(r"^[-–\s]*\d{1,3}[-–\s]*$")


def clean_page(md: str) -> str:
    md = unicodedata.normalize("NFC", md)
    md = md.replace("<!-- image -->", "")
    lines = [l.rstrip() for l in md.splitlines()]

    # Bỏ số trang đứng một mình ở đầu hoặc cuối trang.
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    for i in nonempty[:1] + nonempty[-1:]:
        if RE_PAGE_NO.match(lines[i]):
            lines[i] = ""

    out = []
    for line in lines:
        is_heading = bool(RE_HEADING.match(line))
        text = RE_HEADING.sub("", line).strip() if is_heading else line
        bare = text.strip()
        if m := RE_CHUONG.match(bare):
            out.append(f"## Chương {m.group(2)}" + (f". {m.group(3)}" if m.group(3) else ""))
        elif (m := RE_DIEU.match(bare)) and len(bare) < 150 and not bare.endswith((".", ";", ",")):
            # Tên Điều thường ngắn và không có dấu chấm cuối; câu dài kết thúc bằng "."
            # (ví dụ "Điều 1. Ban hành kèm theo..." trong phần Quyết định) giữ là đoạn văn.
            out.append(f"### Điều {m.group(1)}. {m.group(2)}".rstrip())
        elif is_heading and bare:
            out.append(f"#### {bare}")
        else:
            out.append(line)
    text = "\n".join(out)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# Quốc hiệu và tên cơ quan ở đầu văn bản (có cả biến thể do OCR sai dấu): so khớp trên
# chữ đã bỏ dấu, viết hoa. Chỉ bỏ dòng khớp TRỌN VẸN, dòng có thêm chữ khác thì giữ.
LETTERHEAD_PATTERNS = [
    r"DAI HOC QUOC GIA (TP\.? ?HCM|THANH PHO HO CHI MINH)( TRUONG DAI HOC CONG NGHE THONG TIN)?",
    r"CONG HOA XA HOI CHU NGHIA VIET NAM( DOC LAP ?- ?TU DO ?- ?HANH PHUC)?",
    r"DOC LAP ?- ?TU DO ?- ?HANH PHUC",
    r"TRUONG (DAI HOC|DH) CONG NGHE THONG TIN",
]
RE_LETTERHEAD = re.compile("|".join(f"(?:{p})" for p in LETTERHEAD_PATTERNS))


def ascii_upper(text: str) -> str:
    """Bỏ dấu tiếng Việt, viết hoa, gộp khoảng trắng: "Độc lập -Tự do" -> "DOC LAP -TU DO"."""
    text = unicodedata.normalize("NFD", text.replace("Đ", "D").replace("đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip().upper()


def strip_letterhead(page: str) -> tuple[str, int]:
    """Bỏ các dòng quốc hiệu, tiêu ngữ, tên cơ quan ("ĐẠI HỌC QUỐC GIA TP.HCM TRƯỜNG ĐẠI HỌC
    CÔNG NGHỆ THÔNG TIN", "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc").
    Giữ dòng "HIỆU TRƯỞNG TRƯỜNG ĐẠI HỌC ..." (thẩm quyền ban hành). Trả về (trang, số dòng đã bỏ)."""
    out, removed = [], 0
    for line in page.splitlines():
        bare = RE_HEADING.sub("", line)
        if not line.startswith(">") and RE_LETTERHEAD.fullmatch(ascii_upper(bare)):
            removed += 1
            continue
        out.append(line)
    if not removed:
        return page, 0
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip(), removed


RE_SIGNATURE_START = re.compile(
    r"Nơi nhận|^(?:#+\s*)?(?:KT|TL|TM|Q)\.\s*HI[ỆẸ]U TRƯỞNG|^(?:#+\s*)?HI[ỆẸ]U TRƯỞNG\s*$"
)
RE_CONTENT_HEADING = re.compile(r"^#{2,3} (Chương|Điều)\b")
MAX_SIGNATURE_LINES = 20


def strip_signature(page: str) -> tuple[str, int]:
    """Cắt khối "Nơi nhận" + chữ ký (chức vụ, "(Đã ký)", tên người ký) ở cuối trang.

    Cắt từ dòng đầu tiên khớp RE_SIGNATURE_START đến hết trang, kể cả khi khối này bị
    Docling dựng thành bảng. Chỉ cắt khi phần bị cắt ngắn và không chứa heading Chương/Điều,
    để không xóa nhầm nội dung. Trả về (trang đã cắt, số dòng có chữ đã bỏ).
    """
    lines = page.splitlines()
    removed = 0
    for j, line in enumerate(lines):
        if line.startswith(">") or not RE_SIGNATURE_START.search(line):
            continue
        rest = [l for l in lines[j:] if l.strip()]
        if len(rest) <= MAX_SIGNATURE_LINES and not any(RE_CONTENT_HEADING.match(l) for l in rest):
            lines, removed = lines[:j], len(rest)
        break
    # Tên người ký có khi đứng riêng ở cuối trang (chức vụ nằm trong ảnh con dấu đã bỏ,
    # hoặc tên đứng trước dòng "Nơi nhận"): bỏ dòng cuối nếu trông như họ tên người.
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and is_person_name(lines[-1]):
        lines.pop()
        removed += 1
    return ("\n".join(lines).rstrip(), removed) if removed else (page, 0)


def is_person_name(line: str) -> bool:
    """Dòng chỉ gồm 3–5 từ viết hoa chữ cái đầu, không số, không dấu câu: ví dụ "Nguyễn Lưu Thùy Ngân"."""
    words = line.strip().split()
    return 3 <= len(words) <= 5 and all(w.isalpha() and w[0].isupper() and w[1:].islower() for w in words)


# Bảng mục lục: phần lớn dòng là tên Chương/Điều/Phụ lục kèm dấu chấm dẫn hoặc số trang.
# Mục lục không có nội dung riêng, lại dễ được truy xuất thay cho Điều thật nên bỏ hẳn.
RE_TOC_ENTRY = re.compile(r"^(chương|điều|điêu|phụ lục)\b", re.IGNORECASE)
RE_TOC_LEADER = re.compile(r"\.{5,}|…{3,}")
RE_TOC_PAGE_CELL = re.compile(r"\|\s*[.,‚]*\s*\d{1,3}\s*\|$")  # số trang nằm ô riêng
RE_TOC_PAGE_END = re.compile(r"[^\d\s|]\s+\d{1,3}\s*\|$")  # số trang dính cuối ô: "... ĐATN 2 |"
RE_TOC_TITLE = re.compile(r"M[UO]C LUC|NOI DUNG")  # so trên chữ bỏ dấu; OCR có khi đọc "MỌC LỤC"
MIN_TOC_ENTRIES = 3


def table_rows(block: str) -> list[str] | None:
    """Các dòng dữ liệu của một khối bảng Markdown (bỏ dòng ngăn |---|), None nếu không phải bảng."""
    lines = [l.strip() for l in block.splitlines() if l.strip()]
    if not lines or not all(l.startswith("|") for l in lines):
        return None
    return [l for l in lines if not re.fullmatch(r"\|[\s|:-]*\|", l)]


def first_cell(row: str) -> str:
    return next((c.strip() for c in row.strip("|").split("|") if c.strip()), "")


def is_toc_table(rows: list[str], continuation: bool) -> bool:
    entries = sum(bool(RE_TOC_ENTRY.match(first_cell(r))) for r in rows)
    has_page_ref = any(RE_TOC_LEADER.search(r) or RE_TOC_PAGE_CELL.search(r) or RE_TOC_PAGE_END.search(r) for r in rows)
    if continuation:  # phần mục lục tràn sang đầu trang sau
        return has_page_ref or entries > 0
    return has_page_ref and entries >= MIN_TOC_ENTRIES and entries * 2 >= len(rows)


def is_toc_title(block: str) -> bool:
    block = block.strip()
    return block.startswith("#") and "\n" not in block and bool(RE_TOC_TITLE.fullmatch(ascii_upper(RE_HEADING.sub("", block))))


def strip_toc(pages: list[str]) -> tuple[list[str], list[int]]:
    """Bỏ bảng mục lục (và tiêu đề MỤC LỤC / NỘI DUNG ngay trước nó). Trả về các trang đã bỏ."""
    result, removed = [], []
    prev_ended_with_toc = False
    for no, page in enumerate(pages, 1):
        blocks = re.split(r"\n\s*\n", page)
        keep: list[str] = []
        ended_with_toc = False
        for bi, block in enumerate(blocks):
            rows = table_rows(block)
            continuation = prev_ended_with_toc and bi == 0
            if rows and is_toc_table(rows, continuation):
                if keep and is_toc_title(keep[-1]):
                    keep.pop()
                if no not in removed:
                    removed.append(no)
                ended_with_toc = True
                continue
            if block.strip():
                ended_with_toc = False
            keep.append(block)
        prev_ended_with_toc = ended_with_toc
        result.append("\n\n".join(keep).strip())
    return result, removed


def drop_repeated_edges(pages: list[str]) -> list[str]:
    """Bỏ header/footer lặp: dòng đầu hoặc cuối xuất hiện ở ít nhất 3 trang và một nửa số trang."""
    if len(pages) < 3:
        return pages
    edges: Counter[str] = Counter()
    for p in pages:
        lines = [l.strip() for l in p.splitlines() if l.strip()]
        edges.update({lines[0], lines[-1]} if lines else set())
    limit = max(3, len(pages) // 2)
    repeated = {l for l, c in edges.items() if c >= limit and not l.startswith(("#", "|"))}
    if not repeated:
        return pages
    result = []
    for p in pages:
        lines = p.splitlines()
        idx = [i for i, l in enumerate(lines) if l.strip()]
        for i in idx[:1] + idx[-1:]:
            if lines[i].strip() in repeated:
                lines[i] = ""
        result.append("\n".join(lines).strip())
    return result


# ---------------------------------------------------------------------------
# Chạy
# ---------------------------------------------------------------------------

def front_matter(pdf: Path, method: str, cfg: dict[str, Any], n_pages: int, rotated: list[int]) -> str:
    if method.startswith("docling"):
        engine = "ocrmac (Apple Vision)" if ocr_engine(cfg) == "ocrmac" else "tesseract"
        scope = "toàn trang" if method == "docling_ocr" else "chỉ vùng ảnh"
        ocr = f"{engine}, {scope}"
        if sys.platform == "darwin":
            ocr += f", macOS {platform.mac_ver()[0]}"
    else:
        ocr = "none"
    lines = [
        "---",
        f"doc_id: {pdf.stem}",
        f"source: {pdf.relative_to(resolve('.')).as_posix()}",
        f"method: {method}",
        f"ocr: {ocr}",
        f"pages: {n_pages}",
    ]
    if rotated:
        lines.append(f"rotated_pages: {rotated}")
    lines += [f"extracted_at: {date.today().isoformat()}", "---", ""]
    return "\n".join(lines)


def extract_file(pdf: Path, method: str, cfg: dict[str, Any], converters: dict[str, Any]) -> str:
    rotated: list[int] = []
    with tempfile.TemporaryDirectory() as tmp:
        if method == "pdfplumber":
            pages = pdfplumber_pages(pdf)
        elif method in ("docling", "docling_ocr"):
            full_ocr = method == "docling_ocr"
            src = pdf
            if full_ocr:
                src, rotated = upright_copy(pdf, cfg, Path(tmp))
                if rotated:
                    print(f"  xoay thêm trang {rotated}")
            if method not in converters:
                converters[method] = make_converter(cfg, full_page_ocr=full_ocr)
            pages, dropped = docling_pages(converters[method], src)
            if dropped:
                print(f"  bỏ {dropped} khối chữ trong ảnh (con dấu, chữ ký)")
        else:
            raise ValueError(f"{pdf.name}: cách trích xuất không hợp lệ '{method}'")

    pages = [clean_page(p) for p in pages]
    n_letterhead = 0
    for i, p in enumerate(pages):
        pages[i], n = strip_letterhead(p)
        n_letterhead += n
    if n_letterhead:
        print(f"  bỏ {n_letterhead} dòng quốc hiệu / tên cơ quan")
    signed = []
    for i, p in enumerate(pages):
        pages[i], n = strip_signature(p)
        if n:
            signed.append(f"{i + 1} ({n} dòng)")
    if signed:
        print(f"  bỏ khối Nơi nhận / chữ ký ở trang {', '.join(signed)}")
    pages, toc_pages = strip_toc(pages)
    if toc_pages:
        print(f"  bỏ bảng mục lục ở trang {', '.join(map(str, toc_pages))}")
    pages = drop_repeated_edges(pages)
    body = "\n\n".join(f"{PAGE_MARK.format(i)}\n\n{p}".rstrip() for i, p in enumerate(pages, 1))
    return front_matter(pdf, method, cfg, len(pages), rotated) + "\n" + body + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="file config, ví dụ configs/extract.yaml")
    ap.add_argument("--only", nargs="+", help="chỉ chạy các file có số đầu tên này, ví dụ: --only 16 27")
    ap.add_argument("--no-copy", action="store_true", help="không chép sang processed/ (dùng khi chạy thử)")
    ap.add_argument(
        "--overwrite-processed",
        action="store_true",
        help="ghi đè cả file đã có trong processed/ (MẤT phần đã sửa tay; chỉ dùng trước khi soát)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    in_dir, out_dir = resolve(cfg["input_dir"]), resolve(cfg["output_dir"])
    proc_dir = resolve(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = cfg["files"]
    missing = [p.stem for p in in_dir.glob("*.pdf") if p.stem not in files]
    if missing:
        print(f"! Có PDF chưa khai báo trong config, bỏ qua: {missing}")
    if args.only:
        files = {k: v for k, v in files.items() if k.split("-")[0] in args.only}

    converters: dict[str, Any] = {}
    for stem, method in files.items():
        pdf = in_dir / f"{stem}.pdf"
        print(f"- {pdf.name} [{method}]")
        t = time.time()
        md = extract_file(pdf, method, cfg, converters)
        (out_dir / f"{stem}.md").write_text(md, encoding="utf-8")
        note = ""
        proc = proc_dir / f"{stem}.md"
        if not args.no_copy and (args.overwrite_processed or not proc.exists()):
            note = ", đã ghi đè processed/" if proc.exists() else ", đã chép sang processed/"
            shutil.copyfile(out_dir / f"{stem}.md", proc)
        print(f"  xong trong {time.time() - t:.1f}s{note}")


if __name__ == "__main__":
    main()
