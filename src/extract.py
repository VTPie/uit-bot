"""Giai đoạn 1: trích xuất PDF sang Markdown thô.

Input : knowledge/*.pdf
Output: data/raw_md/<tên file>.md (ghi đè mỗi lần chạy)
        data/processed/<tên file>.md (chỉ chép sang khi chưa có, để soát tay)

Cách trích xuất của từng file khai báo trong configs/extract.yaml:
- docling     : file có lớp text; Docling dựng bảng và bố cục, không OCR.
- docling_ocr : file scan; xoay trang (cờ /Rotate của PDF + Tesseract OSD),
                rồi Docling OCR toàn trang bằng Apple Vision (hoặc Tesseract).
- pdfplumber  : file 27; pdfplumber với x_tolerance=1.5 để không dính chữ.

Làm sạch tự động: chuẩn hóa Unicode NFC, bỏ số trang và header/footer lặp,
bỏ chỗ đánh dấu ảnh, chuẩn hóa heading:
- "Chương ..." thành "## Chương ...", "Điều N. <tên điều>" thành "### Điều N. ...";
- các heading khác Docling nhận ra thành "#### ...";
- Khoản ("1.", "a)") giữ nguyên dạng dòng, chunking sẽ tách sau.
Mỗi trang bắt đầu bằng dấu "<!-- page: N -->" để giữ số trang cho trích dẫn.

Chạy:
    python -m src.extract configs/extract.yaml
    python -m src.extract configs/extract.yaml --only 16 27   # chỉ chạy vài file
    python -m src.extract configs/extract.yaml --no-copy      # chạy thử, không chép sang processed/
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
MIN_PICTURE_CHARS = 15  # ảnh có ít chữ hơn (logo, chữ ký) thì bỏ


def picture_text(doc, pic) -> str:
    """Chữ OCR nằm trong một ảnh, xếp từ trên xuống, trái sang phải.

    Docling giữ chữ trong ảnh làm phần tử con của ảnh nhưng không đưa vào Markdown,
    nên phải lấy riêng. Trả về chuỗi rỗng nếu ảnh gần như không có chữ.
    """
    from docling_core.types.doc import TextItem

    items = []
    for item, _ in doc.iterate_items(root=pic, with_groups=False, traverse_pictures=True):
        if isinstance(item, TextItem) and item.text.strip() and item.prov:
            b = item.prov[0].bbox.to_top_left_origin(doc.pages[item.prov[0].page_no].size.height)
            items.append((b.t, b.l, item.text.strip()))
    if sum(len(t) for *_, t in items) < MIN_PICTURE_CHARS:
        return ""
    # Gom thành hàng: các ô có cạnh trên chênh nhau dưới 8pt coi là cùng hàng.
    items.sort()
    rows: list[list[tuple[float, float, str]]] = []
    for it in items:
        if rows and abs(it[0] - rows[-1][0][0]) < 8:
            rows[-1].append(it)
        else:
            rows.append([it])
    lines = [" | ".join(t for _, _, t in sorted(r, key=lambda x: x[1])) for r in rows]
    return "\n".join([PICTURE_NOTE] + [f"> {l}" for l in lines])


def docling_pages(converter, pdf: Path) -> list[str]:
    from docling_core.types.doc import PictureItem

    doc = converter.convert(str(pdf)).document
    n = pymupdf.open(pdf).page_count
    pages = []
    for i in range(1, n + 1):
        md = doc.export_to_markdown(page_no=i)
        # Thay lần lượt từng chỗ đánh dấu ảnh bằng chữ OCR trong ảnh đó (nếu có).
        pics = [it for it, _ in doc.iterate_items(page_no=i) if isinstance(it, PictureItem)]
        for pic in pics:
            if "<!-- image -->" not in md:
                break
            md = md.replace("<!-- image -->", picture_text(doc, pic) or "", 1)
        pages.append(md)
    return pages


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
            pages = docling_pages(converters[method], src)
        else:
            raise ValueError(f"{pdf.name}: cách trích xuất không hợp lệ '{method}'")

    pages = drop_repeated_edges([clean_page(p) for p in pages])
    body = "\n\n".join(f"{PAGE_MARK.format(i)}\n\n{p}".rstrip() for i, p in enumerate(pages, 1))
    return front_matter(pdf, method, cfg, len(pages), rotated) + "\n" + body + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="file config, ví dụ configs/extract.yaml")
    ap.add_argument("--only", nargs="+", help="chỉ chạy các file có số đầu tên này, ví dụ: --only 16 27")
    ap.add_argument("--no-copy", action="store_true", help="không chép sang processed/ (dùng khi chạy thử)")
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
        if not args.no_copy and not proc.exists():
            shutil.copyfile(out_dir / f"{stem}.md", proc)
            note = ", đã chép sang processed/"
        print(f"  xong trong {time.time() - t:.1f}s{note}")


if __name__ == "__main__":
    main()
