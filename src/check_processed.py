"""Giai đoạn 1: kiểm tra tự động data/processed/ sau khi soát tay.

Chạy:
    python -m src.check_processed configs/check_processed.yaml
    python -m src.check_processed configs/check_processed.yaml --only 28 32
    python -m src.check_processed configs/check_processed.yaml --review   # thêm danh sách chỗ nghi nhầm dấu

Hai mức:
- LỖI: chắc chắn sai (cấu trúc, trang, bảng, ký tự, âm tiết sai, đánh số). Có lỗi thì thoát với mã 1.
- CẦN XEM: dấu hiệu nghi ngờ (chữ lặp, ngoặc lệch, khoảng trắng). Không làm script thất bại.

Danh sách bỏ qua (trang trống đã biết lý do, chữ lặp đúng nghĩa, lỗi gốc giữ nguyên) khai báo trong config.
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.config import load_config, resolve

# ---------------------------------------------------------------- âm tiết tiếng Việt

TONES = {"̀": "huyen", "́": "sac", "̉": "hoi", "̃": "nga", "̣": "nang"}
ONSETS = "ngh ng nh ch gh gi kh ph qu th tr b c d đ g h k l m n p r s t v x".split()
RHYMES = set("""
a ai ao au ay ac ach am an ang anh ap at ăc ăm ăn ăng ăp ăt âc âm ân âng âp ât âu ây
e eo ec em en eng ep et ê êch êm ên ênh êp êt êu
i ia ich im in inh ip it iu iêc iêm iên iêng iêp iêt iêu
y yêm yên yêng yêt yêu
o oa oac oach oai oam oan oang oanh oao oap oat oay oăc oăm oăn oăng oăt oe oen oeo oet oc oi om on ong op ot ooc oong
ô ôc ôi ôm ôn ông ôp ôt ơ ơi ơm ơn ơp ơt
u ua uân uâng uât uây uc ui um un ung up ut uy uych uyên uyêt uynh uyt uya uyu uê uênh uơ uôc uôi uôm uôn uông uôt
ư ưa ưc ưi ưm ưn ưng ưt ưu ươc ươi ươm ươn ương ươp ươt ươu
""".split())
STOP_FINALS = ("p", "t", "c", "ch")
WORD = re.compile(r"[A-Za-zÀ-ỹđĐ]+")
ABBREV = re.compile(r"[A-ZĐ]+")  # viết tắt: chỉ chữ in hoa không dấu và Đ (ĐTĐH, VPCCTĐB, ĐATNDN)


def split_tone(word: str) -> tuple[str, list[str]]:
    """Tách dấu thanh: 'điểm' -> ('điêm', ['hoi'])."""
    nfd = unicodedata.normalize("NFD", word)
    tones = [TONES[c] for c in nfd if c in TONES]
    base = unicodedata.normalize("NFC", "".join(c for c in nfd if c not in TONES))
    return base, tones


def is_valid_syllable(word: str) -> bool:
    """Âm tiết đúng cấu trúc: phụ âm đầu + vần, tối đa một dấu thanh, vần tắc (p/t/c/ch) chỉ đi với sắc, nặng."""
    base, tones = split_tone(word.lower())
    if len(tones) > 1:
        return False
    for onset in [""] + ONSETS:
        if not base.startswith(onset):
            continue
        rhyme = base[len(onset):]
        if rhyme not in RHYMES:
            continue
        if onset == "c" and rhyme[0] in "eêiy":
            continue
        if onset == "k" and rhyme[0] not in "eêiy":
            continue
        if onset in ("gh", "ngh") and rhyme[0] not in "eêi":
            continue
        if onset in ("g", "ng") and rhyme[0] in "eê":
            continue
        if rhyme.endswith(STOP_FINALS) and (not tones or tones[0] not in ("sac", "nang")):
            continue
        return True
    return False


def skeleton(word: str) -> str:
    """Bỏ hết dấu: 'đối' -> 'doi'."""
    word = word.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c)).lower()


# ---------------------------------------------------------------- đọc file

RE_PAGE = re.compile(r"^<!-- page: (\d+) -->$")
RE_HEADING = re.compile(r"^(#+)\s+(.*)$")
RE_DIEU = re.compile(r"^###\s+Điều\s+(\d+)\.")
RE_CHUONG = re.compile(r"^##\s+Chương\s+([IVXL]+|\d+)\b", re.IGNORECASE)
RE_KHOAN = re.compile(r"^(?:- )?(\d+)\.\s")
RE_DIEM = re.compile(r"^(?:- )?([a-zđ])[).]\s")
RE_ROMAN = re.compile(r"^(?:- )?(i|ii|iii|iv|v|vi|vii|viii)\.\s")
RE_LABEL = re.compile(r"^(?:- )?(?:[a-zđ]|\d{1,2})\)\s|(?<=[Đđ]iểm )[a-zđ]\)")  # nhãn "a)", "1)", "Điểm b)" không tính vào cặp ngoặc
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
ALLOWED_CHARS = set(
    "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệghiìíỉĩịklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvxyỳýỷỹỵfjwz"
)
ALLOWED_CHARS |= {c.upper() for c in ALLOWED_CHARS}
ALLOWED_CHARS |= set("0123456789 \t!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~–—…“”‘’•°×≤≥→÷±²")


@dataclass
class Doc:
    path: Path
    lines: list[str]
    meta: dict
    body_start: int  # chỉ số (0-based) dòng đầu tiên sau YAML
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return self.path.stem

    def err(self, i: int | None, msg: str) -> None:
        self.errors.append(f"L{i + 1}: {msg}" if i is not None else msg)

    def warn(self, i: int, msg: str) -> None:
        self.warnings.append(f"L{i + 1}: {msg}")


def load_doc(path: Path) -> Doc:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    doc = Doc(path, lines, {}, 0)
    if unicodedata.normalize("NFC", text) != text:
        doc.err(None, "văn bản chưa chuẩn hóa NFC")
    if lines[0] != "---" or "---" not in lines[1:]:
        doc.err(None, "thiếu YAML metadata ở đầu file")
        return doc
    end = lines.index("---", 1)
    doc.body_start = end + 1
    try:
        doc.meta = yaml.safe_load("\n".join(lines[1:end])) or {}
    except yaml.YAMLError as e:
        doc.err(None, f"YAML lỗi: {e}")
    return doc


def body(doc: Doc):
    for i in range(doc.body_start, len(doc.lines)):
        yield i, doc.lines[i]


def tables(doc: Doc):
    """Trả về (dòng đầu, các dòng) của từng bảng."""
    i, n = doc.body_start, len(doc.lines)
    while i < n:
        if doc.lines[i].startswith("|"):
            j = i
            while j < n and doc.lines[j].startswith("|"):
                j += 1
            yield i, doc.lines[i:j]
            i = j
        else:
            i += 1


def ncols(row: str) -> int:
    return len(re.split(r"(?<!\\)\|", row.strip())) - 2


# ---------------------------------------------------------------- các nhóm kiểm tra (LỖI)


def check_metadata(doc: Doc, cfg: dict) -> None:
    missing = [k for k in cfg.get("required_metadata", []) if k not in doc.meta]
    if missing:
        doc.err(None, f"YAML thiếu khóa: {', '.join(missing)}")
    if "thay_the" in doc.meta and not isinstance(doc.meta["thay_the"], list):
        doc.err(None, "YAML: thay_the phải là danh sách ([] nếu không có)")


def check_pages(doc: Doc, cfg: dict) -> None:
    marks = [(i, int(m.group(1))) for i, l in body(doc) if (m := RE_PAGE.match(l))]
    pages = doc.meta.get("pages")
    seq = [p for _, p in marks]
    if pages and seq != list(range(1, pages + 1)):
        doc.err(None, f"dấu trang {seq} không khớp 1..{pages}")
    ok = set(cfg.get("empty_pages_ok", {}).get(doc.stem, []))
    for (a, p), (b, _) in zip(marks, marks[1:] + [(len(doc.lines), None)]):
        if p not in ok and not any(l.strip() for l in doc.lines[a + 1:b]):
            doc.err(a, f"trang {p} không có nội dung (thêm vào empty_pages_ok nếu đã biết lý do)")


def check_structure(doc: Doc) -> None:
    dieu = [(i, int(m.group(1))) for i, l in body(doc) if (m := RE_DIEU.match(l))]
    nums = [d for _, d in dieu]
    if nums and nums != list(range(1, len(nums) + 1)):
        doc.err(dieu[0][0], f"số Điều không liên tục: {nums}")
    chuong = [m.group(1).upper() for _, l in body(doc) if (m := RE_CHUONG.match(l))]
    if chuong:
        expect = [str(k) for k in range(1, len(chuong) + 1)] if chuong[0].isdigit() else ROMAN[: len(chuong)]
        if chuong != expect:
            doc.err(None, f"số Chương không liên tục: {chuong}")
    for i, l in body(doc):
        if l.startswith("> [Hình"):
            doc.err(i, "còn khối chữ OCR thô từ ảnh, chưa viết lại")
        h = RE_HEADING.match(l)
        if h:
            if not h.group(2).strip():
                doc.err(i, "heading rỗng")
            if len(h.group(2)) > 160:
                doc.err(i, f"heading dài {len(h.group(2))} ký tự, có thể là đoạn văn bị nhận nhầm")
            if h.group(2).rstrip().endswith((",", ";")) or re.search(r"\s=\s", h.group(2)):
                doc.err(i, f"heading giống câu / công thức: {h.group(2)[:60]}")
            prev, nxt = doc.lines[i - 1], doc.lines[i + 1] if i + 1 < len(doc.lines) else ""
            if prev.strip():
                doc.err(i, "heading thiếu dòng trống phía trước")
            if nxt.strip() and not nxt.startswith("<!-- content_type"):
                doc.err(i, "heading thiếu dòng trống phía sau")
        if l == "<!-- content_type: diagram -->":
            j = i + 1
            while j < len(doc.lines) and not doc.lines[j].startswith("|"):
                j += 1
            if j - i > 6:
                doc.err(i, "dấu diagram không có bảng các bước ngay sau")
    for i in range(doc.body_start + 2, len(doc.lines)):
        if not any(doc.lines[k].strip() for k in (i - 2, i - 1, i)):
            doc.err(i, "3 dòng trống liên tiếp")


def check_tables(doc: Doc) -> None:
    for start, rows in tables(doc):
        if len(rows) < 2 or not re.fullmatch(r"\|[\s:|-]+\|", rows[1].strip()):
            doc.err(start, "bảng thiếu dòng phân cách |---|")
        head = ncols(rows[0])
        for k, r in enumerate(rows):
            if ncols(r) != head:
                doc.err(start + k, f"bảng lệch cột ({ncols(r)} so với {head})")
            if not r.rstrip().endswith("|"):
                doc.err(start + k, "dòng bảng không đóng bằng |")
            if k >= 2 and all(not c.strip() for c in r.strip().strip("|").split("|")):
                doc.err(start + k, "dòng bảng rỗng")
    # bảng bị cắt qua trang: bảng, dấu trang, bảng cùng số cột
    for i, l in body(doc):
        if RE_PAGE.match(l):
            a, b = i - 1, i + 1
            while a > doc.body_start and not doc.lines[a].strip():
                a -= 1
            while b < len(doc.lines) and not doc.lines[b].strip():
                b += 1
            if (b < len(doc.lines) and doc.lines[a].startswith("|") and doc.lines[b].startswith("|")
                    and ncols(doc.lines[a]) == ncols(doc.lines[b])):
                doc.err(i, "bảng bị cắt qua trang, nên gộp và dời dấu trang xuống sau bảng")


def check_chars(doc: Doc) -> None:
    for i, l in body(doc):
        for ent in ("&amp;", "&lt;", "&gt;", "&nbsp;"):
            if ent in l:
                doc.err(i, f"còn mã HTML {ent}")
        odd = sorted({c for c in l if c not in ALLOWED_CHARS})
        if odd:
            names = ", ".join(f"{c!r} {unicodedata.name(c, '?')}" for c in odd)
            doc.err(i, f"ký tự lạ: {names}")


def check_syllables(doc: Doc) -> None:
    for i, l in body(doc):
        text = re.sub(r"https?://\S+|<!--.*?-->|\S+@\S+", " ", l)
        for m in WORD.finditer(text):
            w = m.group(0)
            if w.isascii() or ABBREV.fullmatch(w):
                continue  # tiếng Anh, mã, viết tắt
            if not is_valid_syllable(w):
                doc.err(i, f"âm tiết sai: '{w}' trong …{text[max(0, m.start() - 25):m.end() + 25]}…")


def check_numbering(doc: Doc) -> None:
    """Khoản 1, 2, 3… và điểm a, b, c… liên tục trong mỗi mục; không có hai dòng liền nhau đánh số ngược."""
    lines = doc.lines

    def is_roman(i: int) -> bool:
        if not RE_ROMAN.match(lines[i]):
            return False
        near = lines[max(doc.body_start, i - 3): i + 4]
        return any(re.match(r"^(?:- )?(ii|iii)\.\s", x) for x in near)

    def flush(section: str, khoan: list, diem: list) -> None:
        if diem:
            letters = [c for c, _ in diem]
            alphabet = [c for c in "abcdđefghiklmn" if c != "đ" or "đ" in letters]
            if letters != alphabet[: len(letters)]:
                doc.err(diem[0][1], f"{section}: điểm không liên tục {letters}")
        if khoan:
            nums = [n for n, _ in khoan]
            if nums != list(range(nums[0], nums[0] + len(nums))):  # cho phép mục bắt đầu giữa chừng (sau bảng, heading)
                doc.err(khoan[0][1], f"{section}: khoản không liên tục {nums}")

    section, khoan, diem = "đầu văn bản", [], []
    for i, l in body(doc):
        if l.startswith(("#", "|", "<!-- content_type")):
            if l.startswith("#"):
                flush(section, khoan, diem)
                section, khoan, diem = l.lstrip("# ")[:50], [], []
            continue
        if is_roman(i):
            continue
        if m := RE_KHOAN.match(l):
            flush(section, [], diem)
            diem = []
            khoan.append((int(m.group(1)), i))
        elif m := RE_DIEM.match(l):
            diem.append((m.group(1), i))
    flush(section, khoan, diem)

    for i in range(doc.body_start, len(lines) - 1):
        for rx in (RE_KHOAN, RE_DIEM):
            a, b = rx.match(lines[i]), rx.match(lines[i + 1])
            if a and b and not is_roman(i):
                x, y = a.group(1), b.group(1)
                if (x.isdigit() and int(y) == int(x) - 1) or (not x.isdigit() and ord(y) == ord(x) - 1):
                    doc.err(i, f"hai dòng đánh số ngược ({x} rồi {y}), có thể bị đảo thứ tự")


RE_SECTION_NUM = r"(\d+(?:\.\d+)*)\.?\s"


def check_mixed_numbering(doc: Doc) -> None:
    """'#### 3. ...' (hoặc '#### 8.1. ...') là heading mà mục kế tiếp '4. ...' ('8.2. ...') lại là dòng thường:
    chunk.py sẽ gán mục sau vào đường dẫn của mục trước."""
    cur = None
    for i, l in body(doc):
        if m := re.match(r"^####\s+" + RE_SECTION_NUM, l):
            cur = (m.group(1), i)
        elif l.startswith("#"):
            cur = None
        elif cur and (k := re.match(r"^(?:- )?" + RE_SECTION_NUM, l)):
            *head, last = cur[0].split(".")
            nxt = ".".join([*head, str(int(last) + 1)])
            if k.group(1) == nxt:
                doc.err(i, f"mục {cur[0]} là heading (L{cur[1] + 1}) nhưng mục {nxt} là dòng thường: thống nhất một kiểu")
                cur = None


def check_ocr_bullets(doc: Doc) -> None:
    """'- o ...': ký hiệu gạch đầu dòng cấp 2 (◦) bị OCR đọc thành chữ o. Viết lại thành '+ ...'."""
    for i, l in body(doc):
        if re.match(r"^(?:- )?[o•◦▪]\s", l):
            doc.err(i, "gạch đầu dòng cấp 2 bị OCR thành ký tự (o, •, ◦): viết lại thành '+ '")


# ---------------------------------------------------------------- CẦN XEM


def check_format(doc: Doc, ignore: list[str]) -> None:
    doubled = re.compile(r"(?<![\wÀ-ỹđĐ])([A-Za-zÀ-ỹđĐ]{2,}(?:\s+[A-Za-zÀ-ỹđĐ]+)?)\s+\1(?![\wÀ-ỹđĐ])", re.IGNORECASE)
    for i, l in body(doc):
        if l.startswith(("|", "<!--")):
            continue
        if l != l.rstrip():
            doc.warn(i, "khoảng trắng cuối dòng")
        text = re.sub(r"\]\([^)\s]+\)", "]", l)  # bỏ đích của link Markdown [chữ](url)
        text = re.sub(r"https?://[^\s)\]]+", "URL", text)  # giữ dấu ngoặc đóng ngay sau URL
        masked = text
        for p in ignore:
            masked = masked.replace(p, "")
        for m in doubled.finditer(masked):
            doc.warn(i, f"chữ lặp: …{masked[max(0, m.start() - 25):m.end() + 20]}…")
        t = RE_LABEL.sub("", text)
        if t.count("(") != t.count(")"):
            doc.warn(i, f"ngoặc tròn lệch: {l[:80]}")
        if t.count("“") != t.count("”") or t.count('"') % 2:
            doc.warn(i, f"ngoặc kép lệch: {l[:80]}")
        if m := re.search(r".{0,25}\s[,;:](?!\d).{0,10}|.{0,25}\s\.(?![A-Za-z\d./]).{0,10}", text):
            doc.warn(i, f"khoảng trắng trước dấu câu: …{m.group(0)}…")
        if m := re.search(r"\S {2,}\S", text.strip()):
            doc.warn(i, f"nhiều khoảng trắng liền: …{text.strip()[max(0, m.start() - 15):m.end() + 15]}…")


# ---------------------------------------------------------------- --review


def review(docs: list[Doc], min_common: int) -> None:
    """In các cặp từ hiếm có 'anh em' cùng bộ chữ khác dấu xuất hiện nhiều (nghi nhầm dấu), để xem tay."""
    bigrams: Counter = Counter()
    where: dict = defaultdict(list)
    for doc in docs:
        for i, l in body(doc):
            words = [w.lower() for w in WORD.findall(re.sub(r"https?://\S+|<!--.*?-->", " ", l))]
            for pair in zip(words, words[1:]):
                bigrams[pair] += 1
                if len(where[pair]) < 3:
                    where[pair].append(f"{doc.stem.split('-')[0]}:L{i + 1}")
    groups = defaultdict(list)
    for pair, c in bigrams.items():
        groups[(skeleton(pair[0]), skeleton(pair[1]))].append((c, pair))
    out = []
    for items in groups.values():
        items.sort(reverse=True)
        top_c, top = items[0]
        for c, pair in items[1:]:
            if top_c >= min_common and c <= max(2, top_c // 8):
                out.append((top_c, f"  {' '.join(pair)} ({c}) {where[pair]}  <- thường gặp: {' '.join(top)} ({top_c})"))
    print(f"\n=== CẦN XEM TAY: cặp từ nghi nhầm dấu ({len(out)} chỗ, nhiều chỗ đúng nghĩa) ===")
    for _, s in sorted(out, reverse=True):
        print(s)


# ---------------------------------------------------------------- main


def run_checks(cfg: dict, only: list[str] | None = None, verbose: bool = True) -> tuple[list[Doc], int]:
    """Chạy mọi kiểm tra, in kết quả, trả về (các file, số LỖI). chunk.py gọi hàm này trước khi cắt."""
    paths = sorted(resolve(cfg["processed_dir"]).glob("*.md"), key=lambda p: int(p.name.split("-")[0]))
    if only:
        paths = [p for p in paths if p.name.split("-")[0] in only]
    docs = [load_doc(p) for p in paths]
    ignore = cfg.get("ignore_phrases", [])
    for doc in docs:
        if doc.meta:
            check_metadata(doc, cfg)
            check_pages(doc, cfg)
        check_structure(doc)
        check_tables(doc)
        check_chars(doc)
        check_syllables(doc)
        check_numbering(doc)
        check_mixed_numbering(doc)
        check_ocr_bullets(doc)
        check_format(doc, ignore)

    n_err = sum(len(d.errors) for d in docs)
    n_warn = sum(len(d.warnings) for d in docs)
    for doc in docs:
        if doc.errors or (verbose and doc.warnings):
            print(f"## {doc.path.name}")
            for e in doc.errors:
                print(f"  LỖI     {e}")
            for w in doc.warnings if verbose else []:
                print(f"  CẦN XEM {w}")
    print(f"{len(docs)} file: {n_err} lỗi, {n_warn} chỗ cần xem.")
    return docs, n_err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--only", nargs="+", help="chỉ kiểm tra các file có số đầu tên này, ví dụ 28 32")
    ap.add_argument("--review", action="store_true", help="in thêm các cặp từ nghi nhầm dấu để xem tay")
    args = ap.parse_args()
    cfg = load_config(args.config)
    docs, n_err = run_checks(cfg, args.only)
    if args.review:
        review(docs, cfg.get("review", {}).get("bigram_min_common", 3))
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
