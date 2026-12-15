"""Giai đoạn 2: chia Markdown đã soát thành chunk.

Input : data/processed/*.md (có YAML metadata ở đầu file)
Output: data/chunks.jsonl, mỗi dòng một chunk

Chạy:
    python -m src.chunk configs/chunk.yaml
    python -m src.chunk configs/chunk.yaml --only 28 32 --show   # in nội dung chunk của vài file để soát

Cách cắt:
- Dựng cây mục theo heading: Phần (Quyết định ban hành / Chương / Phụ lục) > Điều > mục La Mã > mục số > mục chữ > Bước.
- Không gộp hai Điều, hai Chương, hai phụ lục, hai biểu mẫu vào một chunk.
- Mục nào ngắn hơn max_words thì là một chunk. Dài hơn thì cắt theo mục con, các mục con ngắn liền nhau
  được gộp lại cho đều độ dài. Đoạn không có mục con thì cắt theo Khoản (1., 2.) / Bước, rồi theo điểm (a, b),
  rồi theo câu; không cắt ngang bảng (bảng quá dài thì cắt theo hàng, lặp lại dòng tiêu đề).
- Mỗi sơ đồ (<!-- content_type: diagram -->) và mỗi biểu mẫu (<!-- content_type: form -->) là một chunk riêng.
- Mỗi chunk bắt đầu bằng đường dẫn ngữ cảnh "<title> > Chương … > Điều …" và mang metadata của văn bản.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.config import load_config, resolve

RE_PAGE = re.compile(r"^<!-- page: (\d+) -->$")
RE_HEADING = re.compile(r"^(#{2,4})\s+(.*\S)\s*$")
RE_KHOAN = re.compile(r"^(?:- )?(\d+)\.\s")
RE_STEP = re.compile(r"^(?:- )?Bước\s+(\d+)[a-z]?\s*[.:]")
RE_DIEM = re.compile(r"^(?:- )?([a-zđ])[).]\s")
RE_WORD = re.compile(r"\w+")
RE_DIAGRAM_TITLE = re.compile(r"^(?:- )?(?:\d+(?:\.\d+)*\.?\s+)?(?:Lưu đồ|Sơ đồ)[^.]{0,30}:?$")
MARK_DIAGRAM = "<!-- content_type: diagram -->"
MARK_FORM = "<!-- content_type: form -->"

HARD = {"decision", "part", "chuong", "dieu", "section3", "form"}  # các nút không gộp chung với nhau
DIAGRAM_PATH = {"decision", "part", "chuong", "dieu", "section3", "roman"}  # sơ đồ lấy đường dẫn đến cấp này
META_KEYS = ("doc_id", "title", "so_hieu", "ngay_ban_hanh", "effective", "thay_the", "doi_tuong", "source")


# ---------------------------------------------------------------- đọc file thành khối


@dataclass
class Block:
    kind: str  # text | table | heading | diagram
    lines: list[str]
    page: int
    line: int  # số dòng trong file, để sắp thứ tự
    level: int = 0  # với heading: số dấu #

    @property
    def words(self) -> int:
        return sum(len(RE_WORD.findall(l)) for l in self.lines)


def words(blocks: list[Block]) -> int:
    return sum(b.words for b in blocks)


def read_blocks(path: Path, drop: list[re.Pattern]) -> tuple[dict, list[Block | str]]:
    """Trả về (metadata, danh sách khối). Dấu biểu mẫu trả về dạng chuỗi MARK_FORM."""
    lines = path.read_text(encoding="utf-8").split("\n")
    end = lines.index("---", 1)
    meta = yaml.safe_load("\n".join(lines[1:end]))
    items: list[Block | str] = []
    page, i, n = 1, end + 1, len(lines)
    while i < n:
        l = lines[i].rstrip()
        if m := RE_PAGE.match(l):
            page = int(m.group(1))
        elif not l.strip() or any(r.match(l.strip()) for r in drop):
            pass
        elif l == MARK_FORM:
            items.append(MARK_FORM)
        elif l == MARK_DIAGRAM:
            j, body, seen_table = i + 1, [], False
            while j < n:
                x = lines[j].rstrip()
                if x.startswith("|"):
                    seen_table = True
                    body.append(x)
                elif seen_table:
                    break
                elif x.strip() and not RE_PAGE.match(x):
                    body.append(x)
                j += 1
            prev = items[-1] if items else None
            if isinstance(prev, Block) and prev.kind == "text" and RE_DIAGRAM_TITLE.match(prev.lines[0]):
                items.pop()  # dòng "1. Lưu đồ quy trình" / "2. Sơ đồ tóm tắt" ngay trên sơ đồ: sơ đồ đã có tên riêng
            items.append(Block("diagram", body, page, i + 1))
            i = j
            continue
        elif m := RE_HEADING.match(l):
            items.append(Block("heading", [m.group(2)], page, i + 1, level=len(m.group(1))))
        elif l.startswith("|"):
            j = i
            while j < n and lines[j].startswith("|"):
                j += 1
            items.append(Block("table", [x.rstrip() for x in lines[i:j]], page, i + 1))
            i = j
            continue
        else:
            items.append(Block("text", [l], page, i + 1))
        i += 1
    return meta, items


# ---------------------------------------------------------------- dựng cây mục


def classify(level: int, t: str) -> tuple[str, int]:
    """Loại và cấp của heading. Cấp nhỏ hơn là cấp cao hơn."""
    if level == 2:
        return ("chuong", 1) if re.match(r"Chương\b", t, re.I) else ("part", 1)
    if level == 3:
        return ("dieu", 2) if re.match(r"Điều\s+\d+\.", t) else ("section3", 2)
    if t.startswith(("QUYẾT ĐỊNH", "HIỆU TRƯỞNG")):
        return "decision", 1
    if re.match(r"(QUY ĐỊNH|QUY TRÌNH|THÔNG BÁO)\b", t):
        return "main", 1
    if re.match(r"(Phụ lục|PHỤ LỤC|DANH MỤC)\b", t):
        return "part", 1
    if re.match(r"[IVX]+\.\s", t):
        return "roman", 3
    if re.match(r"\d+(\.\d+)*\.?\s", t):
        return "num", 4
    if re.match(r"[a-h]\.\s", t):
        return "letter", 5
    if re.match(r"Bước\s+\d+", t):
        return "buoc", 6
    if t == t.upper():
        return "part", 1
    return "other", 7


def merge_headings(items: list) -> list:
    """Gộp heading phụ đề nằm ngay dưới heading chính: '## Chương I' + '#### NHỮNG QUY ĐỊNH CHUNG',
    '#### Phụ lục' + '#### QUY TRÌNH Gia hạn ...', '#### QUY TRÌNH' + '#### Cảnh báo sinh viên ...'."""
    out: list = []
    for it in items:
        prev = out[-1] if out else None
        if (isinstance(it, Block) and it.kind == "heading" and it.level == 4
                and isinstance(prev, Block) and prev.kind == "heading" and prev.level in (2, 4)):
            pk, _ = classify(prev.level, prev.lines[0])
            k, _ = classify(4, it.lines[0])
            starts_part = re.match(r"(Phụ lục|PHỤ LỤC|DANH MỤC)\b", it.lines[0])
            if pk in ("chuong", "part", "main", "decision", "other") and k in ("other", "part", "main") and not starts_part:
                sep = ". " if re.fullmatch(r"Chương\s+\S+", prev.lines[0]) else " "
                prev.lines[0] = prev.lines[0].rstrip(".") + sep + it.lines[0]
                continue
        out.append(it)
    return out


@dataclass
class Node:
    kind: str
    rank: int
    title: str
    page: int
    line: int
    key: str = ""
    blocks: list[Block] = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)

    @property
    def label(self) -> str | None:
        if self.kind in ("root", "main"):
            return None  # tên văn bản đã có trong title
        if self.kind == "decision":
            return "Quyết định ban hành"
        t = re.sub(r"^(Chương\s+\S+?)\.?\s+-\s+", r"\1. ", self.title)  # "Chương I. - NHỮNG ..." -> "Chương I. NHỮNG ..."
        return t.rstrip(":").strip()

    def heading_block(self) -> Block:
        return Block("heading", [self.label or self.title], self.page, self.line)

    def total_words(self) -> int:
        return words([b for b in self.blocks if b.kind != "diagram"]) + sum(
            c.heading_block().words + c.total_words() for c in self.children
        )


def node_key(node: Node, counters: dict) -> str:
    t = node.title
    if node.kind in ("root", "main"):
        return ""
    if node.kind == "decision":
        return "qd"
    if node.kind == "dieu":
        return "d" + re.match(r"Điều\s+(\d+)", t).group(1)
    if node.kind == "chuong":
        m = re.match(r"Chương\s+([IVXL\d]+)", t, re.I)
        return "c" + (m.group(1).lower() if m else str(counters.setdefault("c", 0) + 1))
    if node.kind in ("part", "section3", "form"):
        if m := re.match(r"(?:Phụ lục|PHỤ LỤC)\s+([IVX]+|\d+)\b", t):
            return "pl" + m.group(1).lower()
        name = "phuluc" if re.match(r"(Phụ lục|PHỤ LỤC)", t) else "pt"
        counters[name] = counters.get(name, 0) + 1
        return f"{name}{counters[name]}"
    if node.kind == "roman":
        return "m" + t.split(".")[0].lower()
    if node.kind == "num":
        return "s" + re.match(r"(\d+(?:\.\d+)*)", t).group(1).replace(".", "-")
    if node.kind == "letter":
        return t[0]
    if node.kind == "buoc":
        return "b" + re.match(r"Bước\s+(\d+)", t).group(1)
    counters["h"] = counters.get("h", 0) + 1
    return f"h{counters['h']}"


def build_tree(items: list) -> Node:
    root = Node("root", 0, "", 1, 0)
    stack = [root]
    counters: dict = {}
    for k, it in enumerate(items):
        if it == MARK_FORM:
            continue
        if it.kind != "heading":
            stack[-1].blocks.append(it)
            continue
        kind, rank = classify(it.level, it.lines[0])
        if kind == "decision" and any(n.kind == "decision" for n in stack):
            stack[-1].blocks.append(it)  # "QUYẾT ĐỊNH:" trong phần Quyết định: giữ làm dòng chữ
            continue
        while stack[-1].rank >= rank:
            stack.pop()
        node = Node(kind, rank, it.lines[0], it.page, it.line)
        if k + 1 < len(items) and items[k + 1] == MARK_FORM:
            node.kind = "form"
        node.key = node_key(node, counters)
        if kind == "decision" and stack[-1] is root:
            node.blocks, root.blocks = root.blocks, []  # quốc hiệu, số hiệu, ngày ký thuộc phần Quyết định
        stack[-1].children.append(node)
        stack.append(node)
    if root.children:
        root.blocks = []  # quốc hiệu của văn bản không có phần Quyết định (đã có trong metadata)
    for node in walk(root):
        b = node.blocks[0] if node.blocks else None
        if node.kind == "chuong" and b and b.kind == "text" and b.lines[0].isupper() and len(b.lines[0]) < 80:
            node.title = f"{node.title.rstrip('.')}. {b.lines[0]}"  # "## Chương I" + dòng "QUY ĐỊNH CHUNG" (file 6)
            node.blocks.pop(0)
    return root


def walk(node: Node):
    yield node
    for c in node.children:
        yield from walk(c)


# ---------------------------------------------------------------- cắt và gộp


def pack(sizes: list[int], max_words: int) -> list[tuple[int, int]]:
    """Chia dãy phần liền nhau thành các nhóm <= max_words, độ dài các nhóm đều nhau nhất có thể."""
    n, total = len(sizes), sum(sizes)
    target = total / max(1, math.ceil(total / max_words))
    best, prev = [0.0] + [math.inf] * n, [0] * (n + 1)
    for i in range(1, n + 1):
        s = 0
        for j in range(i - 1, -1, -1):
            s += sizes[j]
            if s > max_words and j < i - 1:
                break
            cost = best[j] + (s - target) ** 2
            if cost < best[i]:
                best[i], prev[i] = cost, j
    groups, i = [], n
    while i > 0:
        groups.append((prev[i], i))
        i = prev[i]
    return groups[::-1]


@dataclass
class Unit:
    blocks: list[Block]
    label: str = ""
    node: Node | None = None

    @property
    def words(self) -> int:
        if self.node:
            return self.node.heading_block().words + self.node.total_words()
        return words(self.blocks)


def split_table(b: Block, max_words: int) -> list[Block]:
    head, rows = b.lines[:2], b.lines[2:]
    hw = Block("table", head, b.page, b.line).words
    pieces, cur = [], []
    for r in rows:
        if cur and hw + words([Block("table", cur + [r], 0, 0)]) > max_words:
            pieces.append(cur)
            cur = []
        cur.append(r)
    pieces.append(cur)
    return [Block("table", head + p, b.page, b.line) for p in pieces]


def units_of(blocks: list[Block], max_words: int, level: int = 0, prefix: str = "") -> list[Unit]:
    """Cắt một dãy khối thành các phần nhỏ hơn max_words: theo Khoản/Bước, rồi điểm, rồi câu, rồi hàng bảng."""
    if level <= 1:
        units: list[Unit] = []
        for b in blocks:
            lab = None
            if b.kind == "text":
                if level == 0 and (m := RE_KHOAN.match(b.lines[0])):
                    lab = f"k{m.group(1)}"
                elif level == 0 and (m := RE_STEP.match(b.lines[0])):
                    lab = f"b{m.group(1)}"
                elif level == 1 and (m := RE_DIEM.match(b.lines[0])):
                    lab = f"{prefix}{m.group(1)}"
            if lab is not None or not units:
                units.append(Unit([], lab or ""))
            units[-1].blocks.append(b)
    else:
        units, cur = [], []
        for b in blocks:
            if b.kind == "table" and b.words > max_words:
                if cur:
                    units.append(Unit(cur))
                    cur = []
                units += [Unit([p]) for p in split_table(b, max_words)]
                continue
            cur.append(b)
            if b.kind in ("table", "heading") or re.search(r"[.;!?)]$", b.lines[-1]):
                units.append(Unit(cur))
                cur = []
        if cur:
            units.append(Unit(cur))
    out = []
    for u in units:
        if u.words > max_words and level < 2 and len(u.blocks) > 1:
            out += units_of(u.blocks, max_words, level + 1, u.label)
        else:
            out.append(u)
    return out


class Chunker:
    def __init__(self, meta: dict, cfg: dict):
        self.meta = meta
        self.max = cfg["max_words"]
        self.min = cfg["min_words"]
        self.chunks: list[dict] = []
        self.n_diagram = 0
        self.used: list[tuple[int, str]] = []  # (dòng, loại) của các khối đã vào chunk

    # ---- tạo chunk

    def add(self, path: list[str], keys: list[str], blocks: list[Block], ctype: str) -> None:
        blocks = [b for b in blocks if b.kind != "diagram"] if ctype != "diagram" else blocks
        if not any(b.kind != "heading" for b in blocks):
            return
        self.used += [(b.line, b.kind) for b in blocks if b.kind != "heading"]
        body = render(blocks)
        context = " > ".join(path)
        cid = "_".join([self.meta["doc_id"]] + [k for k in keys if k])
        self.chunks.append({
            "chunk_id": cid,
            **{k: self.meta.get(k) for k in META_KEYS},
            "content_type": ctype,
            "path": path,
            "context": context,
            "page_start": min(b.page for b in blocks),
            "page_end": max(b.page for b in blocks),
            "has_table": any(b.kind == "table" or (b.kind == "diagram") for b in blocks),
            "n_words": len(RE_WORD.findall(context + "\n" + body)),
            "text": f"{context}\n\n{body}",
            "_line": min(b.line for b in blocks),
        })

    def runs(self, blocks: list[Block]) -> list[Unit]:
        """Cắt phần nội dung riêng của một mục (không có mục con) thành các nhóm <= max_words."""
        if not blocks:
            return []
        if words(blocks) <= self.max:
            return [Unit(blocks)]
        units = units_of(blocks, self.max)
        out = []
        for i, (a, b) in enumerate(pack([u.words for u in units], self.max)):
            group = units[a:b]
            first, last = group[0].label, group[-1].label
            label = (first if first == last else f"{first}-{last}") if first and last else f"p{i + 1}"
            out.append(Unit([x for u in group for x in u.blocks], label))
        return out

    # ---- duyệt cây

    def emit(self, node: Node, path: list[str], keys: list[str]) -> None:
        my_path = path + [node.label] if node.label else path
        my_keys = keys + [node.key]
        child_keys = keys if node.kind == "chuong" else my_keys  # chunk_id của Điều không cần số Chương
        ctype = node.kind if node.kind in ("decision", "form") else "text"
        own = [b for b in node.blocks if b.kind != "diagram"]

        if node.kind in ("decision", "form"):
            head = [Block("heading", [node.title], node.page, node.line)] if node.kind == "decision" else []
            for u in self.runs(head + flatten(node)):
                self.add(my_path, my_keys + [u.label], u.blocks, ctype)
            return

        hard = any(c.kind in HARD for c in node.children)
        if not hard and node.total_words() <= self.max:
            self.add(my_path, my_keys, flatten(node), ctype)
            return

        if hard:
            if own and words(own) < self.min:
                node.children[0].blocks[:0] = own  # lời dẫn quá ngắn: gộp vào mục con đầu tiên
                own = []
            for u in self.runs(own):
                self.add(my_path, my_keys + [u.label], u.blocks, ctype)
            for c in node.children:
                self.emit(c, my_path, child_keys)
            return

        # Không có mục con "cứng": gộp các phần nhỏ liền nhau, mục con quá dài thì cắt tiếp.
        units = self.runs(own) + [Unit([], c.key, c) for c in node.children]
        seq: list[Unit] = []
        for u in units + [None]:
            if u is not None and not (u.node and u.words > self.max):
                seq.append(u)
                continue
            if u is not None and seq and sum(x.words for x in seq) < self.min:
                # phần ngắn đứng ngay trước một mục con dài: gộp vào đầu mục con đó
                u.node.blocks[:0] = [x for g in seq for x in (with_heading(g.node) if g.node else g.blocks)]
                seq = []
            for a, b in pack([x.words for x in seq], self.max) if seq else []:
                group = seq[a:b]
                if len(group) == 1 and group[0].node:
                    c = group[0].node
                    self.add(my_path + [c.label], child_keys + [c.key], flatten(c), ctype)
                else:
                    blocks = [x for g in group for x in (with_heading(g.node) if g.node else g.blocks)]
                    first, last = group[0].label, group[-1].label
                    label = first if first == last else f"{first}-{last}" if first and last else f"p{a + 1}"
                    self.add(my_path, my_keys + [label], blocks, ctype)
            seq = []
            if u is not None:
                self.emit(u.node, my_path, child_keys)

    def emit_diagrams(self, node: Node, path: list[str], keys: list[str]) -> None:
        if node.kind in DIAGRAM_PATH and node.label:
            path = path + [node.label]
            if node.kind != "chuong":
                keys = keys + [node.key]
        for b in node.blocks:
            if b.kind == "diagram":
                self.n_diagram += 1
                m = re.search(r"\*\*(.+?)\*\*", b.lines[0])
                caption = m.group(1) if m else b.lines[0][:100]
                self.add(path + [caption.rstrip(".:")], keys + [f"sodo{self.n_diagram}"], [b], "diagram")
        for c in node.children:
            self.emit_diagrams(c, path, keys)


def flatten(node: Node) -> list[Block]:
    """Nội dung của một mục kèm các mục con (heading mục con giữ làm dòng in đậm), không gồm sơ đồ."""
    out = [b for b in node.blocks if b.kind != "diagram"]
    for c in node.children:
        out += with_heading(c)
    return out


def with_heading(node: Node) -> list[Block]:
    """Heading của mục (dòng in đậm) + nội dung. Mục chỉ chứa sơ đồ thì bỏ, vì sơ đồ đã là chunk riêng."""
    sub = flatten(node)
    if not sub and any(b.kind == "diagram" for b in node.blocks):
        return []
    return [node.heading_block()] + sub


def compact_row(line: str) -> str:
    """Bỏ khoảng trắng đệm trong bảng Markdown (đệm làm tốn token khi embedding)."""
    if re.fullmatch(r"\|[\s:|-]+\|", line):
        return "|" + "---|" * (line.count("|") - 1)
    return re.sub(r" {2,}", " ", line)


def render(blocks: list[Block]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.kind == "text":
            out += b.lines
            continue
        if out and out[-1]:
            out.append("")
        if b.kind == "heading":
            out.append(f"**{b.lines[0]}**")
        elif b.kind == "diagram":
            cap = [l for l in b.lines if not l.startswith("|")]
            out += cap + ([""] if cap else []) + [compact_row(l) for l in b.lines if l.startswith("|")]
        else:
            out += [compact_row(l) for l in b.lines]
        out.append("")
    return "\n".join(out).strip()


def chunk_doc(path: Path, cfg: dict) -> list[dict]:
    drop = [re.compile(p) for p in cfg.get("drop_line_patterns", [])]
    meta, items = read_blocks(path, drop)
    root = build_tree(merge_headings(items))
    ch = Chunker(meta, cfg)
    title = meta["title"]
    if root.children:
        for c in root.children:
            ch.emit(c, [title], [])
    else:
        for u in ch.runs(root.blocks):
            ch.add([title], [u.label], u.blocks, "text")
    ch.emit_diagrams(root, [title], [])
    # Mọi dòng nội dung phải nằm trong đúng một chunk (bảng dài cắt theo hàng thì lặp số dòng, được phép).
    expect = {b.line for n in walk(root) for b in n.blocks if b.kind != "heading"}
    got = [line for line, kind in ch.used]
    missing = expect - set(got)
    dup = {line for line, kind in ch.used if kind != "table" and got.count(line) > 1}
    if missing or dup:
        raise RuntimeError(f"{path.name}: mất nội dung ở dòng {sorted(missing)}, lặp ở dòng {sorted(dup)}")
    chunks = sorted(ch.chunks, key=lambda c: c.pop("_line"))
    seen: dict[str, int] = {}
    for c in chunks:  # chunk_id trùng (hiếm): thêm hậu tố
        n = seen.get(c["chunk_id"], 0)
        seen[c["chunk_id"]] = n + 1
        if n:
            c["chunk_id"] += f"_{n + 1}"
    return chunks


# ---------------------------------------------------------------- main


def report(chunks: list[dict], cfg: dict) -> None:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    print(f"\n{'file':<4} {'chunk':>5} {'TB từ':>6} {'max':>5}  loại")
    for d, cs in by_doc.items():
        types = {}
        for c in cs:
            types[c["content_type"]] = types.get(c["content_type"], 0) + 1
        nw = [c["n_words"] for c in cs]
        print(f"{d.split('-')[0]:<4} {len(cs):>5} {statistics.mean(nw):>6.0f} {max(nw):>5}  {types}")
    nw = [c["n_words"] for c in chunks]
    q = statistics.quantiles(nw, n=10)
    print(f"\nTổng {len(chunks)} chunk; số từ: min {min(nw)}, p10 {q[0]:.0f}, trung vị {statistics.median(nw):.0f}, "
          f"TB {statistics.mean(nw):.0f}, p90 {q[-1]:.0f}, max {max(nw)}")
    over = [c for c in chunks if c["n_words"] > cfg["max_words"] + 40 and c["content_type"] != "diagram"]
    small = [c for c in chunks if c["n_words"] < cfg["min_words"] + 15]
    for name, cs in (("Dài hơn max_words (không cắt được ngang bảng / câu)", over), ("Ngắn", small)):
        if cs:
            print(f"\n{name}:")
            for c in cs:
                print(f"  {c['n_words']:>4}  {c['chunk_id']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--only", nargs="+", help="chỉ chạy các file có số đầu tên này (không ghi file output)")
    ap.add_argument("--show", action="store_true", help="in toàn bộ chunk ra màn hình")
    ap.add_argument("--skip-check", action="store_true", help="không chạy check_processed trước")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if not args.skip_check:
        from src.check_processed import run_checks

        print("Kiểm tra data/processed/ ...")
        _, n_err = run_checks(load_config(cfg["check_config"]), args.only, verbose=False)
        if n_err:
            sys.exit("Còn LỖI trong data/processed/, sửa trước khi chunk (hoặc chạy với --skip-check).")

    paths = sorted(resolve(cfg["processed_dir"]).glob("*.md"), key=lambda p: int(p.name.split("-")[0]))
    if args.only:
        paths = [p for p in paths if p.name.split("-")[0] in args.only]
    chunks = [c for p in paths for c in chunk_doc(p, cfg)]
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "chunk_id bị trùng"

    if args.show:
        for c in chunks:
            print(f"\n{'=' * 100}\n[{c['chunk_id']}] {c['content_type']} | trang {c['page_start']}-{c['page_end']} | {c['n_words']} từ")
            print(c["text"])
    report(chunks, cfg)
    if not args.only:
        out = resolve(cfg["output"])
        with out.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"\nĐã ghi {len(chunks)} chunk vào {out.relative_to(resolve('.'))}")


if __name__ == "__main__":
    main()
