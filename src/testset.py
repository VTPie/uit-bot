"""Giai đoạn 4: kiểm tra bộ test (data/eval/test.csv) và xuất data/eval/test.jsonl cho evaluate.

Soạn và sửa bộ test trong test.csv (mở bằng Excel / Google Sheets / LibreOffice, lưu lại dạng CSV UTF-8).
Mỗi lần sửa xong, chạy lại:
    python -m src.testset                 # kiểm tra test.csv, ghi test.jsonl, in thống kê
    python -m src.testset --check         # chỉ kiểm tra, không ghi

Cột của test.csv:
    id              q001, q002… (không trùng; không đổi id của câu đã có)
    question        câu hỏi
    type            trang_trong | van_noi | viet_tat_khong_dau | tinh_huong | ngoai_pham_vi
    gold_chunk_ids  các chunk_id chứa câu trả lời, cách nhau bằng dấu cách; để trống với ngoai_pham_vi
    dap_an          đáp án ngắn (ý chính, con số, Điều), dùng khi chấm tay câu trả lời
    source          claude (bản nháp do Claude soạn) | tu_viet (tự viết) | sinh_vien (câu hỏi thật)
    ghi_chu         tùy ý

Tra chunk_id: python -m src.label "câu hỏi" (xem src/label.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from src.config import resolve
from src.retriever import read_chunks

CSV_PATH = "data/eval/test.csv"
JSONL_PATH = "data/eval/test.jsonl"
COLUMNS = ["id", "question", "type", "gold_chunk_ids", "dap_an", "source", "ghi_chu"]
TYPES = {  # loại câu hỏi: tỷ lệ gợi ý trong IMPLEMENTATION
    "trang_trong": 0.20,
    "van_noi": 0.30,
    "viet_tat_khong_dau": 0.15,
    "tinh_huong": 0.25,
    "ngoai_pham_vi": 0.10,
}
SOURCES = {"claude", "tu_viet", "sinh_vien"}


def norm(q: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", q).lower()))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:  # utf-8-sig: chịu được BOM của Excel
        rows = list(csv.DictReader(f))
    if rows and (missing := [c for c in COLUMNS if c not in rows[0]]):
        raise SystemExit(f"{path}: thiếu cột {missing}. Cần đủ: {COLUMNS}")
    return [{k: (v or "").strip() for k, v in r.items() if k} for r in rows]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def validate(rows: list[dict], doc_of: dict[str, str]) -> tuple[list[dict], list[str], list[str]]:
    """Trả về (bản ghi cho test.jsonl, lỗi, cảnh báo)."""
    errs, warns, out = [], [], []
    seen_id, seen_q = {}, {}
    for n, r in enumerate(rows, 2):  # dòng 1 là tiêu đề
        where = f"dòng {n} ({r.get('id') or '?'})"
        if not any(r.values()):
            continue
        qid, q, t = r["id"], r["question"], r["type"]
        gold = r["gold_chunk_ids"].replace(",", " ").replace(";", " ").split()
        if not re.fullmatch(r"q\d{3,}", qid):
            errs.append(f"{where}: id phải dạng q001")
        elif qid in seen_id:
            errs.append(f"{where}: id trùng với dòng {seen_id[qid]}")
        seen_id.setdefault(qid, n)
        if not q:
            errs.append(f"{where}: thiếu câu hỏi")
        elif (k := norm(q)) in seen_q:
            errs.append(f"{where}: câu hỏi trùng với dòng {seen_q[k]}")
        else:
            seen_q[k] = n
        if t not in TYPES:
            errs.append(f"{where}: type '{t}' không hợp lệ ({' | '.join(TYPES)})")
        if t == "ngoai_pham_vi" and gold:
            errs.append(f"{where}: câu ngoài phạm vi không có gold_chunk_ids")
        if t != "ngoai_pham_vi" and not gold:
            errs.append(f"{where}: thiếu gold_chunk_ids")
        for g in gold:
            if g not in doc_of:
                errs.append(f"{where}: chunk_id '{g}' không có trong chunks.jsonl")
        if len(set(gold)) != len(gold):
            warns.append(f"{where}: gold_chunk_ids lặp lại")
        if r["source"] not in SOURCES:
            errs.append(f"{where}: source '{r['source']}' không hợp lệ ({' | '.join(sorted(SOURCES))})")
        if t != "ngoai_pham_vi" and not r["dap_an"]:
            warns.append(f"{where}: chưa có dap_an (cần khi chấm tay câu trả lời)")
        out.append({
            "id": qid,
            "question": q,
            "type": t,
            "gold_chunk_ids": list(dict.fromkeys(gold)),
            "doc_ids": list(dict.fromkeys(doc_of[g] for g in gold if g in doc_of)),
            "dap_an": r["dap_an"],
            "source": r["source"],
        })
    return out, errs, warns


def stats(recs: list[dict], doc_titles: dict[str, str]) -> None:
    n = len(recs)
    print(f"\n{n} câu")
    print("\nTheo loại:              số câu   tỷ lệ   gợi ý")
    c = Counter(r["type"] for r in recs)
    for t, p in TYPES.items():
        print(f"  {t:<22}{c[t]:>6}   {c[t] / n:>5.0%}   {p:>5.0%}")
    print("\nTheo nguồn:")
    for s, k in Counter(r["source"] for r in recs).most_common():
        print(f"  {s:<22}{k:>6}")
    print("\nTheo văn bản (câu có gold thuộc văn bản đó):")
    d = Counter(doc for r in recs for doc in r["doc_ids"])
    for doc, title in doc_titles.items():
        mark = "   ← chưa có câu nào" if not d[doc] else ""
        print(f"  {d[doc]:>4}  {doc:<36} {title}{mark}")
    multi = sum(len(r["gold_chunk_ids"]) > 1 for r in recs)
    print(f"\nCâu có từ 2 gold chunk trở lên: {multi}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=CSV_PATH)
    ap.add_argument("--out", default=JSONL_PATH)
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra, không ghi test.jsonl")
    args = ap.parse_args()

    chunks = read_chunks(resolve(args.chunks))
    titles = {c["doc_id"]: c["title"] for c in chunks}
    recs, errs, warns = validate(read_csv(resolve(args.csv)), {c["chunk_id"]: c["doc_id"] for c in chunks})
    for w in warns:
        print(f"CẢNH BÁO  {w}")
    for e in errs:
        print(f"LỖI      {e}")
    stats(recs, titles)
    if errs:
        raise SystemExit(f"\n{len(errs)} lỗi: chưa ghi {args.out}. Sửa test.csv rồi chạy lại.")
    if not args.check:
        out = resolve(args.out)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
        print(f"\nĐã ghi {len(recs)} câu vào {args.out}")


if __name__ == "__main__":
    main()
