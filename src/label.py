"""Giai đoạn 4: tra chunk_id để gắn gold_chunk_ids cho bộ test.

Chạy:
    python -m src.label "nợ tiếng anh có làm KLTN được ko"   # chunk ứng viên từ vector + BM25
    python -m src.label                                       # gõ nhiều câu liên tiếp (Enter trống để thoát)
    python -m src.label --bm25 "học phí gia hạn"              # chỉ BM25: không nạp model, chạy ngay
    python -m src.label --doc 6                               # mục lục chunk của văn bản 6 (doc_id bắt đầu bằng "6-")
    python -m src.label --show 6-quy-dinh-ve-kltn_d4          # in đủ nội dung một hoặc nhiều chunk

Danh sách ứng viên chỉ là gợi ý: chunk đúng có thể không có trong đó (chính là lỗi truy xuất mà bộ test
cần bắt). Khi không thấy, tra theo văn bản bằng --doc rồi --show.
"""

from __future__ import annotations

import argparse
import textwrap

from src.config import load_config, resolve
from src.prompts import part_label
from src.retriever import read_chunks

DEFAULT_CONFIG = "configs/baseline_hybrid_equal.yaml"


def body(chunk: dict) -> str:
    """Nội dung chunk, bỏ dòng ngữ cảnh (tên văn bản > Điều) ở đầu."""
    t = chunk["text"]
    if chunk.get("context") and t.startswith(chunk["context"]):
        t = t[len(chunk["context"]):]
    return " ".join(t.split())


def where(chunk: dict) -> str:
    w = " > ".join(chunk["path"][1:]) or "(toàn văn bản)"
    if part := part_label(chunk["chunk_id"]):
        w += f" ({part})"
    p = chunk["page_start"] if chunk["page_start"] == chunk["page_end"] else f"{chunk['page_start']}-{chunk['page_end']}"
    return f"{w}, tr. {p}"


class Labeler:
    def __init__(self, cfg: dict, k: int):
        from src.retriever import build_retriever

        self.k = k
        self.inner = build_retriever(cfg).inner  # nạp model một lần cho cả phiên
        self.chunks = {c["chunk_id"]: c for c in read_chunks(resolve(cfg["index_dir"]) / "chunks.jsonl")}

    def run(self, query: str) -> None:
        subs = self.inner.retrievers if hasattr(self.inner, "retrievers") else [self.inner]
        ranks: dict[str, dict[str, int]] = {}
        for sub in subs:
            for i, d in enumerate(sub.search(query, self.k), 1):
                ranks.setdefault(d.metadata["chunk_id"], {})[d.metadata["retriever"]] = i
        rows = sorted(ranks.items(), key=lambda x: min(x[1].values()))
        print(f"\n### {query}   ({len(rows)} ứng viên; V = hạng vector, B = hạng BM25)\n")
        for cid, r in rows:
            c = self.chunks[cid]
            v, b = r.get("vector", "-"), r.get("bm25", "-")
            print(f"V{v!s:>2} B{b!s:>2}  {cid}")
            print(f"        {c['title']} — {where(c)}")
            print(textwrap.indent(textwrap.shorten(body(c), 220, placeholder=" …"), "        "))


def show(chunks: list[dict], ids: list[str]) -> None:
    by_id = {c["chunk_id"]: c for c in chunks}
    for cid in ids:
        c = by_id.get(cid)
        if not c:
            print(f"\n!! Không có chunk_id {cid}")
            continue
        print(f"\n===== {cid}\n{c['title']} ({c.get('so_hieu') or 'không số hiệu'}) — {where(c)}")
        print(f"Áp dụng cho: {c.get('doi_tuong')}\n")
        print(c["text"])


def toc(chunks: list[dict], doc: str) -> None:
    sel = [c for c in chunks if c["doc_id"] == doc or c["doc_id"].startswith(f"{doc}-")]
    if not sel:
        raise SystemExit(f"Không có văn bản '{doc}'. doc_id: {sorted({c['doc_id'] for c in chunks})}")
    print(f"{sel[0]['title']} — {len(sel)} chunk\n")
    for c in sel:
        print(f"{c['chunk_id']:<48} {where(c)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="*", help="câu hỏi hoặc từ khóa")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--bm25", action="store_true", help="chỉ dùng BM25 (không nạp embedding model)")
    ap.add_argument("-k", type=int, default=10, help="số ứng viên mỗi nhánh (mặc định 10)")
    ap.add_argument("--doc", help="in mục lục chunk của một văn bản: số đầu doc_id (vd. 6) hoặc doc_id")
    ap.add_argument("--show", nargs="+", metavar="CHUNK_ID", help="in đủ nội dung chunk")
    args = ap.parse_args()

    cfg = load_config("configs/baseline_bm25.yaml" if args.bm25 else args.config)
    chunks = read_chunks(resolve(cfg["index_dir"]) / "chunks.jsonl")
    if args.show:
        return show(chunks, args.show)
    if args.doc:
        return toc(chunks, args.doc)

    lab = Labeler(cfg, args.k)
    if args.query:
        return lab.run(" ".join(args.query))
    while (q := input("\nCâu hỏi (Enter trống để thoát): ").strip()):
        lab.run(q)


if __name__ == "__main__":
    main()
