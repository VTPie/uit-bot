"""Giai đoạn 5: chuẩn bị dữ liệu fine-tune embedding từ câu hỏi thô.

Input : data/train/raw/*.jsonl   câu hỏi thô, mỗi dòng {chunk_id, question, type}
                                 (bản hiện tại do Claude soạn theo từng chunk: claude_G1..G5.jsonl)
        data/chunks.jsonl
        data/eval/test.jsonl     chỉ để lọc câu train quá giống câu test, không đưa vào train
Output: data/train/train.jsonl   anchor, positive, negative (+ chunk_id, neg_chunk_id, type để tra cứu)
        data/train/val.jsonl     question, gold_chunk_ids, type
        data/train/stats.json    số câu bị lọc ở từng bước, phân bổ
        data/train/review_sample.csv  10% câu ngẫu nhiên để soát tay

Chạy: python -m src.gen_train configs/gen_train.yaml

Các bước:
1. Lọc: câu quá ngắn, câu trùng, câu chép gần nguyên văn chunk, câu quá giống một câu trong bộ test
   (cosine theo model gốc hoặc Jaccard theo âm tiết không dấu).
2. Chia train / val theo chunk (khoảng 10% chunk mỗi văn bản vào val). Câu của chunk val không xuất hiện
   trong train. Hai chunk có nội dung giống hệt nhau luôn nằm cùng một bên.
3. Hard negative cho train: chunk xếp hạng cao theo model gốc nhưng không phải chunk đúng. Loại khỏi ứng viên:
   chunk giống hệt chunk đúng, chunk cùng mục hoặc là mục cha / con (vd. một Điều và sơ đồ tóm tắt của Điều đó),
   phần còn lại của cùng một Điều dài bị cắt, chunk gần trùng nội dung
   với chunk đúng (cosine giữa hai chunk > chunk_cosine_max), và chunk có điểm quá sát
   chunk đúng (> 95% điểm của chunk đúng), vì nhiều khả năng cũng chứa câu trả lời (false negative).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import textwrap
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.config import load_config, resolve
from src.retriever import fold, read_chunks

TYPES = {"trang_trong", "van_noi", "viet_tat_khong_dau", "tinh_huong"}


def syllables(s: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).lower())


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def copy_ratio(question: str, chunk_text: str, n: int) -> float:
    """Tỷ lệ cụm n âm tiết của câu hỏi có nguyên văn trong chunk (1 = chép nguyên văn)."""
    q = ngrams(syllables(question), n)
    return len(q & ngrams(syllables(chunk_text), n)) / len(q) if q else 0.0


def tokset(s: str) -> set[str]:
    return set(syllables(fold(s)))


def jaccard(x: set[str], y: set[str]) -> float:
    return len(x & y) / len(x | y) if x | y else 0.0


def load_raw(raw_dir: Path, chunk_ids: set[str]) -> list[dict]:
    rows = []
    for f in sorted(raw_dir.glob("*.jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["chunk_id"] not in chunk_ids:
                raise SystemExit(f"{f.name}:{n}: chunk_id '{r['chunk_id']}' không có trong chunks.jsonl")
            if r.get("type") not in TYPES:
                raise SystemExit(f"{f.name}:{n}: type '{r.get('type')}' không hợp lệ")
            rows.append({"chunk_id": r["chunk_id"], "question": r["question"].strip(), "type": r["type"], "file": f.name})
    return rows


def twin_groups(chunks: list[dict]) -> dict[str, str]:
    """chunk_id → đại diện của nhóm chunk có nội dung giống hệt nhau."""
    from src.label import body

    first: dict[str, str] = {}
    return {c["chunk_id"]: first.setdefault(body(c), c["chunk_id"]) for c in chunks}


def split_chunks(chunks: list[dict], group: dict[str, str], ratio: float, seed: int) -> set[str]:
    """Chọn nhóm chunk cho val: khoảng `ratio` số chunk của mỗi văn bản (văn bản dưới 5 chunk: không lấy)."""
    rng = random.Random(seed)
    by_doc = defaultdict(list)
    for c in chunks:
        if group[c["chunk_id"]] == c["chunk_id"] and c["content_type"] == "text":  # val chỉ lấy chunk nội dung
            by_doc[c["doc_id"]].append(c["chunk_id"])
    val_groups = set()
    for doc, ids in sorted(by_doc.items()):
        k = round(len(ids) * ratio)
        val_groups |= set(rng.sample(sorted(ids), k)) if k else set()
    return {cid for cid, g in group.items() if g in val_groups}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fcfg, scfg, hcfg = cfg["filter"], cfg["split"], cfg["hard_negative"]
    out = resolve(cfg["out_dir"])

    chunks = read_chunks(resolve(cfg["chunks"]))
    by_id = {c["chunk_id"]: c for c in chunks}
    group = twin_groups(chunks)
    rows = load_raw(resolve(cfg["raw_dir"]), set(by_id))
    stats: dict = {"raw": len(rows), "removed": {}}
    print(f"Câu thô: {len(rows)} (từ {len({r['file'] for r in rows})} file), {len({r['chunk_id'] for r in rows})}/{len(chunks)} chunk có câu")

    # ---- 1. lọc rẻ: quá ngắn, trùng, chép nguyên văn
    def drop(name: str, keep: list[dict]) -> list[dict]:
        stats["removed"][name] = len(rows) - len(keep)
        print(f"  bỏ {len(rows) - len(keep):>4}  {name}")
        return keep

    rows = drop("quá ngắn", [r for r in rows if len(syllables(r["question"])) >= fcfg["min_words"]])
    seen = set()
    uniq = []
    for r in rows:
        k = " ".join(syllables(r["question"]))
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rows = drop("trùng nhau", uniq)
    for r in rows:
        r["copy"] = round(copy_ratio(r["question"], by_id[r["chunk_id"]]["text"], fcfg["copy_ngram"]), 3)
    rows = drop(f"chép nguyên văn chunk (> {fcfg['copy_max']:.0%} cụm {fcfg['copy_ngram']} âm tiết)",
                [r for r in rows if r["copy"] <= fcfg["copy_max"]])

    # ---- embedding bằng model gốc (dùng cho lọc theo bộ test và hard negative)
    from src.retriever import load_embeddings

    emb = load_embeddings(cfg["embedding"])
    print("Embedding chunk và câu hỏi bằng model gốc...")
    C = np.asarray(emb.embed_documents([c["text"] for c in chunks]), dtype="float32")
    Q = np.asarray(emb.embed_documents([r["question"] for r in rows]), dtype="float32")

    # ---- 2. chống rò rỉ: bỏ câu train quá giống câu test
    test_path = resolve(cfg["test"])
    if test_path.exists():
        test = [json.loads(l) for l in test_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        T = np.asarray(emb.embed_documents([t["question"] for t in test]), dtype="float32")
        sim = Q @ T.T
        test_toks = [tokset(t["question"]) for t in test]
        keep_idx = []
        for i, r in enumerate(rows):
            j = int(sim[i].argmax())
            q = tokset(r["question"])
            jac = max(jaccard(q, t) for t in test_toks)
            if sim[i, j] <= fcfg["test_cosine_max"] and jac <= fcfg["test_jaccard_max"]:
                keep_idx.append(i)
        rows = drop(f"quá giống câu test (cosine > {fcfg['test_cosine_max']} hoặc Jaccard > {fcfg['test_jaccard_max']})",
                    [rows[i] for i in keep_idx])
        Q = Q[keep_idx]
        stats["max_cosine_to_test"] = round(float((Q @ T.T).max()), 4) if len(rows) else None
    else:
        print(f"  (không có {cfg['test']}: bỏ qua bước lọc theo bộ test)")

    # ---- 3. chia train / val theo chunk
    val_ids = split_chunks(chunks, group, scfg["val_ratio"], scfg["seed"])
    is_val = np.array([r["chunk_id"] in val_ids for r in rows])
    print(f"Chia theo chunk: {len({r['chunk_id'] for r in rows if r['chunk_id'] in val_ids})} chunk val, "
          f"{len({r['chunk_id'] for r in rows if r['chunk_id'] not in val_ids})} chunk train")

    # ---- 4. hard negative cho train
    idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    path_of = {c["chunk_id"]: tuple(c["path"]) for c in chunks}
    train, no_neg = [], 0
    S = Q @ C.T
    # chunk gần trùng nội dung (vd. cùng quy trình chép ở hai văn bản): không dùng làm negative cho nhau
    CC = C @ C.T
    near_dup = {c["chunk_id"]: {chunks[j]["chunk_id"] for j in np.where(CC[i] > hcfg["chunk_cosine_max"])[0]}
                for i, c in enumerate(chunks)}
    pairs = sorted({tuple(sorted((a, b))) for a, bs in near_dup.items() for b in bs if a != b})
    stats["near_duplicate_chunks"] = [list(x) for x in pairs]
    print(f"Cặp chunk gần trùng (cosine > {hcfg['chunk_cosine_max']}), không làm negative cho nhau: {len(pairs)}")
    for a, b in pairs:
        print(f"    {a}  ~  {b}")
    for i, r in enumerate(rows):
        if is_val[i]:
            continue
        pos = r["chunk_id"]
        pos_score = S[i, idx[pos]]
        pp = path_of[pos]
        banned = {cid for cid, g in group.items() if g == group[pos]} | near_dup[pos] | {
            cid for cid, p in path_of.items() if p[: len(pp)] == pp or pp[: len(p)] == p}  # cùng mục, mục cha / con
        order = np.argsort(-S[i])
        negs = [chunks[j]["chunk_id"] for j in order[: hcfg["top_k"]]
                if chunks[j]["chunk_id"] not in banned and S[i, j] <= pos_score * (1 - hcfg["relative_margin"])]
        if not negs:  # không có ứng viên đủ an toàn trong top_k: lấy chunk cao nhất thuộc văn bản khác
            no_neg += 1
            negs = [chunks[j]["chunk_id"] for j in order
                    if chunks[j]["doc_id"] != by_id[pos]["doc_id"] and chunks[j]["chunk_id"] not in banned]
        for neg in negs[: hcfg["num_negatives"]]:
            train.append({"anchor": r["question"], "positive": by_id[pos]["text"], "negative": by_id[neg]["text"],
                          "chunk_id": pos, "neg_chunk_id": neg, "type": r["type"]})
    val = [{"question": r["question"], "gold_chunk_ids": sorted(c for c, g in group.items() if g == group[r["chunk_id"]]),
            "type": r["type"]} for i, r in enumerate(rows) if is_val[i]]

    # ---- ghi
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.jsonl", train), ("val.jsonl", val)):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
    same_doc = sum(by_id[t["chunk_id"]]["doc_id"] == by_id[t["neg_chunk_id"]]["doc_id"] for t in train)
    stats.update({
        "kept": len(rows), "train": len(train), "val": len(val),
        "train_chunks": len({t["chunk_id"] for t in train}), "val_chunks": len({v["gold_chunk_ids"][0] for v in val}),
        "neg_same_doc": same_doc, "neg_fallback_other_doc": no_neg,
        "train_by_type": dict(Counter(t["type"] for t in train)), "val_by_type": dict(Counter(v["type"] for v in val)),
        "config": cfg,
    })
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = random.Random(scfg["seed"])
    sample = rng.sample(train, max(1, len(train) // 10))
    with (out / "review_sample.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["type", "question", "chunk_id", "chunk (trích)", "neg_chunk_id", "ok (1/0)", "ghi_chu"])
        for t in sample:
            body = t["positive"].split("\n", 1)[-1]
            w.writerow([t["type"], t["anchor"], t["chunk_id"], textwrap.shorten(" ".join(body.split()), 400), t["neg_chunk_id"], "", ""])

    print(f"\nGiữ {len(rows)}/{stats['raw']} câu → train {len(train)} bộ ba ({stats['train_chunks']} chunk), "
          f"val {len(val)} câu ({stats['val_chunks']} chunk)")
    print(f"Hard negative cùng văn bản với chunk đúng: {same_doc}/{len(train)}; phải lấy từ văn bản khác: {no_neg}")
    shown = out.relative_to(resolve(".")) if out.is_relative_to(resolve(".")) else out
    print(f"Đã ghi {shown}/train.jsonl, val.jsonl, stats.json, review_sample.csv ({len(sample)} câu để soát)")


if __name__ == "__main__":
    main()
