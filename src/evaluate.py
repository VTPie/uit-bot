"""Giai đoạn 4 và 6: đánh giá một cấu hình trên bộ test.

Input : một file trong configs/ + data/eval/test.jsonl (tạo bằng python -m src.testset)
Output: results/<tên config>.json          chỉ số truy xuất (và điểm câu trả lời sau khi chấm tay)
        results/errors/<tên config>.jsonl  các câu truy xuất trượt (không có gold trong top 5)
        results/answers/<tên config>.csv   câu trả lời của bot để chấm tay (khi chạy với --answers)

Chạy:
    python -m src.evaluate configs/baseline_hybrid.yaml              # truy xuất (không nạp LLM)
    python -m src.evaluate configs/baseline_hybrid.yaml --answers    # thêm: sinh câu trả lời để chấm tay
    python -m src.evaluate --grade results/answers/baseline_hybrid.csv   # tổng hợp điểm đã chấm
    python -m src.evaluate --summary                                 # bảng so sánh → results/summary.md

Chỉ số truy xuất (tính trên câu trong phạm vi, tức câu có gold_chunk_ids):
    Hit@k     có ít nhất một gold chunk trong top k
    Recall@k  tỷ lệ gold chunk nằm trong top k (khác Hit@k khi câu cần nhiều chunk)
    MRR@10    trung bình 1 / hạng của gold chunk đầu tiên trong top 10 (0 nếu không có)
Hai chunk có nội dung giống hệt nhau (vd. cùng một Điều ở hai văn bản) được tính là một.

Chấm tay câu trả lời (cột trống trong file CSV):
    dung       1 đúng và đủ | 0.5 đúng một phần | 0 sai. Câu ngoai_pham_vi: 1 nếu bot từ chối đúng.
    trich_dan  1 trích đúng văn bản và Điều | 0 sai hoặc không trích. Bỏ trống với câu ngoai_pham_vi.
    Cột tu_choi được điền tự động (1 nếu câu trả lời có câu từ chối của prompt).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from src.config import load_config, resolve
from src.prompts import source_label
from src.retriever import read_chunks, sha256_file

TEST_PATH = "data/eval/test.jsonl"
RESULTS = "results"
KS = (1, 3, 5)
MRR_K = 10
REFUSAL = "không đề cập đến vấn đề này"
ANSWER_COLS = ["id", "type", "source", "question", "dap_an", "gold_chunk_ids", "top5", "gold_in_top5",
               "answer", "seconds", "tu_choi", "dung", "trich_dan", "ghi_chu_cham"]


# ---------------------------------------------------------------- bộ test


def load_test(path: str) -> tuple[list[dict], str]:
    p = resolve(path)
    if not p.exists():
        raise SystemExit(f"Chưa có {path}. Soạn data/eval/test.csv rồi chạy: python -m src.testset")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()], sha256_file(p)


def canonical_map(chunks: list[dict]) -> dict[str, str]:
    """chunk_id → chunk_id đại diện; các chunk có nội dung giống hệt nhau dùng chung một đại diện."""
    from src.label import body

    first: dict[str, str] = {}
    return {c["chunk_id"]: first.setdefault(body(c), c["chunk_id"]) for c in chunks}


# ---------------------------------------------------------------- truy xuất


def retrieval_scores(gold: list[str], got: list[str], canon: dict[str, str]) -> dict[str, float]:
    g = {canon.get(x, x) for x in gold}
    r = list(dict.fromkeys(canon.get(x, x) for x in got))  # bỏ trùng sau khi gộp chunk giống nhau
    s = {}
    for k in KS:
        top = set(r[:k])
        s[f"hit@{k}"] = float(bool(g & top))
        s[f"recall@{k}"] = len(g & top) / len(g)
    s[f"mrr@{MRR_K}"] = next((1 / i for i, x in enumerate(r[:MRR_K], 1) if x in g), 0.0)
    return s


def aggregate(rows: list[dict], keys: list[str]) -> dict:
    return {"n": len(rows), **{k: round(mean(r[k] for r in rows), 4) for k in keys}} if rows else {"n": 0}


def group(rows: list[dict], field: str, keys: list[str]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r[field]].append(r)
    return {k: aggregate(v, keys) for k, v in sorted(by.items())}


def evaluate_retrieval(cfg: dict, test: list[dict], retriever) -> tuple[dict, list[dict]]:
    chunks = read_chunks(resolve(cfg["index_dir"]) / "chunks.jsonl")
    canon = canonical_map(chunks)
    by_id = {c["chunk_id"]: c for c in chunks}
    retriever.search("khởi động", MRR_K)  # lần đầu chạy model chậm hơn: không tính vào thời gian
    rows, errors, ms = [], [], []
    blocked = {"in_scope": [], "oos": []}  # câu bị ngưỡng reranker chặn (khi config có reranker.min_score)
    for q in test:
        if not q["gold_chunk_ids"]:  # ngoài phạm vi: không có chunk đúng để chấm truy xuất, chỉ xem có bị chặn không
            if retriever.min_score is not None and retriever.below_threshold(retriever.search(q["question"])):
                blocked["oos"].append(q["id"])
            continue
        t = time.perf_counter()
        docs = retriever.search(q["question"], MRR_K)
        ms.append((time.perf_counter() - t) * 1000)
        if retriever.min_score is not None and retriever.below_threshold(docs):
            blocked["in_scope"].append(q["id"])
        got = [d.metadata["chunk_id"] for d in docs]
        s = retrieval_scores(q["gold_chunk_ids"], got, canon)
        rows.append({"id": q["id"], "type": q["type"], "source": q.get("source", ""), **s})
        if not s["hit@5"]:
            errors.append({
                "id": q["id"], "type": q["type"], "question": q["question"],
                "gold": [f"{g} | {source_label_of(by_id[g])}" for g in q["gold_chunk_ids"]],
                "top5": [f"{d.metadata['chunk_id']} | {source_label(d)}" for d in docs[:5]],
                "gold_rank@10": next((i for i, x in enumerate(got, 1)
                                      if canon.get(x, x) in {canon.get(g, g) for g in q["gold_chunk_ids"]}), None),
            })
    keys = [f"hit@{k}" for k in KS] + [f"recall@{k}" for k in KS] + [f"mrr@{MRR_K}"]
    res = {
        "all": aggregate(rows, keys),
        "by_type": group(rows, "type", keys),
        "by_source": group(rows, "source", keys),
        "ms_per_query": round(mean(ms), 1) if ms else None,
    }
    if retriever.min_score is not None:
        n_oos = sum(1 for q in test if not q["gold_chunk_ids"])
        res["threshold"] = {"min_score": retriever.min_score, "n_in_scope": len(rows), "n_oos": n_oos,
                            "in_scope_blocked": blocked["in_scope"], "oos_blocked": blocked["oos"]}
    return res, errors


def source_label_of(chunk: dict) -> str:
    from langchain_core.documents import Document

    return source_label(Document(page_content="", metadata=chunk))


# ---------------------------------------------------------------- câu trả lời


def generate_answers(cfg: dict, test: list[dict], retriever, out: Path, force: bool) -> None:
    from src.rag import RAG

    if out.exists() and not force:
        with out.open(encoding="utf-8-sig", newline="") as f:
            if any(r.get("dung") or r.get("trich_dan") for r in csv.DictReader(f)):
                raise SystemExit(f"{out} đã có điểm chấm tay. Thêm --force nếu muốn ghi đè.")
    if cfg["llm"].get("temperature", 0) != 0:
        print(f"Đặt temperature = 0 (config ghi {cfg['llm']['temperature']}) để câu trả lời lặp lại được.")
        cfg["llm"]["temperature"] = 0
    rag = RAG(cfg, retriever=retriever)
    # Ghi từng câu ra file tạm để chạy tiếp được khi bị ngắt (vd. LLM qua API mà mất mạng).
    partial = out.with_suffix(".partial.jsonl")
    done = {}
    if partial.exists() and not force:
        done = {r["id"]: r for r in map(json.loads, partial.open(encoding="utf-8"))}
        print(f"Chạy tiếp: đã có {len(done)}/{len(test)} câu trong {partial.name}")
    partial.parent.mkdir(parents=True, exist_ok=True)
    pf = partial.open("a" if done else "w", encoding="utf-8")
    rows = []
    for i, q in enumerate(test, 1):
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        o = rag.invoke(q["question"])
        top = [d.metadata["chunk_id"] for d in o["docs"]]
        gold = set(q["gold_chunk_ids"])
        rows.append({
            "id": q["id"], "type": q["type"], "source": q.get("source", ""), "question": q["question"],
            "dap_an": q.get("dap_an", ""), "gold_chunk_ids": " ".join(q["gold_chunk_ids"]), "top5": " ".join(top),
            "gold_in_top5": "" if not gold else int(bool(gold & set(top))),
            "answer": o["answer"], "seconds": o["seconds"], "tu_choi": int(REFUSAL in o["answer"].lower()),
            "dung": "", "trich_dan": "", "ghi_chu_cham": "",
        })
        pf.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        pf.flush()
        print(f"[{i}/{len(test)}] {q['id']} {o['seconds']} giây")
    pf.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ANSWER_COLS)
        w.writeheader()
        w.writerows(rows)
    partial.unlink()
    print(f"\nĐã ghi {len(rows)} câu trả lời vào {out.relative_to(resolve('.'))}. Chấm cột dung, trich_dan rồi chạy:")
    print(f"    python -m src.evaluate --grade {out.relative_to(resolve('.'))}")


def num(v: str, allowed: set[float], where: str) -> float | None:
    v = (v or "").strip().replace(",", ".")
    if not v:
        return None
    if (x := float(v)) not in allowed:
        raise SystemExit(f"{where}: giá trị '{v}' không hợp lệ (chỉ {sorted(allowed)})")
    return x


def grade(path: Path, test_path: str) -> None:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    test, sha = load_test(test_path)
    if {r["id"] for r in rows} != {q["id"] for q in test}:
        print(f"CẢNH BÁO  id trong {path.name} khác với {test_path}: bộ test đã đổi sau khi sinh câu trả lời.")
    ins, oos = [], []
    for r in rows:
        where = f"{path.name}, {r['id']}"
        d = num(r["dung"], {0, 0.5, 1}, where)
        c = num(r["trich_dan"], {0, 1}, where)
        refused = int(r["tu_choi"])
        if r["type"] == "ngoai_pham_vi":
            oos.append({"type": r["type"], "refused_ok": d if d is not None else refused})
        else:
            ins.append({"type": r["type"], "dung": d, "trich_dan": c, "false_refusal": refused,
                        "gold_in_top5": int(r["gold_in_top5"] or 0)})
    graded = [r for r in ins if r["dung"] is not None]
    cited = [r for r in ins if r["trich_dan"] is not None]
    res = {
        "file": str(path.relative_to(resolve("."))),
        "test_sha256": sha,
        "n_in_scope": len(ins), "n_graded": len(graded),
        "accuracy": round(mean(r["dung"] for r in graded), 4) if graded else None,
        "citation": round(mean(r["trich_dan"] for r in cited), 4) if cited else None,
        "false_refusal": round(mean(r["false_refusal"] for r in ins), 4) if ins else None,
        "oos_refusal": round(mean(r["refused_ok"] for r in oos), 4) if oos else None,
        "accuracy_by_type": {t: round(mean(r["dung"] for r in graded if r["type"] == t), 4)
                             for t in sorted({r["type"] for r in graded})},
        # tách lỗi truy xuất và lỗi sinh: độ đúng khi gold có / không có trong top 5
        "accuracy_gold_in_top5": round(mean(r["dung"] for r in graded if r["gold_in_top5"]), 4)
        if any(r["gold_in_top5"] for r in graded) else None,
        "accuracy_gold_missed": round(mean(r["dung"] for r in graded if not r["gold_in_top5"]), 4)
        if any(not r["gold_in_top5"] for r in graded) else None,
    }
    if len(graded) < len(ins):
        print(f"CẢNH BÁO  mới chấm {len(graded)}/{len(ins)} câu trong phạm vi.")
    out = resolve(RESULTS) / f"{path.stem}.json"
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"config": path.stem}
    data["answers"] = res
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print(f"\nĐã ghi điểm câu trả lời vào {out.relative_to(resolve('.'))}")


# ---------------------------------------------------------------- bảng tổng hợp


def pct(x) -> str:
    return "–" if x is None else f"{x * 100:.1f}"


def summary() -> None:
    files = sorted(resolve(RESULTS).glob("*.json"))
    if not files:
        raise SystemExit("Chưa có kết quả trong results/.")
    data = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    data = [d for d in data if "retrieval" in d]
    shas = {d["test_sha256"] for d in data}
    lines = ["# Kết quả đánh giá", ""]
    if len(shas) > 1:
        lines += ["> **Cảnh báo:** các cấu hình được chấm trên các phiên bản bộ test khác nhau, không so sánh được.", ""]
    n = data[0]["retrieval"]["all"]["n"]
    lines += [f"Bộ test: {data[0]['n_questions']} câu ({n} câu trong phạm vi), sha256 `{data[0]['test_sha256'][:12]}`.", "",
              "## Truy xuất (%)", "",
              "| Cấu hình | Chế độ | Trọng số | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR@10 | ms/câu |",
              "|---|---|---|---|---|---|---|---|---|"]
    for d in data:
        a, rc = d["retrieval"]["all"], d["retriever"]
        mode = rc["mode"] + (" + rerank" if d.get("reranker") else "")
        lines.append(f"| {d['config']} | {mode} | {rc.get('weights', '') if rc['mode'] == 'hybrid' else ''} "
                     f"| {pct(a['hit@1'])} | {pct(a['hit@3'])} | {pct(a['hit@5'])} | {pct(a['recall@5'])} "
                     f"| {pct(a['mrr@10'])} | {d['retrieval']['ms_per_query']} |")
    types = sorted({t for d in data for t in d["retrieval"]["by_type"]})
    lines += ["", "## Hit@5 theo loại câu hỏi (%)", "",
              "| Cấu hình | " + " | ".join(f"{t} (n={data[0]['retrieval']['by_type'].get(t, {}).get('n', 0)})" for t in types) + " |",
              "|---" * (len(types) + 1) + "|"]
    for d in data:
        bt = d["retrieval"]["by_type"]
        lines.append(f"| {d['config']} | " + " | ".join(pct(bt.get(t, {}).get("hit@5")) for t in types) + " |")
    srcs = sorted({s for d in data for s in d["retrieval"]["by_source"]})
    if len(srcs) > 1:
        lines += ["", "## Hit@5 theo nguồn câu hỏi (%)", "",
                  "| Cấu hình | " + " | ".join(srcs) + " |", "|---" * (len(srcs) + 1) + "|"]
        for d in data:
            bs = d["retrieval"]["by_source"]
            lines.append(f"| {d['config']} | " + " | ".join(pct(bs.get(s, {}).get("hit@5")) for s in srcs) + " |")
    graded = [d for d in data if d.get("answers")]
    if graded:
        lines += ["", "## Câu trả lời (chấm tay, %)", "",
                  "| Cấu hình | Đã chấm | Đúng | Trích dẫn đúng | Từ chối nhầm | Từ chối đúng (ngoài phạm vi) "
                  "| Đúng khi gold trong top 5 | Đúng khi trượt |",
                  "|---|---|---|---|---|---|---|---|"]
        for d in graded:
            a = d["answers"]
            lines.append(f"| {d['config']} | {a['n_graded']}/{a['n_in_scope']} | {pct(a['accuracy'])} | {pct(a['citation'])} "
                         f"| {pct(a['false_refusal'])} | {pct(a['oos_refusal'])} | {pct(a['accuracy_gold_in_top5'])} "
                         f"| {pct(a['accuracy_gold_missed'])} |")
    out = resolve(RESULTS) / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nĐã ghi {out.relative_to(resolve('.'))}")


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--test", default=TEST_PATH)
    ap.add_argument("--answers", action="store_true", help="sinh câu trả lời (temperature 0) để chấm tay")
    ap.add_argument("--limit", type=int, help="chạy thử với n câu đầu: chỉ in kết quả, không ghi results/")
    ap.add_argument("--force", action="store_true", help="ghi đè file câu trả lời đã chấm")
    ap.add_argument("--grade", metavar="CSV", help="tổng hợp điểm chấm tay")
    ap.add_argument("--summary", action="store_true", help="bảng so sánh mọi results/*.json")
    args = ap.parse_args()

    if args.summary:
        return summary()
    if args.grade:
        return grade(resolve(args.grade), args.test)
    if not args.config:
        ap.error("cần config (hoặc --grade / --summary)")

    from src.retriever import build_retriever, load_index_info

    cfg = load_config(args.config)
    test, sha = load_test(args.test)
    if args.limit:
        test = test[: args.limit]
    retriever = build_retriever(cfg)
    res, errors = evaluate_retrieval(cfg, test, retriever)
    info = load_index_info(resolve(cfg["index_dir"]))

    a = res["all"]
    print(f"\n{cfg['name']}: {a['n']} câu trong phạm vi")
    print("  " + "  ".join(f"{k} {v * 100:.1f}" for k, v in a.items() if k != "n"))
    print(f"  {res['ms_per_query']} ms/câu; {len(errors)} câu trượt top 5")
    if th := res.get("threshold"):
        print(f"  ngưỡng {th['min_score']}: chặn {len(th['oos_blocked'])}/{th['n_oos']} câu ngoài phạm vi, "
              f"chặn nhầm {len(th['in_scope_blocked'])}/{th['n_in_scope']} câu trong phạm vi {th['in_scope_blocked']}")
    if args.limit:
        print(f"(chạy thử {args.limit} câu: không ghi results/)")
    else:
        out = resolve(RESULTS) / f"{cfg['name']}.json"
        old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        data = {
            "config": cfg["name"],
            "config_file": args.config,
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "test_file": args.test,
            "test_sha256": sha,
            "n_questions": len(test),
            "index": {"dir": cfg["index_dir"], "built_at": info["built_at"], "chunks_sha256": info["chunks_sha256"],
                      "embedding": (info.get("embedding") or {}).get("model")},
            "retriever": cfg["retriever"],
            "reranker": cfg.get("reranker"),
            "retrieval": res,
        }
        if old.get("answers") and old["answers"].get("test_sha256") == sha:
            data["answers"] = old["answers"]  # giữ điểm chấm tay nếu bộ test không đổi
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        err = resolve(RESULTS) / "errors" / f"{cfg['name']}.jsonl"
        err.parent.mkdir(parents=True, exist_ok=True)
        err.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in errors), encoding="utf-8")

        print(f"Đã ghi {out.relative_to(resolve('.'))}, các câu trượt: {err.relative_to(resolve('.'))}")

    if args.answers:
        name = cfg["name"] + (f".limit{args.limit}" if args.limit else "")
        generate_answers(cfg, test, retriever, resolve(RESULTS) / "answers" / f"{name}.csv", args.force)


if __name__ == "__main__":
    main()
