"""Ghép pipeline RAG bằng LangChain (LCEL):

    {docs: retriever, question} | assign(answer = to_prompt | llm | StrOutputParser())

Trả về cả câu trả lời lẫn các chunk đã lấy, để giao diện hiện nguồn và evaluate chấm truy xuất.

LLM là Qwen/Qwen3-1.7B chạy local qua HuggingFacePipeline.

Lưu ý: không dùng ChatHuggingFace. Lớp này gọi apply_chat_template mà không truyền
enable_thinking=False, nên Qwen3 luôn "suy nghĩ" (<think>…, bằng tiếng Anh) trước khi trả lời.
Thay vào đó, tự dựng prompt bằng chat template của tokenizer:

    tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False)

rồi đưa chuỗi đó vào HuggingFacePipeline. Tham số sinh (max_new_tokens, temperature…) đặt vào
generation_config của model, return_full_text=False đặt vào pipeline của transformers: hai chỗ này
dùng chung cho cả invoke lẫn stream (HuggingFacePipeline không truyền pipeline_kwargs khi stream).

Chạy thử từ dòng lệnh:
    python -m src.rag configs/baseline_hybrid.yaml "điều kiện làm khóa luận tốt nghiệp?"
    python -m src.rag configs/baseline_hybrid.yaml -f cau_hoi.txt --out ket_qua.jsonl
    python -m src.rag configs/baseline_bm25.yaml --no-llm "học phí gia hạn"   # chỉ xem truy xuất
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from src.config import load_config
from src.prompts import build_messages, source_label
from src.retriever import build_retriever


def load_llm(lcfg: dict):
    """Tokenizer + HuggingFacePipeline của model trong config (phần `llm`)."""
    import torch
    from langchain_huggingface import HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    if lcfg.get("provider", "local") != "local":
        raise ValueError(f"llm.provider '{lcfg['provider']}' chưa hỗ trợ (chỉ có local)")
    device = lcfg.get("device", "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    dtype = lcfg.get("dtype", "auto")
    tok = AutoTokenizer.from_pretrained(lcfg["model"])
    model = AutoModelForCausalLM.from_pretrained(lcfg["model"], dtype=dtype if dtype == "auto" else getattr(torch, dtype))
    model.to(device).eval()

    g = model.generation_config
    g.max_new_tokens = lcfg.get("max_new_tokens", 512)
    temp = lcfg.get("temperature", 0)
    if temp and temp > 0:
        g.do_sample, g.temperature = True, temp
        g.top_p, g.top_k = lcfg.get("top_p", 0.8), lcfg.get("top_k", 20)
    else:  # greedy: kết quả lặp lại được, tiện so sánh cấu hình
        g.do_sample, g.temperature, g.top_p, g.top_k = False, None, None, None
    if lcfg.get("repetition_penalty"):
        g.repetition_penalty = lcfg["repetition_penalty"]

    pipe = pipeline("text-generation", model=model, tokenizer=tok, return_full_text=False)
    return tok, HuggingFacePipeline(pipeline=pipe)


class RAG:
    def __init__(self, cfg: dict, retriever=None, llm: tuple | None = None):
        self.cfg = cfg
        self.retriever = retriever or build_retriever(cfg)
        self.tok, self.llm = llm or load_llm(cfg["llm"])
        self.enable_thinking = cfg["llm"].get("enable_thinking", False)
        answer = RunnableLambda(self.to_prompt) | self.llm | StrOutputParser()
        self.chain = RunnableParallel(docs=self.retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
            answer=answer
        )

    def to_prompt(self, x: dict) -> str:
        return self.tok.apply_chat_template(
            build_messages(x["question"], x["docs"]),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def invoke(self, question: str) -> dict[str, Any]:
        """{'question', 'docs', 'answer', 'seconds'}"""
        t = time.perf_counter()
        out = self.chain.invoke(question)
        out["answer"] = out["answer"].strip()
        out["seconds"] = round(time.perf_counter() - t, 2)
        return out

    def stream(self, question: str) -> Iterator[dict[str, Any]]:
        """Lần đầu trả {'docs': ...}, sau đó từng mẩu {'answer': ...}."""
        for part in self.chain.stream(question):
            yield part


def to_record(out: dict) -> dict:
    return {
        "question": out["question"],
        "answer": out.get("answer"),
        "seconds": out.get("seconds"),
        "sources": [
            {"rank": d.metadata.get("rank"), "chunk_id": d.metadata["chunk_id"], "label": source_label(d)} for d in out["docs"]
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("questions", nargs="*")
    ap.add_argument("-f", "--file", help="file câu hỏi, mỗi dòng một câu (bỏ dòng trống và dòng bắt đầu bằng #)")
    ap.add_argument("--out", help="ghi kết quả ra file jsonl")
    ap.add_argument("--no-llm", action="store_true", help="chỉ chạy truy xuất")
    args = ap.parse_args()

    cfg = load_config(args.config)
    qs = list(args.questions)
    if args.file:
        qs += [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if not qs:
        ap.error("chưa có câu hỏi")

    retriever = build_retriever(cfg)
    rag = None if args.no_llm else RAG(cfg, retriever=retriever)
    records = []
    for q in qs:
        out = {"question": q, "docs": retriever.invoke(q)} if rag is None else rag.invoke(q)
        rec = to_record(out)
        records.append(rec)
        print(f"\n### {q}")
        if rec["answer"] is not None:
            print(f"\n{rec['answer']}\n\n({rec['seconds']} giây)")
        for s in rec["sources"]:
            print(f"  [{s['rank']}] {s['chunk_id']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\nĐã ghi {len(records)} kết quả vào {args.out}")


if __name__ == "__main__":
    main()
