"""Ghép pipeline RAG bằng LangChain (LCEL):

    {docs: retriever, question} | assign(answer = to_prompt | llm | StrOutputParser())

Trả về cả câu trả lời lẫn các chunk đã lấy, để giao diện hiện nguồn và evaluate chấm truy xuất.

LLM chạy local: Qwen/Qwen3-1.7B qua HuggingFacePipeline (provider: local), hoặc file GGUF lượng tử hóa
qua llama.cpp (provider: llamacpp, vd. Qwen3-4B Q4_K_M), nhanh và nhẹ hơn trên CPU.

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

from langchain_core.language_models.llms import LLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import GenerationChunk
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from src.config import load_config
from src.prompts import PROMPT_VERSION, build_messages, source_label
from src.retriever import build_retriever


def load_llm(lcfg: dict):
    """Tokenizer + LLM (LangChain) của model trong config (phần `llm`).

    provider: local     transformers (HuggingFacePipeline), model là repo Hugging Face
              llamacpp  file GGUF chạy bằng llama.cpp (load_llamacpp)
    """
    provider = lcfg.get("provider", "local")
    if provider == "llamacpp":
        return load_llamacpp(lcfg)
    if provider != "local":
        raise ValueError(f"llm.provider '{provider}' chưa hỗ trợ (local, llamacpp)")

    import torch
    from langchain_huggingface import HuggingFacePipeline
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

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


def load_llamacpp(lcfg: dict):
    """Tokenizer (chỉ để dựng chat template) + LlamaCppLLM chạy file GGUF.

    Prompt vẫn dựng bằng apply_chat_template của tokenizer Hugging Face (truyền được enable_thinking=False),
    rồi đưa chuỗi đó vào llama.cpp dạng completion, giống hệt cách làm với provider local.
    Config: model (repo GGUF hoặc đường dẫn file), file (tên file trong repo), revision, tokenizer (repo có
    chat template), n_ctx, n_threads, device (mps: đẩy hết lớp lên GPU Metal; cpu: chỉ chạy CPU) hoặc n_gpu_layers.
    """
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    from transformers import AutoTokenizer

    path = lcfg["model"] if Path(lcfg["model"]).is_file() else hf_hub_download(
        lcfg["model"], lcfg["file"], revision=lcfg.get("revision"))
    tok = AutoTokenizer.from_pretrained(lcfg["tokenizer"], revision=lcfg.get("tokenizer_revision"))
    n_gpu = lcfg.get("n_gpu_layers", -1 if lcfg.get("device", "cpu") in ("mps", "metal", "cuda") else 0)
    client = Llama(model_path=path, n_ctx=lcfg.get("n_ctx", 8192), n_gpu_layers=n_gpu,
                   n_threads=lcfg.get("n_threads"), seed=0, verbose=False)
    return tok, LlamaCppLLM(client=client, max_tokens=lcfg.get("max_new_tokens", 512),
                            temperature=lcfg.get("temperature", 0) or 0.0,
                            top_p=lcfg.get("top_p", 0.8), top_k=lcfg.get("top_k", 20),
                            repeat_penalty=lcfg.get("repetition_penalty", 1.0))


class LlamaCppLLM(LLM):
    """LLM của LangChain bọc llama_cpp.Llama: nhận chuỗi prompt đã dựng sẵn, hỗ trợ invoke và stream.
    temperature 0 = greedy (kết quả lặp lại được)."""

    client: Any
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    repeat_penalty: float = 1.0

    @property
    def _llm_type(self) -> str:
        return "llamacpp"

    def _params(self, stop: list[str] | None) -> dict:
        greedy = self.temperature <= 0
        return {"max_tokens": self.max_tokens, "temperature": self.temperature,
                "top_p": 1.0 if greedy else self.top_p, "top_k": 1 if greedy else self.top_k,
                "repeat_penalty": self.repeat_penalty, "stop": (stop or []) + ["<|im_end|>"]}

    def _call(self, prompt: str, stop: list[str] | None = None, run_manager=None, **kwargs: Any) -> str:
        return self.client.create_completion(prompt, **self._params(stop))["choices"][0]["text"]

    def _stream(self, prompt: str, stop: list[str] | None = None, run_manager=None, **kwargs: Any):
        for part in self.client.create_completion(prompt, stream=True, **self._params(stop)):
            text = part["choices"][0]["text"]
            if run_manager:
                run_manager.on_llm_new_token(text)
            yield GenerationChunk(text=text)


class RAG:
    def __init__(self, cfg: dict, retriever=None, llm: tuple | None = None):
        self.cfg = cfg
        self.retriever = retriever or build_retriever(cfg)
        self.tok, self.llm = llm or load_llm(cfg["llm"])
        self.enable_thinking = cfg["llm"].get("enable_thinking", False)
        self.prompt_version = cfg["llm"].get("prompt_version", PROMPT_VERSION)
        answer = RunnableLambda(self.to_prompt) | self.llm | StrOutputParser()
        self.chain = RunnableParallel(docs=self.retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
            answer=answer
        )

    def to_prompt(self, x: dict) -> str:
        return self.tok.apply_chat_template(
            build_messages(x["question"], x["docs"], self.prompt_version),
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
