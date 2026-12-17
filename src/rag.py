"""Ghép pipeline RAG bằng LangChain (LCEL):

    {docs: retriever, question} | assign(answer = to_prompt | llm | StrOutputParser())

Trả về cả câu trả lời lẫn các chunk đã lấy, để giao diện hiện nguồn và evaluate chấm truy xuất.
Nếu retriever trả về danh sách rỗng (reranker chặn vì điểm dưới ngưỡng), trả lời NO_DOCS_ANSWER, không gọi LLM.

LLM chạy local: Qwen/Qwen3-1.7B qua HuggingFacePipeline (provider: local), hoặc file GGUF lượng tử hóa
qua llama.cpp (provider: llamacpp, vd. Qwen3-4B Q4_K_M), nhanh và nhẹ hơn trên CPU.
Hoặc gọi một service bên ngoài theo chuẩn OpenAI /chat/completions (provider: openai), có base_url và
api_key: OpenAI, OpenRouter, Groq, vLLM, Ollama… Khi đó gửi thẳng danh sách message (system, user), không
dùng chat template của tokenizer.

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
import os
import re
import time
from pathlib import Path
from typing import Any, Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.llms import LLM
from langchain_core.messages import AIMessage, AIMessageChunk, convert_to_openai_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult, GenerationChunk
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough

from src.config import load_config
from src.prompts import NO_DOCS_ANSWER, PROMPT_VERSION, build_messages, source_label
from src.retriever import build_retriever


def load_llm(lcfg: dict):
    """Tokenizer + LLM (LangChain) của model trong config (phần `llm`).

    provider: local     transformers (HuggingFacePipeline), model là repo Hugging Face
              llamacpp  file GGUF chạy bằng llama.cpp (load_llamacpp)
              openai    service bên ngoài theo chuẩn OpenAI (load_openai); tokenizer trả về None
    """
    provider = lcfg.get("provider", "local")
    if provider == "llamacpp":
        return load_llamacpp(lcfg)
    if provider == "openai":
        return load_openai(lcfg)
    if provider != "local":
        raise ValueError(f"llm.provider '{provider}' chưa hỗ trợ (local, llamacpp, openai)")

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


def expand_env(value: Any, field: str, required: bool = True) -> Any:
    """Thay ${TÊN_BIẾN} bằng giá trị biến môi trường (đọc từ .env hoặc Secrets của Space).
    required=False: biến chưa đặt thì thay bằng chuỗi rỗng."""
    if not isinstance(value, str):
        return value

    def sub(m: re.Match) -> str:
        v = os.getenv(m.group(1))
        if not v and required:
            raise ValueError(f"llm.{field}: chưa đặt biến môi trường {m.group(1)} (trong .env hoặc Secrets của Space)")
        return v or ""

    return re.sub(r"\$\{(\w+)\}", sub, value)


def load_openai(lcfg: dict):
    """Service bên ngoài theo chuẩn OpenAI. Config: base_url, api_key, model, temperature, max_new_tokens,
    timeout, extra_body. base_url / api_key / model nhận dạng ${TÊN_BIẾN}: nên để api_key trong .env, không
    ghi thẳng vào file config (file config được commit)."""
    base_url = expand_env(lcfg.get("base_url"), "base_url")
    if not base_url:
        raise ValueError("llm.base_url bắt buộc với provider openai")
    llm = OpenAICompatChat(
        base_url=base_url.rstrip("/"),
        api_key=expand_env(lcfg.get("api_key"), "api_key", required=False) or None,
        model=expand_env(lcfg["model"], "model"),
        temperature=lcfg.get("temperature", 0) or 0.0,
        max_tokens=lcfg.get("max_new_tokens", 512),
        timeout=lcfg.get("timeout", 120),
        extra_body=lcfg.get("extra_body") or {},
        max_retries=lcfg.get("max_retries", 5),
    )
    return None, llm


class OpenAICompatChat(BaseChatModel):
    """Chat model của LangChain gọi POST {base_url}/chat/completions (chuẩn OpenAI) bằng httpx,
    hỗ trợ invoke và stream (SSE). Không cần thư viện openai."""

    base_url: str
    api_key: str | None = None
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 120
    extra_body: dict = {}
    max_retries: int = 5

    @property
    def _llm_type(self) -> str:
        return "openai-compatible"

    def _request(self, messages, stop, stream: bool) -> dict:
        body = {"model": self.model, "messages": convert_to_openai_messages(messages),
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": stream, **self.extra_body}
        if stop:
            body["stop"] = stop
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return {"method": "POST", "url": f"{self.base_url}/chat/completions", "json": body, "headers": headers,
                "timeout": self.timeout}

    @staticmethod
    def _check(r) -> None:
        if r.status_code >= 400:
            r.read()
            raise RuntimeError(f"API trả lỗi {r.status_code} từ {r.request.url}: {r.text[:500]}")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        import httpx

        for attempt in range(self.max_retries + 1):  # thử lại khi lỗi mạng, 429 hoặc 5xx
            try:
                r = httpx.request(**self._request(messages, stop, stream=False))
                if r.status_code != 429 and r.status_code < 500:
                    break
            except httpx.TransportError:
                if attempt == self.max_retries:
                    raise
            time.sleep(min(2 ** (attempt + 1), 30))  # 2, 4, 8, 16, 30 giây
        self._check(r)
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))],
                          llm_output={"usage": data.get("usage"), "model": data.get("model")})

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        import httpx

        with httpx.stream(**self._request(messages, stop, stream=True)) as r:
            self._check(r)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                choices = json.loads(payload).get("choices") or []
                text = (choices[0].get("delta") or {}).get("content") if choices else None
                if text:
                    if run_manager:
                        run_manager.on_llm_new_token(text)
                    yield ChatGenerationChunk(message=AIMessageChunk(content=text))


class RAG:
    def __init__(self, cfg: dict, retriever=None, llm: tuple | None = None):
        self.cfg = cfg
        self.retriever = retriever or build_retriever(cfg)
        self.tok, self.llm = llm or load_llm(cfg["llm"])
        self.enable_thinking = cfg["llm"].get("enable_thinking", False)
        self.prompt_version = cfg["llm"].get("prompt_version", PROMPT_VERSION)
        answer = RunnableBranch(
            (lambda x: not x["docs"], RunnableLambda(lambda _: NO_DOCS_ANSWER)),  # bị chặn bởi ngưỡng reranker
            RunnableLambda(self.to_prompt) | self.llm | StrOutputParser(),
        )
        self.chain = RunnableParallel(docs=self.retriever, question=RunnablePassthrough()) | RunnablePassthrough.assign(
            answer=answer
        )

    def to_prompt(self, x: dict) -> str | list[dict]:
        messages = build_messages(x["question"], x["docs"], self.prompt_version)
        if self.tok is None:  # service bên ngoài (provider: openai): gửi thẳng danh sách message
            return messages
        return self.tok.apply_chat_template(
            messages,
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
