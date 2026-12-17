"""Retriever: vector, BM25 hoặc hybrid, đọc tham số từ config; tùy chọn reranker và ngưỡng điểm.

Dùng chung cho app.py và evaluate.py, để kết quả đánh giá khớp với hệ thống demo.
Khi load index phải kiểm tra index_info.json khớp với embedding model trong config.

    from src.retriever import build_retriever
    r = build_retriever(cfg)
    docs = r.invoke("điều kiện làm khóa luận")      # top final_k, Document của LangChain
    docs = r.search("điều kiện làm khóa luận", 10)  # top k bất kỳ (dùng khi đánh giá)

Reranker (mục reranker trong config, Giai đoạn 6): lấy `candidates` chunk đầu của retriever, cho một
cross-encoder chấm lại từng cặp (câu hỏi, chunk) rồi xếp lại, giữ final_k chunk điểm cao nhất.
Điểm reranker nằm trong [0, 1] (sigmoid), ghi vào metadata["rerank_score"].
Ngưỡng `min_score`: nếu chunk điểm cao nhất vẫn dưới ngưỡng, invoke() trả về danh sách rỗng và RAG
từ chối luôn, không gọi LLM. search() không áp ngưỡng, để chỉ số truy xuất vẫn so được với cấu hình cũ.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import unicodedata
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import resolve

BM25_DEFAULT = {"ngram": 2, "fold_accents": True, "k1": 1.5, "b": 0.75}


# ---------------------------------------------------------------- tách từ cho BM25


def fold(s: str) -> str:
    """Bỏ dấu tiếng Việt: 'điều kiện' -> 'dieu kien'."""
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def bm25_tokens(text: str, ngram: int = 2, fold_accents: bool = True, **_: Any) -> list[str]:
    """Âm tiết viết thường (+ cặp âm tiết liền nhau để bắt từ ghép như 'khóa_luận').
    fold_accents: thêm bản không dấu của mọi token, để câu hỏi gõ không dấu vẫn khớp."""
    syl = re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())
    toks = list(syl)
    if ngram >= 2:
        toks += [f"{a}_{b}" for a, b in zip(syl, syl[1:])]
    if fold_accents:
        toks += [f"~{fold(t)}" for t in toks]  # tiền tố ~ để bản không dấu không trùng với từ có sẵn
    return toks


# ---------------------------------------------------------------- tiện ích index


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_chunks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def to_document(chunk: dict, **extra: Any) -> Document:
    meta = {k: v for k, v in chunk.items() if k != "text"}
    meta.update(extra)
    return Document(page_content=chunk["text"], metadata=meta)


def import_faiss():
    """Import faiss SAU torch. faiss-cpu và torch mỗi bên mang một bản libomp.dylib; nếu faiss nạp trước,
    torch dùng nhầm bản của faiss và chương trình segfault khi nạp LLM (macOS, đã gặp với Qwen3 trên mps)."""
    import torch  # noqa: F401

    import faiss

    return faiss


# HF Space phần cứng ZeroGPU: GPU chỉ được cấp khi chạy trong hàm có @spaces.GPU (model đã .to("cuda") lúc
# khởi động). Gói `spaces` chỉ có trên Space; trên máy và trên Space CPU, on_gpu không làm gì.
try:
    import spaces

    def on_gpu(fn):
        return spaces.GPU(duration=15)(fn)  # embed 1 câu hỏi chỉ mất chưa tới 1 giây; duration ngắn được xếp hàng sớm hơn
except ImportError:
    def on_gpu(fn):
        return fn


EMBEDDINGS: dict[str, Any] = {}  # khóa "model@revision" -> HuggingFaceEmbeddings; để hàm on_gpu chỉ nhận chuỗi


@on_gpu
def embed_query(key: str, text: str) -> list[float]:
    return EMBEDDINGS[key].embed_query(text)


def load_embeddings(ecfg: dict):
    """HuggingFaceEmbeddings (sentence-transformers), vector đã chuẩn hóa để dùng tích vô hướng = cosine."""
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(
        model_name=ecfg["model"],
        model_kwargs={"device": ecfg.get("device", "cpu"), **({"revision": ecfg["revision"]} if ecfg.get("revision") else {})},
        encode_kwargs={"normalize_embeddings": True, "batch_size": ecfg.get("batch_size", 8)},
    )
    if ecfg.get("max_seq_length"):
        emb._client.max_seq_length = ecfg["max_seq_length"]
    EMBEDDINGS[f"{ecfg['model']}@{ecfg.get('revision')}"] = emb
    return emb


# ---------------------------------------------------------------- retriever con


class VectorRetriever(BaseRetriever):
    index: Any
    chunks: list[dict]
    embeddings: Any
    k: int = 10
    query_prefix: str = ""

    embeddings_key: str | None = None  # khóa trong EMBEDDINGS; có thì embed qua embed_query (chạy GPU trên ZeroGPU)

    def search(self, query: str, k: int) -> list[Document]:
        text = self.query_prefix + query
        vec = embed_query(self.embeddings_key, text) if self.embeddings_key else self.embeddings.embed_query(text)
        v = np.asarray([vec], dtype="float32")
        scores, ids = self.index.search(v, k)
        return [to_document(self.chunks[i], score=float(s), retriever="vector")
                for s, i in zip(scores[0], ids[0]) if i >= 0]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.search(query, self.k)


class BM25IndexRetriever(BaseRetriever):
    bm25: Any
    chunks: list[dict]
    tokenizer: dict
    k: int = 10

    def search(self, query: str, k: int) -> list[Document]:
        scores = self.bm25.get_scores(bm25_tokens(query, **self.tokenizer))
        top = np.argsort(-scores, kind="stable")[:k]
        return [to_document(self.chunks[i], score=float(scores[i]), retriever="bm25") for i in top if scores[i] > 0]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.search(query, self.k)


class Reranker:
    """Cross-encoder (sentence-transformers): đọc câu hỏi và chunk cùng lúc, cho một điểm liên quan trong [0, 1]."""

    def __init__(self, rcfg: dict):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            rcfg["model"],
            revision=rcfg.get("revision"),
            device=rcfg.get("device", "cpu"),
            max_length=rcfg.get("max_length", 1024),  # chunk dài nhất 884 token (tokenizer bge-m3): không bị cắt
        )
        self.batch_size = rcfg.get("batch_size", 8)

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return docs
        scores = self.model.predict([(query, d.page_content) for d in docs], batch_size=self.batch_size,
                                    show_progress_bar=False)
        for d, s in zip(docs, scores):
            d.metadata["rerank_score"] = float(s)
        return sorted(docs, key=lambda d: -d.metadata["rerank_score"])


class UITRetriever(BaseRetriever):
    """Retriever dùng trong app và evaluate: trả về final_k chunk đầu."""

    inner: Any
    final_k: int = 5
    mode: str = "hybrid"
    reranker: Any = None
    candidates: int = 20          # số chunk đưa vào reranker
    min_score: float | None = None  # ngưỡng điểm reranker của chunk đầu (chỉ áp trong invoke)

    def search(self, query: str, k: int | None = None) -> list[Document]:
        k = k or self.final_k
        n = max(k, self.candidates) if self.reranker else k
        if self.mode == "hybrid":
            for r in self.inner.retrievers:  # mỗi nhánh lấy ít nhất n để danh sách gộp đủ dài
                r.k = max(r.k, n)
            docs = self.inner.invoke(query)[:n]
        else:
            docs = self.inner.search(query, max(n, self.inner.k))[:n]
        if self.reranker:
            docs = self.reranker.rerank(query, docs)
        out = docs[:k]
        for rank, d in enumerate(out, 1):
            d.metadata["rank"] = rank
        return out

    def below_threshold(self, docs: list[Document]) -> bool:
        """True nếu có ngưỡng và chunk tốt nhất vẫn dưới ngưỡng (câu hỏi có lẽ ngoài phạm vi các văn bản)."""
        if self.min_score is None or not self.reranker:
            return False
        return not docs or docs[0].metadata["rerank_score"] < self.min_score

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        docs = self.search(query)
        return [] if self.below_threshold(docs) else docs


# ---------------------------------------------------------------- dựng từ config


def load_index_info(index_dir: Path) -> dict:
    p = index_dir / "index_info.json"
    if not p.exists():
        raise FileNotFoundError(f"Chưa có index ở {index_dir}. Chạy: python -m src.build_index <config>")
    info = json.loads(p.read_text(encoding="utf-8"))
    if sha256_file(index_dir / "chunks.jsonl") != info["chunks_sha256"]:
        raise RuntimeError(f"{index_dir}/chunks.jsonl không khớp index_info.json. Build lại index.")
    src = resolve(info.get("chunks_source", "data/chunks.jsonl"))
    if src.exists() and sha256_file(src) != info["chunks_sha256"]:
        warnings.warn(f"{src} đã thay đổi sau lần build index ({info['built_at']}). Nên build lại index.", stacklevel=2)
    return info


def build_retriever(cfg: dict) -> UITRetriever:
    rcfg = cfg["retriever"]
    mode = rcfg["mode"]
    index_dir = resolve(cfg["index_dir"])
    info = load_index_info(index_dir)
    chunks = read_chunks(index_dir / "chunks.jsonl")

    def vector() -> VectorRetriever:
        faiss = import_faiss()
        ecfg = cfg.get("embedding") or {}
        built = info.get("embedding") or {}
        if not built:
            raise RuntimeError(f"Index ở {index_dir} chưa có phần vector. Build bằng config có embedding.")
        if built["model"] != ecfg.get("model"):
            raise RuntimeError(
                f"Index vector build bằng '{built['model']}' nhưng config dùng '{ecfg.get('model')}'. "
                f"Build lại: python -m src.build_index <config>"
            )
        meta = json.loads((index_dir / "faiss_meta.json").read_text(encoding="utf-8"))
        assert meta["chunk_ids"] == [c["chunk_id"] for c in chunks], "faiss_meta.json lệch thứ tự chunk"
        return VectorRetriever(
            index=faiss.read_index(str(index_dir / "faiss.index")),
            chunks=chunks,
            embeddings=load_embeddings({**ecfg, "max_seq_length": built.get("max_seq_length")}),
            embeddings_key=f"{ecfg['model']}@{ecfg.get('revision')}",
            k=rcfg.get("vector_k", 10),
            query_prefix=ecfg.get("query_prefix", ""),
        )

    def bm25() -> BM25IndexRetriever:
        with (index_dir / "bm25.pkl").open("rb") as f:
            data = pickle.load(f)
        assert data["chunk_ids"] == [c["chunk_id"] for c in chunks], "bm25.pkl lệch thứ tự chunk"
        want = {**BM25_DEFAULT, **(cfg.get("bm25") or {})}
        if cfg.get("bm25") and want != data["tokenizer"]:
            raise RuntimeError(f"BM25 trong index dùng {data['tokenizer']}, config muốn {want}. Build lại index.")
        return BM25IndexRetriever(bm25=data["bm25"], chunks=chunks, tokenizer=data["tokenizer"], k=rcfg.get("bm25_k", 10))

    if mode == "vector":
        inner = vector()
    elif mode == "bm25":
        inner = bm25()
    elif mode == "hybrid":
        from langchain_classic.retrievers import EnsembleRetriever

        inner = EnsembleRetriever(
            retrievers=[vector(), bm25()],
            weights=rcfg.get("weights", [0.5, 0.5]),
            c=rcfg.get("rrf_c", 60),
            id_key="chunk_id",
        )
    else:
        raise ValueError(f"retriever.mode không hợp lệ: {mode}")
    rr = cfg.get("reranker") or {}
    if rr.get("min_score") is not None and not rr.get("model"):
        raise ValueError("reranker.min_score cần reranker.model")
    return UITRetriever(
        inner=inner,
        final_k=rcfg.get("final_k", 5),
        mode=mode,
        reranker=Reranker(rr) if rr.get("model") else None,
        candidates=rr.get("candidates", 20),
        min_score=rr.get("min_score"),
    )
