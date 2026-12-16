"""Giai đoạn 3 và 6: build chỉ mục tìm kiếm từ chunks.jsonl.

Input : data/chunks.jsonl + một file trong configs/
Output: <index_dir trong config>/
        chunks.jsonl (bản chép, để index tự đủ khi đưa lên Hub), faiss.index, faiss_meta.json, bm25.pkl, index_info.json

Chạy: python -m src.build_index configs/baseline_hybrid.yaml

- BM25 luôn được build (không cần model).
- Vector (FAISS, tích vô hướng trên vector đã chuẩn hóa = cosine) chỉ build khi config có `embedding`.
  Config không có embedding (baseline_bm25) thì giữ nguyên phần vector đã có nếu chunks không đổi.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import load_config, resolve
from src.retriever import BM25_DEFAULT, bm25_tokens, import_faiss, load_embeddings, read_chunks, sha256_file


def model_revision(model: str) -> str | None:
    """Commit của model trong cache Hugging Face (None nếu là đường dẫn trên máy)."""
    if Path(model).exists():
        return None
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(model, "config.json")
    return Path(p).parent.name if isinstance(p, str) else None


def build_vector(chunks: list[dict], ecfg: dict, out: Path) -> dict:
    faiss = import_faiss()
    emb = load_embeddings(ecfg)
    st = emb._client
    lens = [len(st.tokenizer(c["text"])["input_ids"]) for c in chunks]
    max_len = ecfg.get("max_seq_length") or st.max_seq_length
    if max(lens) > max_len:
        raise RuntimeError(f"Chunk dài nhất {max(lens)} token > max_seq_length {max_len}: sẽ bị cắt khi embedding.")
    print(f"Token / chunk (tokenizer của model): TB {np.mean(lens):.0f}, max {max(lens)}; max_seq_length {max_len}")

    vecs = np.asarray(emb.embed_documents([c["text"] for c in chunks]), dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "faiss_meta.json").write_text(
        json.dumps({"chunk_ids": [c["chunk_id"] for c in chunks], "model": ecfg["model"]}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return {
        "model": ecfg["model"],
        "revision": ecfg.get("revision") or model_revision(ecfg["model"]),
        "dim": int(vecs.shape[1]),
        "max_seq_length": int(max_len),
        "normalize": True,
        "query_prefix": ecfg.get("query_prefix", ""),
        "chunk_tokens_max": int(max(lens)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    src = resolve(cfg.get("chunks", "data/chunks.jsonl"))
    out = resolve(cfg["index_dir"])
    out.mkdir(parents=True, exist_ok=True)
    chunks = read_chunks(src)
    sha = sha256_file(src)

    old = json.loads((out / "index_info.json").read_text(encoding="utf-8")) if (out / "index_info.json").exists() else {}
    shutil.copyfile(src, out / "chunks.jsonl")
    info = {
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg["name"],
        "chunks_source": str(src.relative_to(resolve("."))) if src.is_relative_to(resolve(".")) else str(src),
        "chunks_sha256": sha,
        "n_chunks": len(chunks),
    }

    # BM25
    from rank_bm25 import BM25Okapi

    tok = {**BM25_DEFAULT, **(cfg.get("bm25") or {})}
    bm25 = BM25Okapi([bm25_tokens(c["text"], **tok) for c in chunks], k1=tok["k1"], b=tok["b"])
    with (out / "bm25.pkl").open("wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["chunk_id"] for c in chunks], "tokenizer": tok}, f)
    info["bm25"] = tok
    print(f"BM25: {len(chunks)} chunk, tách từ {tok}")

    # Vector
    if cfg.get("embedding"):
        info["embedding"] = build_vector(chunks, cfg["embedding"], out)
        print(f"FAISS: {len(chunks)} vector {info['embedding']['dim']} chiều, model {cfg['embedding']['model']}")
    elif old.get("embedding") and old.get("chunks_sha256") == sha and (out / "faiss.index").exists():
        info["embedding"] = old["embedding"]
        print("Giữ phần vector đã build trước (chunks không đổi).")
    else:
        for name in ("faiss.index", "faiss_meta.json"):
            (out / name).unlink(missing_ok=True)
        info["embedding"] = None
        print("Không có embedding trong config: chỉ có BM25.")

    (out / "index_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã ghi index vào {out.relative_to(resolve('.'))}")


if __name__ == "__main__":
    main()
