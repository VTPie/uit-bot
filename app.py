"""Giao diện Gradio của UIT Bot (chạy trên máy và trên Hugging Face Space).

Chạy: python app.py [configs/production.yaml]          # như trên Space: Qwen3-4B Q4 chỉ dùng CPU, 2 luồng
      python app.py configs/finetuned_hybrid_q4b.yaml  # trên Mac: cùng cấu hình, chạy GPU Metal (nhanh hơn)

Mỗi câu hỏi được trả lời độc lập (chưa dùng lịch sử hội thoại để truy xuất).
"""

from __future__ import annotations

import os
import sys

import gradio as gr

from src.config import load_config
from src.prompts import source_label
from src.rag import RAG

EXAMPLES = [
    "Điều kiện để được làm khóa luận tốt nghiệp là gì?",
    "nợ tiếng anh có làm KLTN được ko",
    "Đi thi trễ bao nhiêu phút thì không được vào phòng thi?",
    "em bị cảnh báo học vụ 2 lần rồi thì sao ạ",
    "Bài báo hội nghị được hỗ trợ bao nhiêu tiền?",
    "Muốn học song ngành thì cần điều kiện gì?",
]

NOTE = "*Thông tin mang tính tham khảo, vui lòng xác nhận với phòng ban liên quan.*"


def format_sources(docs) -> str:
    if not docs:
        return "Không tìm thấy đoạn văn bản liên quan."
    return "\n".join(f"{i}. {source_label(d)}" for i, d in enumerate(docs, 1))


def build_app(rag: RAG) -> gr.Blocks:
    def respond(question: str, history: list[dict]):
        question = (question or "").strip()
        if not question:
            yield "", history, gr.skip()
            return
        history = history + [{"role": "user", "content": question}, {"role": "assistant", "content": ""}]
        sources = ""
        yield "", history, "Đang tìm văn bản liên quan..."
        for part in rag.stream(question):
            if "docs" in part:
                sources = format_sources(part["docs"])
                yield "", history, sources
            if "answer" in part:
                history[-1]["content"] = (history[-1]["content"] + part["answer"]).lstrip()
                yield "", history, sources

    with gr.Blocks(title="UIT Bot") as demo:
        gr.Markdown(
            "# UIT Bot\nHỏi đáp về quy chế, quy định, quy trình đào tạo của Trường Đại học Công nghệ Thông tin "
            "(ĐHQG-HCM). Câu trả lời dựa trên 14 văn bản của Trường, có trích dẫn nguồn."
        )
        chat = gr.Chatbot(height=480, label="Hội thoại", placeholder="Đặt câu hỏi bên dưới. Mỗi câu hỏi được trả lời độc lập.")
        with gr.Row():
            q = gr.Textbox(placeholder="Ví dụ: điều kiện làm khóa luận tốt nghiệp", show_label=False, scale=8, autofocus=True)
            send = gr.Button("Gửi", variant="primary", scale=1)
        gr.Examples(EXAMPLES, inputs=q, label="Câu hỏi gợi ý")
        with gr.Accordion("Nguồn tham khảo (các đoạn văn bản đưa cho bot)", open=True):
            sources = gr.Markdown()
        gr.Markdown(NOTE)
        clear = gr.Button("Xóa hội thoại", size="sm")

        q.submit(respond, [q, chat], [q, chat, sources])
        send.click(respond, [q, chat], [q, chat, sources])
        clear.click(lambda: ([], ""), None, [chat, sources])
    return demo


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else os.getenv("UIT_BOT_CONFIG", "configs/production.yaml")
    rag = RAG(load_config(path))
    build_app(rag).queue(default_concurrency_limit=1).launch(theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
