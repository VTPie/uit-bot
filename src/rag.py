"""Ghép pipeline RAG bằng LangChain (LCEL):

    retriever | format_docs | to_prompt | llm | StrOutputParser()

LLM là Qwen/Qwen3-1.7B chạy local qua HuggingFacePipeline.

Lưu ý: không dùng ChatHuggingFace. Lớp này gọi apply_chat_template mà không truyền
enable_thinking=False, nên Qwen3 luôn "suy nghĩ" (<think>…, bằng tiếng Anh) trước khi trả lời.
Thay vào đó, tự dựng prompt bằng chat template của tokenizer:

    tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False)

rồi đưa chuỗi đó vào HuggingFacePipeline (pipeline_kwargs có return_full_text=False).
"""
