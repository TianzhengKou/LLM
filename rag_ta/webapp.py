from __future__ import annotations
import argparse
import gradio as gr

from .retriever import HybridRetriever
from .llm import LocalLLM, LLMConfig
from .prompts import build_prompt

def format_context(chunks):
    lines = []
    for c in chunks:
        lines.append(f"[{c['source']} | {c['chunk_id']}] {c['text']}")
    return "\n\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_dir", required=True)
    ap.add_argument("--llm_model", default="THUDM/chatglm3-6b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--use_reranker", action="store_true")
    ap.add_argument("--load_in_4bit", action="store_true")
    args = ap.parse_args()

    retriever = HybridRetriever(index_dir=args.index_dir, device=args.device)
    llm = LocalLLM(LLMConfig(model_name=args.llm_model, device=args.device, load_in_4bit=args.load_in_4bit))

    def respond(message, history):
        chunks = retriever.hybrid_search(message, k_final=args.top_k, use_reranker=args.use_reranker)
        ctx = format_context(chunks)
        prompt = build_prompt(ctx, message)
        ans = llm.generate(prompt)
        cites = "\n".join([f"- {c['source']} | {c['chunk_id']}" for c in chunks])
        ans = ans + "\n\n---\n**引用**：\n" + cites
        return ans

    demo = gr.ChatInterface(
        fn=respond,
        title="RAG 课程智能助教（本地开源）",
        description="Hybrid Retrieval (BM25 + Dense) + Reranker + Local LLM",
    )
    demo.launch()

if __name__ == "__main__":
    main()
