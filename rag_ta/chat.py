from __future__ import annotations
import argparse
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

    print("输入问题，回车发送；输入 /exit 退出。")
    while True:
        q = input("\n你：").strip()
        if not q:
            continue
        if q.lower() in {"/exit", "exit", "quit"}:
            break
        chunks = retriever.hybrid_search(q, k_final=args.top_k, use_reranker=args.use_reranker)
        ctx = format_context(chunks)
        prompt = build_prompt(ctx, q)
        ans = llm.generate(prompt)
        print("\n助教：", ans)
        print("\n引用：")
        for c in chunks:
            print(f"- {c['source']} | {c['chunk_id']}")

if __name__ == "__main__":
    main()
