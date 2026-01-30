from __future__ import annotations
import argparse, json, os
from pathlib import Path
from tqdm import tqdm
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from .docloaders import load_documents
from .textsplitter import sliding_window_split
from .utils import Chunk

def simple_tokenize(text: str):
    # 简单 token：按空白与常见标点切分（中文可用字切分/结巴；这里尽量保持轻依赖）
    import re
    tokens = re.split(r"[\s,.;:!?，。；：！？、（）()\[\]{}\"'“”‘’<>《》]+", text)
    return [t for t in tokens if t]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--index_dir", required=True)
    ap.add_argument("--embed_model", default="BAAI/bge-large-zh-v1.5")
    ap.add_argument("--chunk_size", type=int, default=512)
    ap.add_argument("--chunk_overlap", type=int, default=50)
    ap.add_argument("--faiss_index", default="hnsw", choices=["flat", "hnsw"])
    ap.add_argument("--hnsw_m", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.index_dir, exist_ok=True)

    docs = load_documents(args.data_dir)
    all_chunks: list[Chunk] = []
    for src, text in docs:
        all_chunks.extend(sliding_window_split(
            text=text,
            source=src,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap
        ))

    # Save chunks
    chunks_path = Path(args.index_dir) / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps({
                "chunk_id": c.chunk_id,
                "source": c.source,
                "text": c.text,
                "meta": c.meta
            }, ensure_ascii=False) + "\n")

    # BM25
    tokenized = [simple_tokenize(c.text) for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    bm25_path = Path(args.index_dir) / "bm25.pkl"
    import pickle
    with bm25_path.open("wb") as f:
        pickle.dump({"bm25": bm25, "tokenized": tokenized}, f)

    # Embeddings + FAISS
    model = SentenceTransformer(args.embed_model)
    vecs = []
    for c in tqdm(all_chunks, desc="Embedding"):
        v = model.encode(c.text, normalize_embeddings=True)
        vecs.append(v)
    vecs = np.vstack(vecs).astype("float32")

    dim = vecs.shape[1]
    if args.faiss_index == "flat":
        index = faiss.IndexFlatIP(dim)  # IP because normalized => cosine
    else:
        index = faiss.IndexHNSWFlat(dim, args.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64

    index.add(vecs)
    faiss.write_index(index, str(Path(args.index_dir) / "faiss.index"))

    meta = {
        "embed_model": args.embed_model,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "faiss_index": args.faiss_index,
        "num_chunks": len(all_chunks),
        "dim": dim
    }
    Path(args.index_dir, "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ Done. chunks={len(all_chunks)} saved to {args.index_dir}")

if __name__ == "__main__":
    main()
