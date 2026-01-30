from __future__ import annotations
import json, pickle
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

def rrf_fusion(rank_lists: List[List[int]], k: int = 60) -> Dict[int, float]:
    """
    Reciprocal Rank Fusion:
    score(d) = sum_i 1 / (k + rank_i(d))
    """
    scores: Dict[int, float] = {}
    for lst in rank_lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores

class HybridRetriever:
    def __init__(
        self,
        index_dir: str,
        embed_model: str | None = None,
        reranker_model: str | None = "BAAI/bge-reranker-large",
        device: str = "cpu",
    ):
        self.index_dir = Path(index_dir)
        self.chunks = [json.loads(l) for l in (self.index_dir/"chunks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.meta = json.loads((self.index_dir/"index_meta.json").read_text(encoding="utf-8"))
        self.embed_model_name = embed_model or self.meta["embed_model"]
        self.embedder = SentenceTransformer(self.embed_model_name, device=device)
        self.faiss_index = faiss.read_index(str(self.index_dir/"faiss.index"))

        with (self.index_dir/"bm25.pkl").open("rb") as f:
            obj = pickle.load(f)
        self.bm25: BM25Okapi = obj["bm25"]
        self.tokenized = obj["tokenized"]

        self.reranker_model_name = reranker_model
        self._reranker = None
        self.device = device

    def _load_reranker(self):
        if self._reranker is None and self.reranker_model_name:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_model_name, device=self.device)
        return self._reranker

    def bm25_search(self, query: str, top_k: int = 20) -> List[int]:
        tokens = self._simple_tokenize(query)
        scores = self.bm25.get_scores(tokens)
        idx = np.argsort(scores)[::-1][:top_k]
        return idx.tolist()

    def dense_search(self, query: str, top_k: int = 20) -> List[int]:
        qv = self.embedder.encode(query, normalize_embeddings=True).astype("float32")[None, :]
        scores, idx = self.faiss_index.search(qv, top_k)
        return idx[0].tolist()

    def hybrid_search(
        self,
        query: str,
        bm25_top_k: int = 20,
        dense_top_k: int = 20,
        k_final: int = 8,
        use_reranker: bool = True,
        rrf_k: int = 60,
        rerank_top_n: int = 10
    ) -> List[Dict]:
        bm = self.bm25_search(query, bm25_top_k)
        de = self.dense_search(query, dense_top_k)
        fused = rrf_fusion([bm, de], k=rrf_k)
        # sort by fused score
        cand = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        cand_ids = [i for i,_ in cand[:max(k_final, rerank_top_n)]]

        # optional rerank with cross-encoder
        if use_reranker and self.reranker_model_name:
            reranker = self._load_reranker()
            pairs = [(query, self.chunks[i]["text"]) for i in cand_ids[:rerank_top_n]]
            rr_scores = reranker.predict(pairs)
            order = np.argsort(rr_scores)[::-1]
            cand_ids = [cand_ids[i] for i in order.tolist()] + cand_ids[rerank_top_n:]
        cand_ids = cand_ids[:k_final]

        return [self.chunks[i] | {"_id": i} for i in cand_ids]

    @staticmethod
    def _simple_tokenize(text: str):
        import re
        tokens = re.split(r"[\s,.;:!?，。；：！？、（）()\[\]{}\"'“”‘’<>《》]+", text)
        return [t for t in tokens if t]
