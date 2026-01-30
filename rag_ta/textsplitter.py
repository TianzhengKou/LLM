from __future__ import annotations
from typing import List
from .utils import Chunk

def sliding_window_split(
    text: str,
    source: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    min_chunk_size: int = 120
) -> List[Chunk]:
    """
    滑动窗口切分（字符级）。
    - chunk_size: 每块最大字符数（论文建议约 512 token，这里用字符近似；也可改成 tokenizer 级）
    - chunk_overlap: 相邻块重叠字符数（论文示例为 50）
    """
    assert chunk_size > chunk_overlap
    chunks: List[Chunk] = []
    start = 0
    idx = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk_text = text[start:end].strip()
        if len(chunk_text) >= min_chunk_size:
            chunks.append(Chunk(
                chunk_id=f"{source}::chunk{idx}",
                text=chunk_text,
                source=source,
                meta={"start": start, "end": end, "len": len(chunk_text)}
            ))
            idx += 1
        if end == n:
            break
        start = max(0, end - chunk_overlap)
    return chunks
