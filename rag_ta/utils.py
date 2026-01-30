from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Any

def normalize_text(text: str) -> str:
    """轻量清洗：去页眉页脚噪声/多余空白；全角转半角（简化版）。"""
    if not text:
        return ""
    # 合并多空白
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    # 去掉常见页码样式
    text = re.sub(r"\n\s*第?\s*\d+\s*页\s*/\s*\d+\s*页\s*\n", "\n", text)
    return text.strip()

@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    meta: Dict[str, Any]
