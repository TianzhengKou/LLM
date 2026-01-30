from __future__ import annotations
from typing import List, Tuple
from pathlib import Path
from .utils import normalize_text
from docx import Document
from pypdf import PdfReader

SUPPORTED_EXT = {".txt", ".md", ".pdf", ".docx"}

def load_txt(path: Path) -> str:
    return normalize_text(path.read_text(encoding="utf-8", errors="ignore"))

def load_docx(path: Path) -> str:
    doc = Document(str(path))
    text = "\n".join([p.text for p in doc.paragraphs])
    return normalize_text(text)

def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return normalize_text("\n".join(pages))

def load_documents(data_dir: str) -> List[Tuple[str, str]]:
    """
    返回 [(source_name, text), ...]
    source_name 默认用相对路径，方便溯源。
    """
    p = Path(data_dir)
    docs: List[Tuple[str, str]] = []
    for fp in p.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXT:
            rel = str(fp.relative_to(p))
            if fp.suffix.lower() in {".txt", ".md"}:
                text = load_txt(fp)
            elif fp.suffix.lower() == ".docx":
                text = load_docx(fp)
            elif fp.suffix.lower() == ".pdf":
                text = load_pdf(fp)
            else:
                continue
            if text:
                docs.append((rel, text))
    return docs
