from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .schemas import Evidence


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_PATTERN.findall(text or "")]


@dataclass
class Chunk:
    source: str
    text: str
    tokens: List[str]


class SimpleRAG:
    """A lightweight local retriever.

    It intentionally has no external service dependency, so the project can run
    immediately. You can replace this class with FAISS/Chroma + embedding later.
    """

    def __init__(self, docs_dir: str | Path):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[Chunk] = []
        self.idf: Dict[str, float] = {}
        self._load_docs()
        self._build_idf()

    def _load_docs(self) -> None:
        if not self.docs_dir.exists():
            return
        for path in sorted(self.docs_dir.glob("**/*")):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8")
            for idx, chunk_text in enumerate(self._split_text(text)):
                tokens = tokenize(chunk_text)
                if not tokens:
                    continue
                self.chunks.append(
                    Chunk(source=f"{path.name}#chunk-{idx+1}", text=chunk_text.strip(), tokens=tokens)
                )

    @staticmethod
    def _split_text(text: str, max_chars: int = 420) -> Iterable[str]:
        sections = re.split(r"(?=^#{1,4}\s+)", text, flags=re.MULTILINE)
        for section in sections:
            section = section.strip()
            if not section:
                continue
            if len(section) <= max_chars:
                yield section
            else:
                paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
                buffer = ""
                for p in paragraphs:
                    if len(buffer) + len(p) > max_chars and buffer:
                        yield buffer
                        buffer = p
                    else:
                        buffer = f"{buffer}\n\n{p}" if buffer else p
                if buffer:
                    yield buffer

    def _build_idf(self) -> None:
        n = max(len(self.chunks), 1)
        df: Dict[str, int] = {}
        for chunk in self.chunks:
            for token in set(chunk.tokens):
                df[token] = df.get(token, 0) + 1
        self.idf = {token: math.log((n + 1) / (freq + 1)) + 1 for token, freq in df.items()}

    def retrieve(self, query: str, top_k: int = 5) -> List[Evidence]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_tf: Dict[str, int] = {}
        for token in query_tokens:
            query_tf[token] = query_tf.get(token, 0) + 1

        scored: List[Tuple[float, Chunk]] = []
        for chunk in self.chunks:
            chunk_tf: Dict[str, int] = {}
            for token in chunk.tokens:
                chunk_tf[token] = chunk_tf.get(token, 0) + 1
            score = 0.0
            for token, q_count in query_tf.items():
                if token in chunk_tf:
                    score += q_count * chunk_tf[token] * self.idf.get(token, 1.0)
            if score > 0:
                normalized = score / math.sqrt(len(chunk.tokens) + 1)
                scored.append((normalized, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [Evidence(source=chunk.source, content=chunk.text, score=round(score, 4)) for score, chunk in scored[:top_k]]
