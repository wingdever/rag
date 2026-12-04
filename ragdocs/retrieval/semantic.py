"""语义向量召回：复用 llamaIndex retriever，不自建向量表。"""
from __future__ import annotations

from typing import Any

from .base import Candidate


class SemanticRetriever:
    """向量侧召回器；threshold 在融合前作用于余弦相似度。"""

    source = "semantic"

    def __init__(self, index: Any, threshold: float = 0.0):
        self._index = index
        self._threshold = threshold

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        retriever = self._index.as_retriever(similarity_top_k=top_n)
        out: list[Candidate] = []
        for node_with_score in retriever.retrieve(query):
            raw = getattr(node_with_score, "score", None)
            if raw is None:
                continue
            score = float(raw)
            if self._threshold > 0 and score < self._threshold:
                continue
            out.append(Candidate(
                chunk_id=node_with_score.node.node_id,
                score=score,
                source=self.source,
            ))
        return out
