"""语义向量召回：复用 llamaIndex retriever，不自建向量表。"""
from __future__ import annotations

from typing import Any

from .base import Candidate


class SemanticRetriever:
    """向量侧召回器；floor 在融合前作用于余弦相似度（故用 0~1 尺度）。

    注意命名：这里只做「候选下限」，不是最终输出的分数闸门
    （后者是 rrf.apply_min_score，作用于融合分）。两者语义不同，别混用。
    """

    source = "semantic"

    def __init__(self, index: Any, floor: float = 0.0, filters: Any = None):
        self._index = index
        self._floor = floor
        self._filters = filters

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        retriever = self._index.as_retriever(
            similarity_top_k=top_n, filters=self._filters
        )
        out: list[Candidate] = []
        for node_with_score in retriever.retrieve(query):
            raw = getattr(node_with_score, "score", None)
            if raw is None:
                continue
            score = float(raw)
            if self._floor > 0 and score < self._floor:
                continue
            out.append(Candidate(
                chunk_id=node_with_score.node.node_id,
                score=score,
                source=self.source,
            ))
        return out
