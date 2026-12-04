"""检索模块的公共数据结构与接口。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Candidate:
    """单路召回的一条候选，score 是该路自己的原始分数。"""
    chunk_id: str
    score: float
    source: str


@dataclass(frozen=True)
class FusedResult:
    """融合后的一条结果，score 为融合分数。

    ranks 保存该 chunk 在每一路里的名次（1 起），用于诊断：
    「这条是语义捞上来的，还是词法捞上来的；两路各排第几」。
    只命中一路的 chunk，ranks 里就只有那一路的键。
    """
    chunk_id: str
    score: float
    sources: tuple[str, ...]
    raw_scores: dict[str, float] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)


class Retriever(Protocol):
    """单路召回器：按分数降序返回至多 top_n 条候选。"""
    def retrieve(self, query: str, top_n: int) -> list[Candidate]: ...
