"""RRF（倒数排名融合）：不依赖各路分数尺度，按名次合并多路召回。"""
from __future__ import annotations

from .base import Candidate, FusedResult


def rrf_fuse(runs: list[list[Candidate]], k: int = 60) -> list[FusedResult]:
    """同一 chunk 被多路命中时累加各路贡献，并保留每路原始分。"""
    acc: dict[str, FusedResult] = {}
    for run in runs:
        for rank, cand in enumerate(run, start=1):
            contribution = 1.0 / (k + rank)
            prev = acc.get(cand.chunk_id)
            if prev is None:
                acc[cand.chunk_id] = FusedResult(
                    chunk_id=cand.chunk_id,
                    score=contribution,
                    sources=(cand.source,),
                    raw_scores={cand.source: cand.score},
                )
                continue
            sources = prev.sources if cand.source in prev.sources else prev.sources + (cand.source,)
            acc[cand.chunk_id] = FusedResult(
                chunk_id=prev.chunk_id,
                score=prev.score + contribution,
                sources=sources,
                raw_scores={**prev.raw_scores, cand.source: cand.score},
            )
    return sorted(acc.values(), key=lambda item: (-item.score, item.chunk_id))
