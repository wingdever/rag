"""RRF（倒数排名融合）：不依赖各路分数尺度，按名次合并多路召回。

支持加权（Weighted RRF）：

    score(d) = Σ_r  w_r / (k + rank_r(d))

权重的作用不是「让某一路更容易被选中」，而是**避免通道强弱不平衡时弱路被强路稀释**。
参考实测（vrag-core，BEIR + bge-small-en-v1.5）：当 BM25 明显弱于 Dense 时，
等权 1:1 融合会低于单路 Dense；压低弱路权重后反而超过两路单模。
但权重没有普适最优，只能用本项目自己的失败查询集验证——所以这里只提供机制，
缺省一律 1.0（与加权前的行为逐位一致）。
"""
from __future__ import annotations

import math
from typing import Mapping

from .base import Candidate, FusedResult

# 已知召回路名；用于权重配置校验，避免拼错 key 后静默失效。
KNOWN_SOURCES = ("semantic", "keyword")


def _normalize_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    """校验并归一化权重。缺省全 1.0，未知路名报错而非默默忽略。"""
    if weights is None:
        return {}
    out: dict[str, float] = {}
    for name, val in weights.items():
        if name not in KNOWN_SOURCES:
            raise ValueError(
                f"未知召回路 {name!r}，可选 {KNOWN_SOURCES}"
            )
        w = float(val)
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"权重必须是有限非负数，收到 {name}={val!r}")
        out[name] = w
    return out


def rrf_fuse(runs: list[list[Candidate]], k: int = 60,
             weights: Mapping[str, float] | None = None) -> list[FusedResult]:
    """同一 chunk 被多路命中时累加各路贡献，并保留每路原始分。

    Args:
        runs: 各路召回结果，每路已按分数降序。
        k: RRF 平滑常数，需 > 0。
        weights: {路名: 权重}，缺省路权重为 1.0；权重为 0 等价于该路不参与融合。
    """
    if k <= 0:
        raise ValueError(f"rrf k 必须为正数，收到 {k!r}")
    w = _normalize_weights(weights)

    acc: dict[str, FusedResult] = {}
    for run in runs:
        for rank, cand in enumerate(run, start=1):
            weight = w.get(cand.source, 1.0)
            if weight == 0.0:
                # 权重置 0 = 关闭该路：不贡献融合分。若该 chunk 已被其他有效路收录，
                # 仍补记来源与原始分，便于诊断「这一条在关闭的那路排第几」。
                prev = acc.get(cand.chunk_id)
                if prev is not None:
                    sources = (prev.sources if cand.source in prev.sources
                               else prev.sources + (cand.source,))
                    acc[cand.chunk_id] = FusedResult(
                        chunk_id=prev.chunk_id,
                        score=prev.score,
                        sources=sources,
                        raw_scores={**prev.raw_scores, cand.source: cand.score},
                        ranks={**prev.ranks, cand.source: rank},
                    )
                continue
            contribution = weight / (k + rank)
            prev = acc.get(cand.chunk_id)
            if prev is None:
                acc[cand.chunk_id] = FusedResult(
                    chunk_id=cand.chunk_id,
                    score=contribution,
                    sources=(cand.source,),
                    raw_scores={cand.source: cand.score},
                    ranks={cand.source: rank},
                )
                continue
            sources = prev.sources if cand.source in prev.sources else prev.sources + (cand.source,)
            acc[cand.chunk_id] = FusedResult(
                chunk_id=prev.chunk_id,
                score=prev.score + contribution,
                sources=sources,
                raw_scores={**prev.raw_scores, cand.source: cand.score},
                ranks={**prev.ranks, cand.source: rank},
            )
    return sorted(acc.values(), key=lambda item: (-item.score, item.chunk_id))


def apply_min_score(fused: list[FusedResult],
                    min_score: float) -> tuple[list[FusedResult], int]:
    """按**融合分**过滤最终结果，返回 (保留列表, 被丢弃条数)。

    与「融合前的语义下限」是两件事：
    - 本函数只砍输出，不改变参与融合的候选，因此不改变相对顺序，也不动双路权重结构；
    - 输入已是按融合分降序，保留项顺序不变。

    min_score=0 表示不过滤（关闭）；负数视为配置错误，而不是「关闭」的隐式写法。
    """
    if not math.isfinite(min_score) or min_score < 0:
        raise ValueError(f"min_score 必须是有限非负数，收到 {min_score!r}")
    if min_score == 0.0:
        return list(fused), 0
    kept = [item for item in fused if item.score >= min_score]
    return kept, len(fused) - len(kept)
