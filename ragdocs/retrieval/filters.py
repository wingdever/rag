"""topic / path 过滤条件的统一构造与判定。

语义侧用 MetadataFilters 传给 llamaIndex，关键词侧在构造 BM25 前按同一
语义筛节点。两侧的判定必须一致，否则 RRF 融合会混入不合条件的候选。
"""
from __future__ import annotations

from typing import Any


def _clean(value: str | None) -> str | None:
    v = (value or "").strip()
    return v or None


def build_metadata_filters(topic: str | None, path: str | None):
    """把 topic / path 转成 llamaIndex 的 MetadataFilters；无过滤条件时返回 None。"""
    from llama_index.core.vector_stores.types import (
        FilterOperator,
        MetadataFilter,
        MetadataFilters,
    )

    topic, path = _clean(topic), _clean(path)
    conditions: list[MetadataFilter] = []
    if topic:
        conditions.append(MetadataFilter(key="topic", value=topic, operator=FilterOperator.EQ))
    if path:
        conditions.append(MetadataFilter(key="path", value=path, operator=FilterOperator.CONTAINS))
    if not conditions:
        return None
    return MetadataFilters(filters=conditions)


def match_filters(metadata: dict[str, Any] | None, topic: str | None, path: str | None) -> bool:
    """关键词侧使用的同一套判定：topic 等值，path 子串包含。"""
    md = metadata or {}
    topic, path = _clean(topic), _clean(path)
    if topic and str(md.get("topic") or "") != topic:
        return False
    if path and path not in str(md.get("path") or ""):
        return False
    return True
