"""内存 BM25 召回：从 docstore 现场构建词项倒排，不落盘、不依赖外部索引。"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .base import Candidate
from .filters import match_filters

_RUN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)
_K1 = 1.5
_B = 0.75


def _tokens(text: str) -> list[str]:
    """中文字符 1-gram + 2-gram；英文/数字沿用字符片段，不引入分词依赖。"""
    out: list[str] = []
    for run in _RUN.findall(text.lower()):
        out.extend(run)
        out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


class KeywordRetriever:
    """关键词侧召回器。节点集合变化时需要重建实例。"""

    source = "keyword"

    def __init__(self, nodes: list[Any], topic: str | None = None, path: str | None = None):
        self._nodes = [
            node for node in nodes
            if match_filters(node.metadata or {}, topic, path)
        ]
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._lengths: list[int] = []
        for idx, node in enumerate(self._nodes):
            md = node.metadata or {}
            text = " ".join([node.text, str(md.get("title") or "")])
            tf = Counter(_tokens(text))
            self._lengths.append(sum(tf.values()))
            for term, count in tf.items():
                self._postings.setdefault(term, []).append((idx, count))

        n = len(self._nodes)
        self._avgdl = sum(self._lengths) / n if n else 0.0
        self._idf = {
            term: math.log(1.0 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    def retrieve(self, query: str, top_n: int) -> list[Candidate]:
        terms = set(_tokens(query))
        if not terms or not self._nodes or not self._avgdl:
            return []

        scores: dict[int, float] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for idx, tf in postings:
                norm = 1 - _B + _B * self._lengths[idx] / self._avgdl
                scores[idx] = scores.get(idx, 0.0) + (
                    idf * tf * (_K1 + 1) / (tf + _K1 * norm)
                )

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        return [
            Candidate(chunk_id=self._nodes[idx].node_id, score=score, source=self.source)
            for idx, score in ranked
            if score > 0
        ]
