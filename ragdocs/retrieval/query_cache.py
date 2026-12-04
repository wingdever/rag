"""query 向量缓存：把「取 query 向量」与「检索」解耦的落地件。

为什么需要它：
    远程 embedding 走公网，一次几百毫秒。检索层每次查询都要一条 query 向量，
    而 Web 测试台调 top_k / 权重 / 下限时**query 根本没变**——每次都在重复出网。
    把向量按 (模型指纹, query) 缓存后，调参的延迟大头直接消失。

为什么要带模型指纹：
    同一段文本在不同模型下的向量不可混用（维度、坐标系都不同）。
    键里带 backend+model，换模型后旧条目自然不命中，而不是返回错向量——
    这正对应 roadmap 里「同一坐标系」那条原则。

设计边界：
    - 只缓存**成功的 query 向量**；请求失败不写缓存，避免把一次网络抖动固化下来；
    - 计算时不持锁（网络请求可能很慢），并发下同一 query 可能重复算一次，
      这是有意的取舍：宁可偶尔多一次请求，也不让检索排队等锁；
    - capacity=0 表示关闭缓存，行为与没有这层完全一致。
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Callable


class QueryVectorCache:
    """按 (模型指纹, query) 缓存的定容 LRU，带命中/未命中统计。"""

    def __init__(self, capacity: int = 256):
        if capacity < 0:
            raise ValueError(f"capacity 不能为负，收到 {capacity!r}")
        self._capacity = capacity
        self._data: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def enabled(self) -> bool:
        return self._capacity > 0

    @staticmethod
    def _key(model_key: str, text: str) -> tuple[str, str]:
        # 只做首尾空白归一：内部空白改变了文本，向量确实可能不同，不该合并。
        return (model_key, text.strip())

    def get_or_embed(self, model_key: str, text: str,
                     embed_fn: Callable[[str], list[float]]) -> tuple[list[float], bool]:
        """返回 (向量, 是否命中缓存)。未命中时调用 embed_fn 并写回。"""
        if not self.enabled:
            return list(embed_fn(text)), False

        key = self._key(model_key, text)
        with self._lock:
            cached = self._data.get(key)
            if cached is not None:
                self._data.move_to_end(key)
                self._hits += 1
                return list(cached), True
            self._misses += 1

        # 出锁计算：慢请求不阻塞其它查询（可能并发重复一次，可接受）。
        vec = embed_fn(text)

        with self._lock:
            self._data[key] = tuple(vec)
            self._data.move_to_end(key)
            while len(self._data) > self._capacity:
                self._data.popitem(last=False)
                self._evictions += 1
        return list(vec), False

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {
                "enabled": self.enabled,
                "capacity": self._capacity,
                "size": len(self._data),
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                # 命中率：0.0~1.0，供 Web 台/统计口径直接展示
                "hit_rate": round(self._hits / total, 4) if total else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._hits = self._misses = self._evictions = 0


# 进程内单例：多集合共用一份（键含模型指纹，跨集合复用同一 query 向量是安全的）。
_CACHE: QueryVectorCache | None = None


def query_cache(cfg) -> QueryVectorCache:
    """按配置容量懒创建进程级缓存。容量只认首次创建时的配置。"""
    global _CACHE
    if _CACHE is None:
        _CACHE = QueryVectorCache(getattr(cfg.query, "embed_cache_size", 256))
    return _CACHE


def reset_query_cache() -> None:
    """测试用：丢弃单例，让下一次按新配置重建。"""
    global _CACHE
    _CACHE = None
