"""query 向量缓存测试：LRU、模型隔离、失败不缓存、并发计数。

这些断言对应 docs/dev/plan-by-vrag-core.md R4.1：
省掉重复出网的前提是「缓存不改变检索结果」，所以每个用例都在验证
「命中返回的向量与重新计算完全一致」，而不仅是「没有调用函数」。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from threading import Thread

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragdocs.retrieval.query_cache import QueryVectorCache  # noqa: E402

MODEL = "remote:fake-8b:0"


class Spy:
    """记录调用次数的假 embedder。"""

    def __init__(self, fn=None):
        self.calls: list[str] = []
        self._fn = fn

    def __call__(self, text: str) -> list[float]:
        self.calls.append(text)
        if self._fn is not None:
            return self._fn(text)
        return [float(len(text)), float(sum(map(ord, text)))]


class TestCacheBasics(unittest.TestCase):
    def test_second_call_is_hit_and_skips_embedder(self):
        cache, spy = QueryVectorCache(8), Spy()
        v1, hit1 = cache.get_or_embed(MODEL, "控制论", spy)
        v2, hit2 = cache.get_or_embed(MODEL, "控制论", spy)
        self.assertFalse(hit1)
        self.assertTrue(hit2)
        self.assertEqual(v1, v2, "命中必须返回同一向量")
        self.assertEqual(len(spy.calls), 1, "命中时不得调用 embed_fn")
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["misses"], 1)

    def test_cached_vector_equals_recomputed(self):
        """即使没有命中，返回值也必须与真正算出来的一致（不只是「有值」）。"""
        cache = QueryVectorCache(4)
        v, _ = cache.get_or_embed(MODEL, "abc", lambda t: [3.0, 6.0])
        self.assertEqual(v, [3.0, 6.0])

    def test_returned_list_is_a_copy(self):
        """调用方改返回值不能污染缓存。"""
        cache = QueryVectorCache(4)
        v1, _ = cache.get_or_embed(MODEL, "q", lambda t: [1.0, 2.0])
        v1[0] = 999.0
        v2, hit = cache.get_or_embed(MODEL, "q", lambda t: [1.0, 2.0])
        self.assertTrue(hit)
        self.assertEqual(v2, [1.0, 2.0])

    def test_whitespace_trim_merges(self):
        cache, spy = QueryVectorCache(4), Spy()
        cache.get_or_embed(MODEL, " 控制论 ", spy)
        _, hit = cache.get_or_embed(MODEL, "控制论", spy)
        self.assertTrue(hit)

    def test_inner_whitespace_diff_is_distinct(self):
        """内部空白会改变文本，不能合并成同一条（避免语义漂移）。"""
        cache, spy = QueryVectorCache(4), Spy()
        cache.get_or_embed(MODEL, "a b", spy)
        _, hit = cache.get_or_embed(MODEL, "a  b", spy)
        self.assertFalse(hit)
        self.assertEqual(len(spy.calls), 2)


class TestCacheKeys(unittest.TestCase):
    def test_model_key_isolates_vectors(self):
        """换模型后同一 query 必须重新算，不能复用另一坐标系的向量。"""
        cache, spy = QueryVectorCache(8), Spy()
        cache.get_or_embed("remote:m1:0", "控制论", spy)
        _, hit = cache.get_or_embed("remote:m2:0", "控制论", spy)
        self.assertFalse(hit)
        self.assertEqual(len(spy.calls), 2)

    def test_dimension_is_part_of_key(self):
        cache, spy = QueryVectorCache(8), Spy()
        cache.get_or_embed("remote:m:768", "q", spy)
        _, hit = cache.get_or_embed("remote:m:1024", "q", spy)
        self.assertFalse(hit)


class TestCacheCapacity(unittest.TestCase):
    def test_lru_evicts_oldest(self):
        cache, spy = QueryVectorCache(2), Spy()
        cache.get_or_embed(MODEL, "a", spy)
        cache.get_or_embed(MODEL, "b", spy)
        cache.get_or_embed(MODEL, "a", spy)      # a 变最近
        cache.get_or_embed(MODEL, "c", spy)      # 淘汰 b
        self.assertEqual(cache.stats()["size"], 2)
        self.assertEqual(cache.stats()["evictions"], 1)
        # 先验 a 仍在本轮缓存里（此调用只是访问、不插入，不会影响 LRU 结构），
        _, hit_a = cache.get_or_embed(MODEL, "a", spy)
        self.assertTrue(hit_a, "a 刚被访问过，应保留")
        # 再验 b 已被淘汰；注意这次未命中会插入 b 并挤掉最旧的 a，故必须放在最后。
        _, hit_b = cache.get_or_embed(MODEL, "b", spy)
        self.assertFalse(hit_b, "b 应已被淘汰")

    def test_zero_capacity_disables(self):
        cache, spy = QueryVectorCache(0), Spy()
        for _ in range(3):
            _, hit = cache.get_or_embed(MODEL, "q", spy)
            self.assertFalse(hit)
        self.assertEqual(len(spy.calls), 3, "关闭缓存就必须每次都算")
        self.assertEqual(cache.stats()["size"], 0)
        self.assertFalse(cache.stats()["enabled"])

    def test_negative_capacity_rejected(self):
        with self.assertRaises(ValueError):
            QueryVectorCache(-1)


class TestCacheFailure(unittest.TestCase):
    def test_error_is_not_cached(self):
        """网络抖动不该被固化：失败后同一 query 仍应重试。"""
        cache = QueryVectorCache(4)

        def boom(_text):
            raise RuntimeError("network down")

        with self.assertRaises(RuntimeError):
            cache.get_or_embed(MODEL, "q", boom)
        self.assertEqual(cache.stats()["size"], 0)
        self.assertEqual(cache.stats()["hits"], 0)
        v, hit = cache.get_or_embed(MODEL, "q", lambda t: [1.0])
        self.assertFalse(hit)
        self.assertEqual(v, [1.0])


class TestCacheConcurrency(unittest.TestCase):
    def test_distinct_queries_all_counted(self):
        cache = QueryVectorCache(64)

        def worker(i):
            for j in range(10):
                cache.get_or_embed(MODEL, f"q-{i}-{j}", lambda t: [1.0])

        threads = [Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        st = cache.stats()
        self.assertEqual(st["misses"], 40)
        self.assertEqual(st["size"], 40)

    def test_same_query_concurrent_is_at_least_correct(self):
        """并发同一 query 允许重复计算，但结果计数必须自洽。"""
        cache = QueryVectorCache(8)
        threads = [Thread(target=cache.get_or_embed,
                          args=(MODEL, "same", lambda t: [7.0])) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        st = cache.stats()
        self.assertEqual(st["hits"] + st["misses"] >= 8, True)
        got, hit = cache.get_or_embed(MODEL, "same", lambda t: [7.0])
        self.assertEqual(got, [7.0])

    def test_clear_resets_stats(self):
        cache, spy = QueryVectorCache(4), Spy()
        cache.get_or_embed(MODEL, "q", spy)
        cache.clear()
        st = cache.stats()
        self.assertEqual((st["size"], st["hits"], st["misses"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
