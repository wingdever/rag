"""加权 RRF 的解析解测试（纯 stdlib，不依赖 llama-index / 网络）。

对应 docs/dev/plan-by-vrag-core.md 的 R0 + R1：先用解析式证明融合公式与
边界行为正确，再拿去调权重。参照 vrag-core P0.3 的做法——RRF 的每条断言
都应能与手算公式对齐，而不是「跑起来没报错」。

运行：python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragdocs.retrieval.base import Candidate      # noqa: E402
from ragdocs.retrieval.rrf import (  # noqa: E402
    KNOWN_SOURCES, apply_min_score, rrf_fuse,
)

K = 60


def cand(chunk_id: str, source: str, score: float = 1.0) -> Candidate:
    return Candidate(chunk_id=chunk_id, score=score, source=source)


def contrib(rank: int, weight: float = 1.0) -> float:
    """手算的一路贡献。"""
    return weight / (K + rank)


class TestRrfBasics(unittest.TestCase):
    def test_two_runs_same_doc_accumulates(self):
        """同一 chunk 被两路各排第 1：分数 = 1/61 + 1/61。"""
        fused = rrf_fuse([[cand("a", "semantic")], [cand("a", "keyword")]], k=K)
        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0].score, 2 * contrib(1), places=12)
        self.assertEqual(fused[0].sources, ("semantic", "keyword"))
        self.assertEqual(set(fused[0].raw_scores), {"semantic", "keyword"})

    def test_rank_contribution_matches_formula(self):
        """第 n 名的贡献必须等于 1/(k+n)，逐条对照。"""
        run = [cand(f"d{i}", "semantic") for i in range(5)]
        fused = rrf_fuse([run], k=K)
        for item, i in zip(fused, range(5)):
            self.assertAlmostEqual(item.score, contrib(i + 1), places=12)

    def test_order_is_by_score_then_id(self):
        """先按融合分降序，同分按 chunk_id 升序（结果可复现）。"""
        # 两路各排第 1 的不同 chunk：融合分相同，只能靠 chunk_id 定序。
        fused = rrf_fuse([[cand("b", "semantic")], [cand("a", "keyword")]], k=K)
        self.assertEqual([h.chunk_id for h in fused], ["a", "b"])

    def test_higher_rank_wins_within_route(self):
        """同一路内名次靠前者融合分更高。"""
        fused = rrf_fuse([[cand("b", "semantic"), cand("a", "semantic")]], k=K)
        self.assertEqual([h.chunk_id for h in fused], ["b", "a"])

    def test_k_is_configurable(self):
        fused = rrf_fuse([[cand("a", "semantic")]], k=10)
        self.assertAlmostEqual(fused[0].score, 1 / 11, places=12)


class TestRrfWeights(unittest.TestCase):
    def test_none_and_empty_are_identity(self):
        """weights=None 与 {} 必须与加权前完全一致（向后兼容的硬要求）。"""
        runs = [[cand("a", "semantic"), cand("b", "semantic")],
                [cand("b", "keyword"), cand("c", "keyword")]]
        base = rrf_fuse(runs, k=K)
        for w in (None, {}):
            got = rrf_fuse(runs, k=K, weights=w)
            self.assertEqual([(h.chunk_id, round(h.score, 15)) for h in got],
                             [(h.chunk_id, round(h.score, 15)) for h in base])

    def test_weighted_contribution(self):
        """keyword 权重 0.3：同一 chunk 两路第 1 = 1/61 + 0.3/61。"""
        fused = rrf_fuse(
            [[cand("a", "semantic")], [cand("a", "keyword")]],
            k=K, weights={"semantic": 1.0, "keyword": 0.3},
        )
        self.assertAlmostEqual(fused[0].score, contrib(1, 1.0) + contrib(1, 0.3), places=12)

    def test_explicit_all_ones_equals_none(self):
        """显式写全 1.0 与不传权重等价（配置缺省即此值，须与旧行为一致）。"""
        runs = [[cand("a", "semantic"), cand("b", "semantic")],
                [cand("b", "keyword"), cand("c", "keyword")]]
        base = rrf_fuse(runs, k=K)
        got = rrf_fuse(runs, k=K, weights={"semantic": 1.0, "keyword": 1.0})
        self.assertEqual([(h.chunk_id, round(h.score, 15)) for h in got],
                         [(h.chunk_id, round(h.score, 15)) for h in base])

    def test_weak_route_no_longer_dilutes(self):
        """弱路被压权后，强路第 1 应高于弱路第 1 与两者等权时的均值。"""
        runs = [[cand("strong", "semantic")], [cand("weak", "keyword")]]
        equal = rrf_fuse(runs, k=K)
        weighted = rrf_fuse(runs, k=K, weights={"semantic": 1.0, "keyword": 0.3})
        self.assertAlmostEqual(equal[0].score, equal[1].score, places=12)
        self.assertEqual(weighted[0].chunk_id, "strong")
        self.assertAlmostEqual(weighted[0].score, contrib(1), places=12)
        self.assertAlmostEqual(weighted[1].score, contrib(1, 0.3), places=12)

    def test_zero_weight_disables_route(self):
        """权重 0 = 关闭该路：该路独有候选不出现，分数等于纯语义。"""
        runs = [[cand("s1", "semantic")], [cand("k1", "keyword")]]
        fused = rrf_fuse(runs, k=K, weights={"semantic": 1.0, "keyword": 0.0})
        self.assertEqual([h.chunk_id for h in fused], ["s1"])
        self.assertAlmostEqual(fused[0].score, contrib(1), places=12)

    def test_zero_weight_still_annotates_existing_hit(self):
        """关闭的路若命中同一 chunk，仍补记来源与原始分（便于诊断排名）。"""
        fused = rrf_fuse(
            [[cand("a", "semantic")], [cand("a", "keyword", score=0.9)]],
            k=K, weights={"keyword": 0.0},
        )
        self.assertEqual(fused[0].sources, ("semantic", "keyword"))
        self.assertEqual(fused[0].raw_scores["keyword"], 0.9)
        self.assertAlmostEqual(fused[0].score, contrib(1), places=12)


class TestRrfRanks(unittest.TestCase):
    """分路名次：诊断「这条是谁捞上来的、各排第几」的唯一依据。"""

    def test_rank_equals_position_starting_at_1(self):
        run = [cand(f"d{i}", "semantic") for i in range(4)]
        fused = rrf_fuse([run], k=K)
        self.assertEqual([h.ranks["semantic"] for h in fused], [1, 2, 3, 4])

    def test_both_routes_record_own_rank(self):
        fused = rrf_fuse(
            [[cand("a", "semantic"), cand("a", "semantic"), cand("b", "semantic")],
             [cand("a", "keyword")]],
            k=K,
        )
        by_id = {h.chunk_id: h for h in fused}
        self.assertEqual(by_id["a"].ranks, {"semantic": 2, "keyword": 1})  # 同路重复取后者
        self.assertEqual(by_id["b"].ranks, {"semantic": 3})

    def test_single_route_hit_has_only_that_route(self):
        fused = rrf_fuse([[cand("s", "semantic")], [cand("k", "keyword")]], k=K)
        by_id = {h.chunk_id: h for h in fused}
        self.assertEqual(by_id["s"].ranks, {"semantic": 1})
        self.assertEqual(by_id["k"].ranks, {"keyword": 1})

    def test_ranks_keys_match_raw_scores(self):
        fused = rrf_fuse([[cand("a", "semantic")], [cand("a", "keyword")]], k=K)
        self.assertEqual(set(fused[0].ranks), set(fused[0].raw_scores))

    def test_disabled_route_still_records_rank(self):
        """权重 0 的路不贡献分，但仍要能看到它在自己那路排第几。"""
        fused = rrf_fuse(
            [[cand("a", "semantic")], [cand("a", "keyword"), cand("x", "keyword")]],
            k=K, weights={"keyword": 0.0},
        )
        only = [h for h in fused if h.chunk_id == "a"][0]
        self.assertEqual(only.ranks, {"semantic": 1, "keyword": 1})
        self.assertNotIn("x", [h.chunk_id for h in fused])


class TestMinScore(unittest.TestCase):
    """融合后下限：只砍输出条数，不改排序、不动参与融合的候选。"""

    RUNS = [[cand("a", "semantic"), cand("b", "semantic"), cand("c", "semantic")],
            [cand("b", "keyword")]]

    def fused(self):
        return rrf_fuse(self.RUNS, k=K)

    def test_zero_disables_filter(self):
        kept, dropped = apply_min_score(self.fused(), 0.0)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(kept), len(self.fused()))

    def test_threshold_keeps_equal_and_above(self):
        """>= 判定：恰好等于阈值的那条要保留（避免边界上少一条的错觉）。"""
        kept, _ = apply_min_score(self.fused(), contrib(1))
        self.assertIn("a", [h.chunk_id for h in kept])
        self.assertAlmostEqual(kept[-1].score, contrib(1), places=12)

    def test_above_all_drops_everything(self):
        fused = self.fused()
        kept, dropped = apply_min_score(fused, 10.0)
        self.assertEqual(kept, [])
        self.assertEqual(dropped, len(fused))

    def test_order_preserved(self):
        fused = self.fused()
        kept, _ = apply_min_score(fused, 0.0)
        self.assertEqual([h.chunk_id for h in kept], [h.chunk_id for h in fused])

    def test_invalid_rejected(self):
        for bad in (-0.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_min_score([], bad)

    def test_does_not_change_fused_scores(self):
        fused = self.fused()
        kept, _ = apply_min_score(fused, contrib(2))
        for k_hit in kept:
            self.assertAlmostEqual(k_hit.score, next(
                f.score for f in fused if f.chunk_id == k_hit.chunk_id), places=15)


class TestRrfValidation(unittest.TestCase):
    def test_unknown_source_rejected(self):
        with self.assertRaises(ValueError):
            rrf_fuse([], k=K, weights={"bm25": 1.0})

    def test_negative_and_nonfinite_rejected(self):
        for bad in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rrf_fuse([], k=K, weights={"semantic": bad})

    def test_nonpositive_k_rejected(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                rrf_fuse([], k=bad)

    def test_empty_runs(self):
        self.assertEqual(rrf_fuse([], k=K), [])
        self.assertEqual(rrf_fuse([[], []], k=K), [])

    def test_known_sources_constant(self):
        self.assertEqual(set(KNOWN_SOURCES), {"semantic", "keyword"})


if __name__ == "__main__":
    unittest.main()
