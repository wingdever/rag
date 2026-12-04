"""rrf 配置解析与 settings.yaml 一致性测试。

重点：未知路名必须在**加载配置时**报错，而不是运行时静默回落到 1.0——
后者会让人以为「权重调了但没用」，是最难查的一类失效。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from ragdocs.config import (  # noqa: E402
    QueryCfg, _check_non_negative, _check_unit, _parse_rrf_weights,
)


class TestParseRrfWeights(unittest.TestCase):
    def test_none_gives_empty(self):
        self.assertEqual(_parse_rrf_weights(None), ())

    def test_valid_mapping(self):
        self.assertEqual(
            _parse_rrf_weights({"semantic": 1.0, "keyword": 0.3}),
            (("semantic", 1.0), ("keyword", 0.3)),
        )

    def test_key_is_normalized(self):
        self.assertEqual(_parse_rrf_weights({"Keyword": 0.5}), (("keyword", 0.5),))

    def test_zero_allowed(self):
        self.assertEqual(_parse_rrf_weights({"keyword": 0}), (("keyword", 0.0),))

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            _parse_rrf_weights({"dense": 1.0})

    def test_negative_and_nonfinite_rejected(self):
        for bad in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _parse_rrf_weights({"semantic": bad})

    def test_non_mapping_rejected(self):
        with self.assertRaises(ValueError):
            _parse_rrf_weights([1, 2])


class TestThresholdSplit(unittest.TestCase):
    """semantic_floor（融合前，0~1）与 min_score（融合后，0~0.03）两套尺度。"""

    def test_old_key_is_alias(self):
        q = QueryCfg(top_k=5, semantic_floor=0.3, min_score=0.01, system_prompt="")
        self.assertEqual(q.similarity_threshold, 0.3)

    def test_floor_must_be_unit_range(self):
        self.assertEqual(_check_unit(0.5, "x"), 0.5)
        for bad in (-0.1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _check_unit(bad, "x")

    def test_min_score_has_no_unit_cap(self):
        """融合分尺度可大于 1（多路累加），不能套余弦的 0~1 限制。"""
        self.assertEqual(_check_non_negative(0.033, "x"), 0.033)
        for bad in (-0.001, float("nan")):
            with self.assertRaises(ValueError):
                _check_non_negative(bad, "x")


class TestSettingsYaml(unittest.TestCase):
    """仓库里这份配置必须能被这套校验接受（防止改了 yaml 却跑不起来）。"""

    def setUp(self):
        self.q = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))["query"]

    def test_rrf_block_present(self):
        self.assertIn("rrf", self.q)
        self.assertEqual(self.q["rrf"]["k"], 60)

    def test_weights_valid_and_default_equal(self):
        w = dict(_parse_rrf_weights(self.q["rrf"]["weights"]))
        self.assertEqual(w, {"semantic": 1.0, "keyword": 1.0},
                         "缺省必须等权，否则会改变现有效果")

    def test_new_threshold_keys_present_and_valid(self):
        """yaml 必须给出拆开后的两个参数，而不是留着旧的 similarity_threshold。"""
        self.assertIn("semantic_floor", self.q)
        self.assertIn("min_score", self.q)
        self.assertNotIn("similarity_threshold", self.q,
                         "旧字段名已拆成 semantic_floor，配置里不应再出现")
        _check_unit(self.q["semantic_floor"], "query.semantic_floor")
        _check_non_negative(self.q["min_score"], "query.min_score")


if __name__ == "__main__":
    unittest.main()
