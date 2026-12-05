#!/usr/bin/env python3
"""命令行检索/问答，用于不挂 agent 时直接验证效果。

用法：
    .venv/bin/python scripts/query.py search "transformer 的注意力机制"
    .venv/bin/python scripts/query.py ask "我的笔记里怎么理解控制论？"
    .venv/bin/python scripts/query.py stats
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragdocs.config import load_settings
from ragdocs.core.index import RagIndex


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("-k", "--top-k", type=int, default=5)
    s.add_argument("-t", "--threshold", type=float, default=None,
                   help="已弃用，等价于 --semantic-floor")
    s.add_argument("--semantic-floor", type=float, default=None,
                   help="融合前语义余弦下限 0~1（会削语义候选、改变双路结构）")
    s.add_argument("--min-score", type=float, default=None,
                   help="融合后融合分下限（只减少返回条数，0~0.03 量级）")
    # 加权 RRF 的对照入口：缺省走 config/settings.yaml 的 query.rrf.weights。
    # 只传一侧时，另一侧沿用配置值（1.0）。
    s.add_argument("--keyword-weight", type=float, default=None,
                   help="覆盖关键词路融合权重（对照实验用）")
    s.add_argument("--semantic-weight", type=float, default=None,
                   help="覆盖语义路融合权重（对照实验用）")
    s.add_argument("--topic", default=None, help="按知识点过滤（等值匹配 topic）")
    s.add_argument("--path", default=None, help="按路径过滤（子串匹配 path）")

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("-k", "--top-k", type=int, default=5)
    a.add_argument("--topic", default=None, help="按知识点过滤（等值匹配 topic）")
    a.add_argument("--path", default=None, help="按路径过滤（子串匹配 path）")

    sub.add_parser("stats")

    args = ap.parse_args()
    rag = RagIndex(load_settings())

    if args.cmd == "stats":
        import json
        print(json.dumps(rag.stats(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "search":
        weights = None
        if args.keyword_weight is not None or args.semantic_weight is not None:
            weights = {
                "semantic": 1.0 if args.semantic_weight is None else args.semantic_weight,
                "keyword": 1.0 if args.keyword_weight is None else args.keyword_weight,
            }
        found = rag.search_detailed(
            args.query, top_k=args.top_k, threshold=args.threshold, weights=weights,
            semantic_floor=args.semantic_floor, min_score=args.min_score,
            topic=args.topic, path=args.path,
        )
        hits = found.hits
        rc = found.route_counts
        flag = " | 语义侧降级(仅关键词)" if found.degraded else ""
        print(f"参与融合: semantic={rc.get('semantic', 0)} keyword={rc.get('keyword', 0)}"
              f" | min_score 丢弃 {found.dropped} 条 | 返回 {len(hits)} 条"
              f" | query向量:{found.embed_cache}{flag}", flush=True)
        if not hits:
            print("知识库中未找到相关内容。")
            return 0
        for i, h in enumerate(hits, 1):
            score = f"{h.score:.4f}" if h.score is not None else "-"
            via = "+".join(
                f"{s}#{h.raw_ranks.get(s, '?')}" for s in h.sources
            ) or "-"
            print(f"\n[{i}] {h.path}  ({h.topic}, score={score}, 分路={via})")
            print("-" * 60)
            print(h.text[:600])
        return 0

    if args.cmd == "ask":
        answer, hits = rag.ask(args.question, top_k=args.top_k,
                               topic=args.topic, path=args.path)
        print(answer)
        print("\n引用:")
        for h in hits:
            print(f"  - {h.path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
