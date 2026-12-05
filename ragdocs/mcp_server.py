"""MCP Server：把 RAG 能力暴露成 agent 可调用的工具。

协议说明（学习资料会展开）：
  MCP (Model Context Protocol) 是 agent 调外部工具的事实标准。
  stdio 传输下，agent 把本脚本当子进程拉起，双方通过 stdin/stdout 交换
  JSON-RPC 消息。好处：不用开端口、不用管鉴权、随 agent 生命周期启停。

关于 SDK 版本：本机装到的是 mcp 2.3.0。2.x 把 1.x 的 FastMCP 改名为
MCPServer，并推荐用 `@server.tool()` 直接装饰普通函数——工具名、描述、
输入 schema 全部从函数名 / docstring / 类型注解自动生成，比 1.x 手写
`list_tools` + `call_tool` 两个大分派函数干净得多。本项目按 2.x 写。

⚠️ stdio 传输的头号坑：stdout 是 JSON-RPC 专用通道，往 stdout 打任何
调试信息都会破坏协议。所有日志必须走 stderr（见 _log）。

暴露 5 个工具：
    list_collections  列出可用文档集及各自的文档根/索引位置
    search_docs       纯检索，返回带出处的片段（省 LLM token，最常用）
    ask_docs          检索 + 本地 LLM 生成答案，附引用来源
    reindex_docs      增量重建索引
    rag_stats         索引规模 / 模型 / 主题分布 / 隐私开关状态

四个检索类工具都接受 collection 参数，默认 default；用 dataclasses.replace
为不同文档集派生 Settings，只换 docs_root / data_dir，RagIndex 本体不改。
"""
from __future__ import annotations

import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from .config import load_settings, resolve_collection
from .core.index import RagIndex


def _log(msg: str) -> None:
    """只写 stderr。stdout 属于 MCP 协议，不能碰。"""
    print(f"[ragdocs] {msg}", file=sys.stderr, flush=True)


def _hit_dict(h) -> dict[str, Any]:
    return {
        "path": h.path,
        "title": h.title,
        "topic": h.topic,
        "score": round(h.score, 4) if h.score is not None else None,
        "text": h.text,
        "sources": list(h.sources),
        "raw_scores": {k: round(v, 4) for k, v in h.raw_scores.items()},
        # 各路名次（1 起）：判断这条是语义还是词法捞上来的，以及各自排名。
        "raw_ranks": {k: int(v) for k, v in h.raw_ranks.items()},
    }


def create_server() -> MCPServer:
    cfg = load_settings()
    # 每个文档集一份 RagIndex，懒加载：不同 collection 绑定不同 docs_root / data_dir。
    # default 沿用顶层路径，等于改造前的单库，已有索引无需迁移。
    indexes: dict[str, RagIndex] = {}

    def rag_for(collection: str) -> RagIndex:
        if collection not in indexes:
            indexes[collection] = RagIndex(resolve_collection(cfg, collection))
        return indexes[collection]

    server = MCPServer(
        "ragdocs",
        instructions="多文档集检索工具集。默认 collection=default（~/Documents 笔记）；"
                     "先调用 list_collections 查看可用集合，再传 collection 参数检索。",
    )

    @server.tool()
    def list_collections() -> dict:
        """列出可用文档集及其文档根目录、索引位置与说明。

        检索前先调这个确认 collection 名；不传 collection 参数时一律用 default。
        """
        return {
            "collections": [
                {
                    "name": name,
                    "docs_root": str(
                        col.docs_root if col.docs_root is not None else cfg.docs_root
                    ),
                    "data_dir": str(
                        col.data_dir if col.data_dir is not None else cfg.data_dir
                    ),
                    "description": col.description,
                }
                for name, col in sorted(cfg.collections.items())
            ],
            "default": "default",
        }

    @server.tool()
    def search_docs(query: str, top_k: int = 5, threshold: float | None = None,
                    collection: str = "default",
                    rrf_weights: dict[str, float] | None = None,
                    semantic_floor: float | None = None,
                    min_score: float | None = None,
                    topic: str | None = None,
                    path: str | None = None) -> dict:
        """在指定文档集里做混合检索，返回最相关原文片段及文件路径。

        语义向量与关键词 BM25 各召回一批，用加权 RRF 融合；只检索、不调用 LLM。
        每条结果带 sources（命中路）、raw_scores（各路原始分）与 raw_ranks（各路名次）；
        degraded=true 表示语义侧异常失败，本次只有关键词结果。

        两个下限别混用：
        - semantic_floor（0~1）：融合前，语义候选的余弦下限，会改变双路权重结构；
          超过召回最高分时语义路为 0，此时 route_counts.semantic=0 可直接看出；
        - min_score（0~0.03 量级）：融合后，最终融合分下限，只减少返回条数。
        route_counts 给出两路实际参与融合的条数，dropped 是被 min_score 砍掉的条数。

        Args:
            query: 检索问题或关键词
            top_k: 返回片段数，默认 5
            threshold: 已弃用，等价于 semantic_floor，仅兼容旧调用
            collection: 文档集名，默认 default；不知道有哪些时先调 list_collections
            rrf_weights: 可选覆盖配置的融合权重，如 {"semantic":1.0,"keyword":0.3}
            semantic_floor: 融合前语义余弦下限 0~1，缺省用配置
            min_score: 融合后融合分下限，缺省用配置（默认 0 = 不过滤）
            topic: 可选，按知识点过滤（等值匹配 metadata.topic）
            path: 可选，按路径过滤（子串匹配 metadata.path，如 "career/agent-jobs"）
        """
        found = rag_for(collection).search_detailed(
            query, top_k=top_k, threshold=threshold, weights=rrf_weights,
            semantic_floor=semantic_floor, min_score=min_score,
            topic=topic, path=path,
        )
        return {
            "count": len(found.hits),
            "hits": [_hit_dict(h) for h in found.hits],
            "degraded": found.degraded,
            "dropped_by_min_score": found.dropped,
            "route_counts": found.route_counts,
            "embedding_cache": found.embed_cache,
        }

    @server.tool()
    def ask_docs(question: str, top_k: int = 5, collection: str = "default",
                 topic: str | None = None, path: str | None = None) -> dict:
        """基于指定文档集问答：先检索片段，再让本地 LLM 依据片段生成简体中文回答。

        需要综合多篇笔记时用这个；只要原文请用 search_docs。
        返回 answer 与 sources（引用文件路径列表），便于溯源。

        Args:
            question: 问题
            top_k: 返回片段数，默认 5
            collection: 文档集名，默认 default
            topic: 可选，按知识点过滤（等值匹配 metadata.topic）
            path: 可选，按路径过滤（子串匹配 metadata.path）
        """
        answer, hits, degraded = rag_for(collection).ask_detailed(
            question, top_k=top_k, topic=topic, path=path
        )
        return {
            "answer": answer,
            "sources": [
                {"path": h.path, "title": h.title,
                 "score": round(h.score, 4) if h.score is not None else None,
                 "sources": list(h.sources)}
                for h in hits
            ],
            "degraded": degraded,
        }

    @server.tool()
    def reindex_docs(collection: str = "default") -> dict:
        """增量重建指定文档集的向量索引，只处理新增/修改/删除的文件，未改动文件跳过。

        刚写入或修改过文档后调用。返回本次构建统计。

        Args:
            collection: 文档集名，默认 default
        """
        _log(f"开始增量重建索引（collection={collection}）…")
        return rag_for(collection).build().__dict__

    @server.tool()
    def rag_stats(collection: str = "default") -> dict:
        """查看指定文档集的索引状态：文件数、chunk 数、按主题分布、模型名、隐私开关。

        Args:
            collection: 文档集名，默认 default
        """
        return rag_for(collection).stats()

    return server


def main() -> None:
    _log("MCP server 启动（stdio）")
    create_server().run(transport="stdio")


if __name__ == "__main__":
    main()
