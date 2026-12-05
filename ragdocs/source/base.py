"""单元的公共数据结构与 SourceAdapter 协议。

文件单元与目录单元在这里统一为 Unit：两者都指向一个实际要读取的文本文件，
差别只在 discover 怎么找到它。Chunk 沿用 loader.parser 的定义，使下游
index / retrieval / MCP 层不需要改动。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..loader.discovery import SkipReason
from ..loader.parser import Chunk


@dataclass(frozen=True)
class Unit:
    """一个待解析的单元。

    path: 相对 docs_root 的路径，作为 doc_id 与 manifest 主键。文件单元是
          文件路径，目录单元是同名 md 的路径。
    abs_path: 实际读取的绝对路径。
    kind: "file" 或 "dir"。
    """
    path: Path
    abs_path: Path
    kind: str


@dataclass(frozen=True)
class SourceDiscovery:
    """发现结果：单元与跳过原因分开，便于审计。"""
    units: tuple[Unit, ...]
    skipped: tuple[SkipReason, ...]


class SourceAdapter(Protocol):
    """从文档库发现单元并解析成 Chunk。"""
    def discover(self) -> SourceDiscovery: ...

    def parse(self, unit: Unit) -> list[Chunk]: ...
