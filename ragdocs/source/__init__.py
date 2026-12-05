"""单元接入层：文件单元与目录单元共用 Chunk 产出。

索引、检索与 MCP 层只消费 Chunk，不区分单元类型。
"""
from __future__ import annotations

from ..config import Settings
from .base import SourceAdapter, SourceDiscovery, Unit
from .dir_source import DirSource
from .file_source import FileSource

__all__ = [
    "SourceAdapter",
    "SourceDiscovery",
    "Unit",
    "FileSource",
    "DirSource",
    "make_source",
]


def make_source(cfg: Settings, unit_type: str = "file") -> SourceAdapter:
    """按 unit_type 选适配器；未知类型直接报错，不静默回落到文件单元。"""
    if unit_type == "file":
        return FileSource(cfg)
    if unit_type == "dir":
        return DirSource(cfg)
    raise ValueError(f"未知 unit_type: {unit_type!r}，可选 file / dir")
