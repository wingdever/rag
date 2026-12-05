"""文件单元：docs_root 下一个符合白名单的文件。"""
from __future__ import annotations

from ..config import Settings
from ..loader.discovery import discover
from ..loader.parser import Chunk
from .base import SourceDiscovery, Unit
from .chunking import parse_unit


class FileSource:
    """发现与过滤直接复用 loader.discovery，解析走统一分块器。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def discover(self) -> SourceDiscovery:
        disc = discover(self.cfg)
        units = tuple(
            Unit(path=p.relative_to(self.cfg.docs_root), abs_path=p, kind="file")
            for p in disc.files
        )
        return SourceDiscovery(units=units, skipped=disc.skipped)

    def parse(self, unit: Unit) -> list[Chunk]:
        return parse_unit(unit, self.cfg, title_key="title")
