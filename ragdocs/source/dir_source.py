"""目录单元：含同名 md 的目录，一个目录即一个知识点。

正文只取同名 md；目录内其他文件与子目录不进入该单元。过滤规则与文件单元
一致（扩展名白名单、目录黑名单、大小上限、隐私），作用在同名 md 上。
"""
from __future__ import annotations

from ..config import Settings
from ..loader.discovery import SkipReason, _matches_privacy
from ..loader.parser import Chunk
from .base import SourceDiscovery, Unit
from .chunking import parse_unit


class DirSource:
    """遍历 docs_root，收集含同名 md 的目录。"""

    def __init__(self, cfg: Settings):
        self.cfg = cfg

    def discover(self) -> SourceDiscovery:
        root = self.cfg.docs_root
        if not root.is_dir():
            raise FileNotFoundError(f"文档库根目录不存在: {root}")

        units: list[Unit] = []
        skipped: list[SkipReason] = []
        for dirpath, dirnames, _ in root.walk():
            dirnames[:] = [d for d in dirnames if d not in self.cfg.ingest.exclude_dirs]
            md = dirpath / f"{dirpath.name}.md"
            if not md.is_file():
                continue

            rel = str(md.relative_to(root))
            try:
                size = md.stat().st_size
            except OSError as e:
                skipped.append(SkipReason(md, f"stat 失败: {e}"))
                continue
            if size > self.cfg.ingest.max_file_bytes:
                skipped.append(SkipReason(md, f"超过大小上限 {size}B > {self.cfg.ingest.max_file_bytes}B"))
                continue
            if size == 0:
                skipped.append(SkipReason(md, "空文件"))
                continue
            if self.cfg.privacy.exclude_enabled and _matches_privacy(
                rel, self.cfg.privacy.exclude_path_patterns
            ):
                skipped.append(SkipReason(md, "隐私规则排除"))
                continue

            units.append(Unit(path=md.relative_to(root), abs_path=md, kind="dir"))

        units.sort(key=lambda u: u.path)
        return SourceDiscovery(units=tuple(units), skipped=tuple(skipped))

    def parse(self, unit: Unit) -> list[Chunk]:
        return parse_unit(unit, self.cfg, title_key="name")
