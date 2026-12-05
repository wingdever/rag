"""两类单元共用的解析与分块。

分块策略由内容类型决定，不由单元类型决定：Markdown 按 H2 / H3 章节切，
其余纯文本按字符窗口切。两类单元都产出 loader.parser 的 Chunk，chunk 文本
只含正文切片，元数据走 metadata 字段，不做头部注入。
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from ..config import Settings
from ..loader.parser import (
    Chunk,
    DocMeta,
    _normalize_raglinks,
    _parse_frontmatter,
    _split_long,
)
from .base import Unit

_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.M)
_MARKDOWN_EXT = frozenset({".md", ".markdown"})


def _read_text(path: Path) -> str | None:
    """尽量读、不崩。编码异常与 IO 失败视为无正文。"""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="gbk")
        except (UnicodeDecodeError, OSError):
            return None
    except OSError:
        return None


def _window_size(cfg: Settings) -> int:
    """与 _split_long 同一口径：chunk_size 个 token 近似为 4 倍字符数。"""
    return max(64, cfg.chunking.chunk_size * 4)


def _split_by_window(text: str, cfg: Settings) -> list[str]:
    """短文档整篇成块；长文档按字符窗口切。"""
    if len(text) <= cfg.chunking.short_doc_threshold:
        return [text] if text.strip() else []
    return _split_long(text, cfg)


def _split_markdown(text: str, cfg: Settings) -> list[str]:
    """按 H2 / H3 标题切章节；无标题时退回字符窗口。"""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return _split_by_window(text, cfg)

    pieces: list[str] = []
    preamble = text[:matches[0].start()].strip()
    if preamble:
        pieces.append(preamble)

    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section = text[match.start():end].strip()
        if not section:
            continue
        if len(section) <= _window_size(cfg):
            pieces.append(section)
            continue
        # 章节超长时只在章节内二次切，不跨章节；标题留在每一片上
        heading = match.group(0).strip()
        rest = section[len(match.group(0)):].strip()
        for piece in _split_long(rest, cfg):
            pieces.append(f"{heading}\n{piece}")
    return pieces


def split_text(text: str, cfg: Settings, *, markdown: bool) -> list[str]:
    """把正文切成若干片段。调用方给定的 text 已去掉 frontmatter 与双链符号。"""
    if markdown:
        return _split_markdown(text, cfg)
    return _split_by_window(text, cfg)


def topic_for_path(path: Path, cfg: Settings, fm: dict[str, Any] | None = None) -> str:
    """计算 topic：文件单元取所在目录名；目录单元取上层知识点同名 md 的 name。

    目录单元没有上层知识点（父目录无同名 md）时取自身 name，name 缺失再
    回退到目录名。fm 为已解析好的自身 frontmatter，调用方若有可传入避免重读。
    """
    if cfg.unit_type == "file":
        parent = path.parent
        return parent.name if str(parent) not in (".", "") else "(root)"

    parent_dir = path.parent.parent
    parent_md = parent_dir / f"{parent_dir.name}.md"
    if parent_md.is_file() and parent_md != path:
        raw = _read_text(parent_md)
        if raw:
            parent_fm, _ = _parse_frontmatter(raw)
            name = parent_fm.get("name")
            if name:
                return str(name)
    if fm is None:
        raw = _read_text(path)
        fm = _parse_frontmatter(raw)[0] if raw else {}
    return str(fm.get("name") or path.parent.name)


def parse_unit(unit: Unit, cfg: Settings, *, title_key: str = "title") -> list[Chunk]:
    """读一个单元，产出 Chunk。title_key 由单元类型决定：文件用 title，目录用 name。"""
    raw = _read_text(unit.abs_path)
    if raw is None:
        return []
    fm, body = _parse_frontmatter(raw)
    body = _normalize_raglinks(body).strip()
    if not body:
        return []

    rel = str(unit.path)
    try:
        ino = unit.abs_path.stat().st_ino
    except OSError:
        ino = 0

    meta = DocMeta(
        path=rel,
        abs_path=str(unit.abs_path),
        title=str(fm.get(title_key) or unit.path.stem),
        status="",
        updated="",
        topic=topic_for_path(unit.abs_path, cfg, fm),
        ext=unit.path.suffix.lower(),
        frontmatter={},
        ino=ino,
    )
    doc_id = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]
    pieces = split_text(body, cfg, markdown=unit.path.suffix.lower() in _MARKDOWN_EXT)
    return [
        Chunk(
            doc_id=doc_id,
            chunk_id=f"{doc_id}:{i}",
            text=piece,
            meta=meta,
            ordinal=i,
        )
        for i, piece in enumerate(pieces)
    ]
