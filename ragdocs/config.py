"""配置加载：把 settings.yaml 读成不可变的 Settings 对象。

设计理由：RAG 系统里有大量可调参数（分块大小、top_k、模型名……），
散落在代码里会变成「改一个值要翻五个文件」。集中到 YAML 后，
调参不需要改代码，也便于把「决策」和「实现」分离——这正是本项目的
学习重点之一。
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "settings.yaml"


@dataclass(frozen=True)
class OllamaCfg:
    base_url: str
    embed_model: str
    llm_model: str
    request_timeout: float
    restart_cmd: str


@dataclass(frozen=True)
class EmbeddingCfg:
    backend: str          # "ollama" | "local" | "llamacpp"
    local_model: str     # local 后端用的 sentence-transformers 模型名


@dataclass(frozen=True)
class RemoteEmbedCfg:
    """远程 embedding 服务（OpenAI 兼容 /v1/embeddings 协议）。

    用于本机无可用 GPU、CPU 推理过慢的场景：把 embedding 外包给云端
    MaaS（如讯飞 MaaS 的 Qwen3-Embedding-8B）。注意：文本会出网，
    且远程模型维度（如 768）与本地 bge-m3（1024）不同，切换后需删
    data/ 全量重建索引。api_key 属敏感凭证，勿提交到版本库。
    """
    base_url: str        # 含 /embeddings 的完整地址
    api_key: str
    model: str
    timeout: float = 60.0
    dims: int = 0        # 0 = 不声明，由服务端默认（如 768）
    batch_size: int = 8  # 单次请求的文本条数；云端服务宜小，避免单请求过大超时


@dataclass(frozen=True)
class LlamaCppEmbedCfg:
    """llama.cpp（GGUF）embedding 后端配置。

    与 Ollama/sentence-transformers 不同，llama.cpp 直接读本地 GGUF 文件、
    进程内推理，无服务依赖。模型需自行准备（Ollama 的模型不是裸 GGUF，
    不能复用；需从 HuggingFace 下载如 CompendiumLabs/bge-m3-gguf）。
    """
    model_path: str      # GGUF 文件路径（支持 ~/ 展开）
    n_ctx: int = 8192    # 上下文窗口；bge-m3 支持 8k
    n_threads: int = 0   # 0 = 自动（llama.cpp 按 CPU 核数）
    n_gpu_layers: int = 0  # 0 = 纯 CPU；有 GPU 可设 -1 全卸载
    batch_size: int = 32


@dataclass(frozen=True)
class ChunkCfg:
    chunk_size: int
    chunk_overlap: int
    short_doc_threshold: int


@dataclass(frozen=True)
class IngestCfg:
    include_ext: frozenset[str]
    exclude_dirs: frozenset[str]
    max_file_bytes: int


@dataclass(frozen=True)
class QueryCfg:
    top_k: int
    # 融合前：语义路候选的余弦下限（0~1）。只影响「谁参与融合」，会改变双路权重结构。
    semantic_floor: float
    # 融合后：最终融合分的下限（0~0.03 量级）。只影响「返回几条」，不改相对顺序。
    min_score: float
    system_prompt: str
    # RRF 融合参数。加权缺省 1:1，与加权前的行为逐位一致；
    # 用 tuple 而非 dict 是为了让 frozen Settings 仍可哈希。
    rrf_k: int = 60
    rrf_weights: tuple[tuple[str, float], ...] = ()
    # query 向量 LRU 容量；0 关闭缓存（每次查询都重新出网）。
    embed_cache_size: int = 256

    @property
    def similarity_threshold(self) -> float:
        """兼容旧字段名（yaml 里曾叫 similarity_threshold）：等同 semantic_floor。"""
        return self.semantic_floor


_KNOWN_RRF_SOURCES = ("semantic", "keyword")


def _check_non_negative(raw: Any, name: str) -> float:
    """配置里的分数下限必须有限非负，避免负数被当成「关闭过滤」的隐式约定。"""
    v = float(raw)
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} 必须是有限非负数，收到 {raw!r}")
    return v


def _check_count(raw: Any, name: str) -> int:
    """条数类参数：非负整数，0 表示关闭该功能。"""
    v = int(raw)
    if v < 0:
        raise ValueError(f"{name} 需为非负整数，收到 {raw!r}")
    return v


def _check_unit(raw: Any, name: str) -> float:
    """余弦尺度参数必须落在 0~1。"""
    v = _check_non_negative(raw, name)
    if v > 1:
        raise ValueError(f"{name} 是余弦相似度下限，须在 0~1，收到 {raw!r}")
    return v


def _parse_rrf_weights(raw: Any) -> tuple[tuple[str, float], ...]:
    """把 settings.yaml 的 rrf.weights 解析成可哈希的元组，并尽早校验。

    在配置加载期就拒绝未知路名与非法数值，避免「写了权重但拼错 key，
    运行时静默回落到 1.0」这种最难查的失效。
    """
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raise ValueError(f"query.rrf.weights 必须是映射，收到 {type(raw).__name__}")
    out: list[tuple[str, float]] = []
    for name, val in raw.items():
        key = str(name).strip().lower()
        if key not in _KNOWN_RRF_SOURCES:
            raise ValueError(
                f"query.rrf.weights 含未知召回路 {name!r}，可选 {_KNOWN_RRF_SOURCES}"
            )
        w = float(val)
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"query.rrf.weights[{name}] 必须是有限非负数，收到 {val!r}")
        out.append((key, w))
    return tuple(out)


@dataclass(frozen=True)
class PrivacyCfg:
    exclude_enabled: bool
    exclude_path_patterns: tuple[str, ...]
    mode: str


@dataclass(frozen=True)
class CollectionCfg:
    """一个文档集：覆盖文档根目录、索引落盘位置与单元类型。

    docs_root / data_dir 为 None 时沿用顶层 Settings 的值，于是「default」
    collection 天然等于改造前的单库行为，老索引路径不必迁移。unit_type
    取 file（一个文件一个单元）或 dir（含同名 md 的目录一个单元）。
    """
    name: str
    docs_root: Path | None = None
    data_dir: Path | None = None
    description: str = ""
    unit_type: str = "file"


@dataclass(frozen=True)
class Settings:
    docs_root: Path
    data_dir: Path
    ollama: OllamaCfg
    embedding: EmbeddingCfg
    llamacpp_embed: LlamaCppEmbedCfg
    remote_embed: RemoteEmbedCfg
    chunking: ChunkCfg
    ingest: IngestCfg
    query: QueryCfg
    privacy: PrivacyCfg
    collections: dict[str, CollectionCfg] = field(default_factory=dict)
    unit_type: str = "file"

    # 派生路径
    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def manifest_path(self) -> Path:
        return self.data_dir / "manifest.json"

    @property
    def skipped_path(self) -> Path:
        return self.data_dir / "skipped_files.txt"


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key) or {}
    if not isinstance(val, dict):
        raise ValueError(f"配置项 {key} 应为映射，实际为 {type(val).__name__}")
    return val


def _resolve_api_key(settings_value: str) -> str:
    """解析远程服务的 api_key（参见 ~/Projects/agent 的密钥管理）。

    密钥不写入会被提交的配置：config/settings.yaml 里只留空占位，真实值放
    在被 .gitignore 忽略的 user/secrets.yaml，或用环境变量注入（CI/临时用）。

    优先级（与 agent 的 providers/xf-yun.js 一致：本地配置优先、环境变量兜底）：
        1. user/secrets.yaml 的 remote_embed.api_key（本地明文，user/ 已忽略）
        2. 环境变量 XF_YUN_API_KEY
        3. settings.yaml 里的值（通常为空占位）
    """
    secrets_file = PROJECT_ROOT / "user" / "secrets.yaml"
    if secrets_file.exists():
        try:
            with secrets_file.open("r", encoding="utf-8") as f:
                sec = yaml.safe_load(f) or {}
            key = (_section(sec, "remote_embed") or {}).get("api_key")
            if key:
                return str(key)
        except (OSError, yaml.YAMLError, ValueError):
            pass  # 密钥文件损坏/不可读时静默退化到环境变量
    return str(os.environ.get("XF_YUN_API_KEY") or settings_value or "")


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    """读取配置。允许用环境变量 RAGDOCS_CONFIG 覆盖默认路径。"""
    cfg_path = Path(path or os.environ.get("RAGDOCS_CONFIG") or DEFAULT_CONFIG)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    o = _section(raw, "ollama")
    c = _section(raw, "chunking")
    i = _section(raw, "ingest")
    q = _section(raw, "query")
    p = _section(raw, "privacy")
    e = _section(raw, "embedding")
    le = _section(raw, "llamacpp_embed")
    re_ = _section(raw, "remote_embed")

    collections: dict[str, CollectionCfg] = {}
    raw_collections = raw.get("collections") or {}
    if not isinstance(raw_collections, dict):
        raise ValueError("配置项 collections 应为映射")
    for name, entry in raw_collections.items():
        entry = entry or {}
        if not isinstance(entry, dict):
            raise ValueError(f"collection {name} 应为映射")
        unit_type = str(entry.get("unit_type") or "file").strip().lower()
        if unit_type not in ("file", "dir"):
            raise ValueError(
                f"collection {name} 的 unit_type 必须是 file 或 dir，收到 {unit_type!r}"
            )
        collections[str(name)] = CollectionCfg(
            name=str(name),
            docs_root=Path(entry["docs_root"]).expanduser() if entry.get("docs_root") else None,
            data_dir=Path(entry["data_dir"]).expanduser() if entry.get("data_dir") else None,
            description=str(entry.get("description", "")).strip(),
            unit_type=unit_type,
        )
    # default 始终存在且默认沿用顶层路径，保证改造前的单库行为不变
    collections.setdefault("default", CollectionCfg(name="default"))

    return Settings(
        docs_root=Path(raw["docs_root"]).expanduser(),
        data_dir=Path(raw["data_dir"]).expanduser(),
        ollama=OllamaCfg(
            base_url=o.get("base_url", "http://127.0.0.1:11434"),
            embed_model=o.get("embed_model", "bge-m3"),
            llm_model=o.get("llm_model", "qwen2.5:7b"),
            request_timeout=float(o.get("request_timeout", 120)),
            restart_cmd=o.get("restart_cmd", "sudo systemctl restart ollama"),
        ),
        embedding=EmbeddingCfg(
            backend=str(e.get("backend", "ollama")),
            local_model=str(e.get("local_model", "BAAI/bge-m3")),
        ),
        llamacpp_embed=LlamaCppEmbedCfg(
            model_path=str(le.get("model_path", "~/models/bge-m3-q8_0.gguf")),
            n_ctx=int(le.get("n_ctx", 8192)),
            n_threads=int(le.get("n_threads", 0)),
            n_gpu_layers=int(le.get("n_gpu_layers", 0)),
            batch_size=int(le.get("batch_size", 32)),
        ),
        remote_embed=RemoteEmbedCfg(
            base_url=str(re_.get("base_url", "")),
            api_key=_resolve_api_key(str(re_.get("api_key", ""))),
            model=str(re_.get("model", "")),
            timeout=float(re_.get("timeout", 60.0)),
            dims=int(re_.get("dims", 0)),
            batch_size=int(re_.get("batch_size", 8)),
        ),
        chunking=ChunkCfg(
            chunk_size=int(c.get("chunk_size", 512)),
            chunk_overlap=int(c.get("chunk_overlap", 64)),
            short_doc_threshold=int(c.get("short_doc_threshold", 1200)),
        ),
        ingest=IngestCfg(
            include_ext=frozenset(str(x).lower() for x in i.get("include_ext", [])),
            exclude_dirs=frozenset(str(x) for x in i.get("exclude_dirs", [])),
            max_file_bytes=int(i.get("max_file_bytes", 524288)),
        ),
        query=QueryCfg(
            top_k=int(q.get("top_k", 5)),
            # 旧配置键 similarity_threshold 仍可用，语义等同 semantic_floor。
            semantic_floor=_check_unit(
                q.get("semantic_floor", q.get("similarity_threshold", 0.0)),
                "query.semantic_floor",
            ),
            min_score=_check_non_negative(q.get("min_score", 0.0), "query.min_score"),
            system_prompt=str(q.get("system_prompt", "")).strip(),
            rrf_k=int((q.get("rrf") or {}).get("k", 60)),
            rrf_weights=_parse_rrf_weights((q.get("rrf") or {}).get("weights")),
            embed_cache_size=_check_count(
                q.get("embed_cache_size", 256), "query.embed_cache_size"
            ),
        ),
        privacy=PrivacyCfg(
            exclude_enabled=bool(p.get("exclude_enabled", False)),
            exclude_path_patterns=tuple(p.get("exclude_path_patterns", [])),
            mode=str(p.get("mode", "skip")),
        ),
        collections=collections,
        unit_type="file",
    )


def resolve_collection(base: Settings, name: str) -> Settings:
    """按 collection 名派生 Settings，覆盖 docs_root / data_dir / unit_type。

    未知名字直接报错，避免悄悄回落到默认库，导致「查到别的库还以为查对了」。
    其余配置（embedding 模型、分块、隐私、top_k）全库共用，保证索引与查询
    用的是同一套参数；要换 embedding 模型须删 data/ 全量重建，与单库时一致。
    """
    col = base.collections.get(name)
    if col is None:
        available = ", ".join(sorted(base.collections))
        raise ValueError(f"未知 collection '{name}'；可用: {available}")
    overrides: dict[str, Any] = {}
    if col.docs_root is not None:
        overrides["docs_root"] = col.docs_root
    if col.data_dir is not None:
        overrides["data_dir"] = col.data_dir
    if col.unit_type != base.unit_type:
        overrides["unit_type"] = col.unit_type
    return replace(base, **overrides) if overrides else base
