# Chunk 构建

## 总览

检索的最小单位是 Chunk。构建链路固定为：发现单元 → 解析单元 → 切分正文 → 产出 Chunk → 转为 TextNode → 批量 embedding → 落入 SimpleVectorStore。两类单元在前两步各走各的适配器，从第三步起完全共用一套代码。

## 单元发现

集合的 `unit_type` 决定适配器：`file` 用 `FileSource` 复用 `loader.discovery.discover()`，`dir` 用 `DirSource` 遍历含同名 md 的目录。过滤规则对两类单元一致——扩展名白名单、目录黑名单、单文件 512 KiB 上限、隐私排除——作用在真正要读取的那个文件上。发现结果包含单元清单与跳过清单，跳过原因可独立审计。

每个单元表示为 `Unit(path, abs_path, kind)`。`path` 是相对 `docs_root` 的路径，同时作为 `doc_id` 与 manifest 主键：文件单元是文件路径，目录单元是同名 md 的路径。

## 解析单元

`source/chunking.py` 的 `parse_unit()` 依次做四件事：

- 读文本：UTF-8 优先，GBK 兜底，读取失败视为无正文。
- 去掉 YAML frontmatter，把 `[[双链]]` 归一化成词；正文为空则不出 chunk。
- 派生元数据：`doc_id = sha1(相对路径)[:16]`；`title` 文件单元取 frontmatter 的 `title`，目录单元取 `name`，缺失时回退文件名或目录名；`ext` 取扩展名；`status` 与 `updated` 恒为空；frontmatter 字典不落盘。
- 计算 `topic`：文件单元取所在目录名；目录单元取上层目录同名 md 的 frontmatter `name`，没有上层知识点时取自身 `name`，`name` 缺失再回退目录名。目录嵌套再深也只取直接上层的 `name`，不拼接整条路径。

## 分块

分块由内容类型决定，与单元类型无关。`split_text()` 按扩展名分派：

- Markdown（`.md` / `.markdown`）：按 H2 / H3 标题切，一个章节一个 chunk；第一个标题之前的内容（H1 与开头段）单独成块；没有 H2 / H3 时退回字符窗口。
- 超长章节：只在章节内用字符窗口二次切，每片前补回章节标题，不跨章节。
- 其他纯文本：短于阈值的文档整篇成块，否则按字符窗口切。

字符窗口优先在换行或中文句号处收尾，避免把一行代码或一个词劈开。相关参数集中在 `config/settings.yaml` 的 `chunking` 段：

| 参数 | 当前值 | 作用 |
| --- | --- | --- |
| `chunk_size` | 512（token 近似） | 字符窗口按 4 字符 / token 估算，约 2048 字符 |
| `chunk_overlap` | 64（token 近似） | 窗口重叠约 256 字符 |
| `short_doc_threshold` | 1200 字符 | 非 Markdown 短文档整篇成块 |

Markdown 路径不受 `short_doc_threshold` 约束：只要有 H2 / H3，即使整篇很短也按章节切。

## 文本与元数据

chunk 文本只含正文切片，不做头部注入。元数据（path / title / topic）放在 metadata 字段里，不进 embedding 文本，避免稀释正文语义，也避免元数据变化导致重 embedding。

带目录或知识点条件的查询由 metadata 过滤承担：检索时按 `topic` 等值、`path` 子串先筛节点，语义与关键词两路都过滤，再做相似度与融合。

## Chunk 与 TextNode

`loader/parser.py` 定义的 `Chunk` 字段：

| 字段 | 含义 |
| --- | --- |
| `doc_id` | 由相对路径哈希得到，同一单元的所有 chunk 共享 |
| `chunk_id` | `doc_id:序号`，TextNode 的唯一 id |
| `text` | 正文切片，拿去 embedding，也用于查询展示 |
| `meta` | 单元元数据：path / title / topic / ext / ino 等 |
| `ordinal` | chunk 在单元内的序号 |

`_chunk_to_node()` 把 Chunk 转成 llamaIndex `TextNode`，并把 `ref_doc_id` 设为 `doc_id`：删除时按这个键一次清掉该单元的全部 chunk。`_batch_embed()` 批量调用远程 embedding 服务，把向量预填到 `n.embedding`，再插入 `SimpleVectorStore`。关键词侧的 BM25 索引不落盘，查询时在 docstore 上现场构建。

## 示例

目录单元 `career/agent-jobs/agent-jobs.md`：frontmatter 四字段，正文由一个 H1、开头段、八个 H2 与「一句话主线」组成。按章节切出 10 个 chunk——1 个 preamble 加 9 个 H2 章节。`title` 取自身 `name`，即 `Agent Development Job Search`；`topic` 取上层 `career.md` 的 `name`，即 `Career`。这两个值存在 metadata 里，不进 chunk 文本。

同树根系的 `career.md` 没有上层知识点，`topic` 取自身 `name`，同为 `Career`。文件单元 `2.6-intelligence/agent/agent-loop.md` 的 `topic` 是所在目录名 `agent`。

## 实现位置

- `ragdocs/source/chunking.py`：解析、分块、`topic_for_path()`。
- `ragdocs/source/file_source.py` / `dir_source.py`：两类单元的发现与 `title` 取值差异。
- `ragdocs/core/index.py::build`：调用适配器、转换 TextNode、写索引。
- `ragdocs/retrieval/filters.py`：`topic` / `path` 过滤条件的统一构造与判定。
- `ragdocs/loader/parser.py`：定义 `Chunk` / `DocMeta`，并提供 `_parse_frontmatter` / `_normalize_raglinks` / `_split_long` 四个纯函数供分块器复用；该模块里的 `parse_file()` 与 `_make_header()` 不在当前构建链路上。
