# 文件单元与目录单元

## 定位

ragdocs 以「单元」为接入对象：一个单元产出若干 Chunk，进入统一的向量与关键词混合检索。单元分两类——文件单元是文档库中的一个文件，目录单元是知识树中一个含同名 md 的目录。两类单元共用字段、分块、增量判变、索引与检索链路，差异只存在于发现与解析阶段。

## 单元模型

### 文件单元

- 对象：`docs_root` 下一个符合白名单的文件。
- 身份：`doc_id = sha1(相对 docs_root 的文件路径)[:16]`。
- 正文：文件全文。
- `title`：frontmatter 的 `title`，缺失时取文件名（不含扩展名）。

### 目录单元

- 对象：`docs_root` 下一个含同名 md 的目录；同名 md 指 `<目录名>.md`。
- 身份：`doc_id = sha1(同名 md 相对 docs_root 的路径)[:16]`。
- 正文：只取同名 md；目录内其他文件与子目录不进入该单元。
- `title`：同名 md 的 frontmatter 中 `name` 字段，缺失时取目录名。
- `description` / `描述` / `名称` 不进索引；子目录是独立单元，不在父单元中展开。

### 统一字段

两类单元产出的 Chunk 携带同一组字段：

- 单元级：`doc_id`、`path`（同名 md 或文件相对 `docs_root` 的路径）、`title`、`topic`、`ext`。`topic` 的取法：文件单元为所在目录名；目录单元为上层目录同名 md 的 `name`，无上层知识点时取自身 `name`。
- 分块级：`chunk_id`（`doc_id:ordinal`）、`ordinal`、`text`（正文切片，拿去 embedding）。
- 内部：`ino`（同名 md 或文件的 inode，仅作本机判变与改名配对 hint）。

两类单元都不保留 `status` / `updated`：文件单元的这两个 frontmatter 字段无区分价值，不读取、不落盘、不注入文本。也不保留 `parent` / `children`：层级由路径表达，不另存元数据。`frontmatter` 字典不落盘，`name` 仅用于派生 `title`，其余字段丢弃。

## 分块

分块策略由内容类型决定，不由单元类型决定。两类单元走同一个分块器：

- Markdown：按 H2 / H3 标题切章节，一个章节一个 chunk；无标题的 Markdown 按短文档规则整篇成块或按字符窗口切。
- 非 Markdown 纯文本：按字符窗口切，窗口边界优先落在换行或句号处；短于阈值的文档整篇成块。
- 章节超过字符窗口上限时，在章节内二次切分，不跨章节。
- `chunk_size` 与 `chunk_overlap` 沿用 `settings.yaml` 的 `chunking` 段；字符近似按 4 字符 / token 估算。

## 文本与元数据

chunk 文本只含正文切片，不做头部注入。元数据（path / title / topic）保存在 metadata 字段，供过滤与展示使用，不进 embedding 文本。条件查询由 `topic` / `path` 的 metadata 过滤承担。

## 发现与解析

新增 `ragdocs/source/` 包，定义 `SourceAdapter` 协议：

- `discover() -> tuple[Unit, ...]`：列出单元与跳过原因。
- `parse(unit) -> list[Chunk]`：读取单元正文，产出 Chunk。
- `FileSource` 对应文件单元，`DirSource` 对应目录单元，两者产出同一种 Chunk。
- `discover` 与 `parse` 分离，使跳过清单可独立审计。
- `index`、`retrieval`、MCP 层只消费 Chunk，不区分单元类型。

`DirSource` 遍历 `docs_root`，收集含同名 md 的目录，不依赖 kb-index 的 `nodes.jsonl` 或任何生成产物。kb-index 继续作为 kb-tree 专用工具，其产出、评测与 MCP 保持原样。

## 增量判变

- manifest 以单元路径为主键：文件单元为文件路径，目录单元为同名 md 路径。
- stamp 取 `size + mtime_ns + sha1(内容)`；inode 仅作本机改名配对的 hint，失配回退内容校验。
- 改名 / 移动按 inode 优先、sha1 + size 回退配对；内容未变时只重贴路径元数据，不重 embed。
- 目录单元的子目录增删不改变父单元的 stamp，父单元正文只来自同名 md。

## 配置

`collections` 中每个集合用 `unit_type` 声明类型：

- `default`：`unit_type: file`（默认）。
- `kbtree`：`unit_type: dir`，`docs_root` 指向 `kb-tree/trees`。
- 其余参数（embedding、分块、查询、隐私）全库共用。

## 索引与检索

- 两类单元产出的 Chunk 进入同一个 `SimpleVectorStore` 索引路径；检索仍为语义向量 + 内存 BM25，RRF 融合。
- `Hit` 结构不变：`path` 为同名 md 或文件的相对路径，不新增层级字段。
- 索引是派生品。切换分块与字段策略后需重建才能生效；重建前旧索引继续可用。

## 边界

- 目录单元不索引 `links.csv`、`questions.jsonl`、`object.json`、`*.list.csv` 与子目录正文。
- 不引入 `nodes.jsonl` 或跨仓生成文件依赖。
- 不服务化 kb-index；rag 与 kb-tree 各自维护检索实现。
- 不改 kb-tree 的评测集、`links.csv`、`graph.json` 或 MCP 输出。
