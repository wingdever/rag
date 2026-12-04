# 借鉴计划：vrag-core → ragdocs

> 对比对象：`lvyijie/vrag_core` @ `53c582f`（C++20 进程内混合检索内核）
> 本项目：`wingdever/rag` @ `de66e39`（Python 个人知识库 RAG 服务，MCP 暴露）
> 作用：把「内核层工程化」的成熟做法，按本项目定位裁剪后落进 roadmap 的 M0–M4。
> 原则：**只吸收可迁移的接口设计、正确性验证与可靠性机制；不移植性能技术**。

---

## 1. 定位差异（先说清楚为什么不能照抄）

| 维度 | vrag_core | ragdocs |
|---|---|---|
| 形态 | 进程内 C++ 库（对标 SQLite / USearch），Header-Only + C ABI + Python SDK | Python 服务 + MCP stdio，多集合、增量、Web 测试台 |
| 规模目标 | 10³–10⁵ 文档，亚毫秒检索，10 万 QPS | 10³ 量级（当前 default 2448 文件/2833 chunk，kbtree 1533/1833） |
| 竞争模型 | **单进程多线程**（`shared_mutex` + 无锁工作区池） | **多进程共享同一 `data/`**（mcp_server / build_index / web_ui / agent 四路） |
| 优劣来源 | SIMD、SQ8 量化、OpenMP、原子快照、BEIR 消融评测 | 增量判定、多集合、隐私开关、工具语义、可诊断界面 |
| 结论 | 它的**性能**对我无意义，它的**纪律**对我极有意义 | 缺的是可回归的正确性与失败安全，不是速度 |

一句话：**我们缺的是「改完之后能证明没改坏」，不是「再快 10 倍」。**

---

## 2. 对标矩阵

| # | 能力 | vrag 做法（依据） | ragdocs 现状 | 结论 |
|---|---|---|---|---|
| 1 | 融合打分 | Weighted RRF，`SearchOptions.bm25_weight/dense_weight` | 等权 `1/(k+rank)`，无权重 | **吸收（R1）** |
| 2 | 结果可诊断 | 同时返回 `bm25_score/dense_score/bm25_rank/dense_rank` | 只有 `raw_scores`，无 rank | **吸收（R1）** |
| 3 | 分数过滤语义 | `min_score` 作用在**融合后**最终分 | `threshold` 作用在**融合前**语义分 | **吸收（R1）** |
| 4 | 分词 | CJK 二元滑窗 / ASCII `[a-zA-Z0-9]+` **两独立分支**，UTF-8 截断防护 | `[\w\u4e00-\u9fff]+` 单正则，产生跨语种垃圾 bigram | **吸收（R2）** |
| 5 | 字段与正文分离 | 元数据只做前置过滤，不进打分 | path/title/topic 拼进正文算 tf 与文档长度 | **吸收（R2）** |
| 6 | 持久化 | 原子保存（tmp+rename）、FNV 校验、事务性加载 | manifest 已原子；**索引目录直接写入**，无校验 | **吸收（R3）** |
| 7 | 空间回收 | 墓碑删除 + `compact()`，实测回收 71.4% | 按 doc_id 整文件删，SimpleVectorStore 留空洞 | 暂缓 |
| 8 | 高频词剪枝 | `df > 50%N` 的链在 query 词项 ≥3 时跳过 | 全量打分 | 暂缓（规模项） |
| 9 | 并发 | `shared_mutex` 读写锁 + 32 槽无锁工作区 | 无锁（也无跨进程保护） | **改造后吸收（R3）**：用 `flock` 而非进程内锁 |
| 10 | 测试 | P0 起每阶段带解析解对比与验收表 | **无 tests 目录** | **吸收（R0，最高优先）** |
| 11 | 量化/向量算子 | SQ8 4× 压缩、AVX-VNNI、OpenMP | FP32 + 远程 embedding | 不做 |
| 12 | 近似索引 | 明确暂缓 HNSW/IVF（20 万以内不必要） | SimpleVectorStore 暴力扫描 | 不做（与它同结论） |
| 13 | 跨语言分发 | C ABI + 零拷贝 NumPy | Python only，MCP 已够 | 不做 |

---

## 3. 分阶段计划

### R0　测试基线（前置，最高优先）

**动机**：`index.py` 顶部注释写明「配置/发现/解析/清单四层可以在没装 llama-index 的机器上直接跑单测」——**设计意图成立了，测试没落地**。vrag 的顺序是「先把每个算子、每条公式、每种异常输入的解析解验完，再谈 API 与性能」，这条纪律直接搬。

**改动**：新增 `tests/`（纯 stdlib，`python -m unittest` 或 pytest 均可，不引入重依赖）。

| 用例组 | 覆盖对象 | 断言要点 |
|---|---|---|
| `test_rrf.py` | `retrieval/rrf.py` | 手算 `1/(60+1)+1/(60+2)` 与实现逐位一致；单路缺失时退化为单路排序；重复 chunk_id 累加不重复计源 |
| `test_delta.py` | `loader/delta.py` | 新增 / 内容变 / 纯 mtime 变（stamp 刷新不重 embed）/ 改名（inode 命中）/ 改名且内容变 / 删除，六个分支各一例 |
| `test_bm25.py` | `retrieval/keyword.py` | 同一小语料分数与解析式对比（误差 < 1e-6）；空 query、空库、`top_n=0`、全 OOV query 返回空 |
| `test_tokenizer.py` | `keyword.py::_tokens` | 中文 1-gram+2-gram；中英混排不产生跨语种 bigram；`""`、纯标点、截断 UTF-8 不崩 |
| `test_manifest.py` | `loader/delta.py::load_manifest` | 文件缺失 / JSON 损坏 / version 不符 → 返回空表而非抛错 |

**验收**：`tests/` 全绿且不依赖 llama-index；任一用例故意改坏实现能红。

**风险**：低。这是唯一「纯收益、零架构风险」的一项。

---

### R1　检索层：加权 RRF + 分路可观测 + 阈值语义修正

**动机（vrag 实测依据，BEIR，`bge-small-en-v1.5` 384d）**：

- SciFact：BM25 `NDCG@10=0.6622` < Dense `0.7246`，**等权 1:1 融合反而掉到 0.7160**，降为 `0.3:1` 回到 `0.7264`、MRR `0.6916`、Recall@10 `0.8546`——反超单路。
- NFCorpus：两路实力接近，1:1 最优（`0.3575` > 单路 Dense `0.3391`），`0.3:1` 掉到 `0.3509`。
- vrag 自己强调：**权重不普适**，`0.3:1` 只是对 SciFact 的敏感性观察，应在独立验证集上选。

我们的关键词路（中文 1-gram+2-gram、无 stemmer、语料为个人笔记）属于「声量弱但有用」的一路，正对应会被稀释的情形；但**必须先由 R0 + 真实失败查询验证，不能抄数字**。

**改动点**：

1. `retrieval/base.py`：`FusedResult` 增加 `ranks: dict[str,int]`。
2. `retrieval/rrf.py`：`rrf_fuse(runs, k=60, weights: dict[str,float] | None = None)`，贡献改为 `w[source] / (k+rank)`；权重缺省 1.0，保持向后兼容。
3. `config/settings.yaml` `query` 段新增：
   ```yaml
   rrf:
     k: 60
     weights: {semantic: 1.0, keyword: 0.6}   # 初值待验证集确认
     candidate_limit: 20                       # 单路召回条数（现硬编码 20）
   min_score: 0.0        # 融合后最小分，0 关闭
   semantic_floor: 0.0   # 融合前语义侧下限，替代当前 threshold 语义
   ```
4. `core/index.py::search_detailed`：`threshold` 拆成 `semantic_floor`（传给 `SemanticRetriever`）与 `min_score`（对 `rrf_fuse` 结果再过滤）；`Hit` 增加 `raw_ranks`。
5. `mcp_server.py::search_docs`：参数改为 `min_score` / `semantic_floor` / `weights`，旧 `threshold` 保留为 `semantic_floor` 的别名并标注 deprecated。

**为什么必须拆阈值**：现状里 `threshold` 调高会**静默清空语义路**，RRF 分数随即退化为单路分，跨查询不可比且无任何提示——这是当前实现的一个真实缺陷，vrag 把 `min_score` 放在融合后正是为了避开它。

**验收**：

- 同一批 ≥20 条真实失败查询，固定 `k=60`、`candidate_limit=20`，对比 `1:1` 与候选权重，记录 hit 集合差异与人工判定，写入 `docs/dev/tuning.md`；
- `weight(keyword)=0` 时结果与现纯语义逐位一致，`weight(semantic)=0` 时与纯关键词一致（单路退化可验证）；
- `min_score` 抬高只减少输出条数、不改变相对顺序。

---

### R2　关键词路：分词修正 + 字段权重

**动机**：`_RUN = re.compile(r"[\w\u4e00-\u9fff]+")` 把 `Python编程` 当成**一个 run**，产出 `n编`、`n编程` 这类跨语种垃圾词项，浪费词表并污染 IDF；同时 `__init__` 将 `raw_text + path + title + topic` 拼成一串算 tf 与 `_lengths`，导致 BM25 长度归一化失真、path 目录名产生虚假命中（我们的路径自带语义，如 `skills/`、`tools/`）。

**改动点**：

1. `_tokens(text)` → 两分支：CJK 走 1-gram + 2-gram 滑窗；ASCII 走 `[a-zA-Z0-9]+` 小写折叠；两者不交叉成词。可选：跳过非法 UTF-8 延续字节（vrag `tokenizer.hpp` 的加固点）。
2. 倒排改为**分字段**：`tf_title` / `tf_path` / `tf_body` 分开记，`_lengths` 只按正文长度；打分 `score = idf * (w_f * tf_f)` 求和后再套 BM25 饱和式，或更简单：字段加权先合并 tf（title 3×、path 1×、body 1×）但长度仍只按 body。
3. `k1` 从 1.5 调为 1.2、`b` 保持 0.75（与 vrag 一致，便于跨项目对照；此项属超参，需在 R1 的对照里一起验，不单独成立）。

**验收**：`test_tokenizer.py` 新增跨语种用例；R1 对照中记录改动前后的 hit 变化；`path` 单独命中权重的效果可关闭（配置项 `keyword.field_weights`）。

**风险**：中。会改变既有分数分布，必须与 R1 的验证集一起走，不能单独上线。

---

### R3　持久化可靠性：原子写 + 校验 + 事务加载 + 跨进程锁

**动机**：`_persist()` 直接 `storage_context.persist(persist_dir)` 并直接 `skipped_path.write_text(...)`。断电、磁盘满、两进程同时重建，会留下**半套索引**；下次 `load_index_from_storage` 直接失败或读出不一致状态。`save_manifest` 已有 `tmp + replace`（这点已做对），但**索引目录本身没有**。

vrag 的对应机制（P2 验收记录）：`VRAGIDX3` 尾部校验 + `save_index` 先写 `.tmp` 再 `MoveFileEx/rename` 原子替换 + `load_index()` 事务性加载（先校验进临时状态，全部成功才提交，**失败时原实例零污染**）；单比特翻转与文件截断 100% 识别。

Python 版做法（不必逐条照抄，取其三点）：

1. **原子保存**：`persist` 到 `data.build-<pid>/` → 成功后写 `.ready` 标记（内含 `sha256` 与 chunk 总数）→ `os.replace` 该目录为正式目录（目录不可原子替换时，改为「正式目录内写 `version.json` 指针 + 原子替换指针文件」）。
2. **完整性校验**：`version.json`（或 `index.meta.json`）记录 `schema`、`embed_model`、`dims`、`chunk_count`、`files_sha256`；`load()` 前比对，不匹配给出明确报错与重建指引——顺带把 M1 里「embedding 指纹校验」一起落了。
3. **事务性加载**：`load()` 先构造局部 `ctx`，全部校验通过后再赋值 `self._index`；异常时保留旧实例。
4. **跨进程锁**：`build()` 全程持 `fcntl.flock(cfg.lock_path, LOCK_EX | LOCK_NB)`，拿不到就返回「另一进程正在重建」而非排队；`load()` 侧持共享锁。**不要**照搬 `shared_mutex`：那是进程内锁，我们的竞争在进程之间。

**验收**：

- 构建中途 `kill -9`，`data/` 仍是上一版可用索引，`query.py` 正常；
- 手工篡改 `version.json` 的 `chunk_count` 或删除 `.ready`，`load()` 报「索引不完整」而非静默返回少量结果；
- 两个 `build_index.py` 同时启动，第二个立即失败并说明原因；
- `web_ui` 查询期间触发重建，查询要么读旧版、要么读到完整新版，不出现中间态。

**风险**：中高。这是唯一动「数据落盘路径」的项，务必先有 R0 的 delta 测试与一次真实全量重建的备份。

---

### R4　诊断与调参体验（小改动，体验大头）

1. **query 向量缓存**：`SemanticRetriever` 每次检索都请求一次远程 embedding（公网，数百 ms）。加 `(query, model)` 的 LRU（`functools.lru_cache` 不合适，用 dict + 上限即可），web 台反复调 `top_k`/权重/阈值时不再重复出网。这也回应了 vrag 的边界划分：**检索层只消费 query 向量，embedding 是可替换的上游**。
2. **Web 台分路面板**：展示每条命中的 `bm25_rank / dense_rank / raw_scores / fused_score`、融合前后条数、语义路是否降级，即 roadmap M2「检索诊断」的判据。
3. **降级可见**：`degraded=True` 时在 MCP 返回里给明确字段与原因（现在是 stderr 打印，agent 侧看不到）。

---

## 4. 暂缓 / 明确不做

| 项 | 结论 | 理由 |
|---|---|---|
| SQ8 量化、AVX-VNNI、SIMD、OpenMP | 不做 | 2833 × 768d ≈ 8MB FP32，全驻 L3；它省的是 MB 与 0.05ms，对我们无意义 |
| `compact()` 墓碑回收 | 暂缓 | 当前按 doc_id 整文件删，空洞可忽略；等 SimpleVectorStore 撑不住时随换存储一起做 |
| 高频词剪枝、df 精确重算 | 暂缓 | 现每次增量后整表重建 postings，2800 chunk 无所谓；改持久化倒排时再上（vrag 在 P0.1 抓到过「删除后活跃 df 统计错」的真 bug，届时优先验这条） |
| C ABI / 零拷贝 NumPy / HNSW | 不做 | 前者是跨语言分发需要；后者 vrag 自己也写「20 万文档内不必要」 |
| BEIR 公开基准 | 不做 | 与 roadmap「不自建公开基准」一致；R1 用真实失败查询做小样本对照即可 |

---

## 5. 方法论上借用的两条文档约定

1. **「技术校准记录」**：vrag 的 ROADMAP 开头专列「对原路线建议的 3 处校准」，记录**曾经打算做、后来放弃、原因是什么**（含 `std::string_view` 悬垂引用的修正）。我们的 `roadmap.md` 有很好的「明确不做」，但缺「放弃过程」。建议本文件即作为起点，后续每次改道在此追加一节。
2. **「评测限制说明」**：vrag README 逐条声明口径边界（单流 vs 并发、内存常驻 vs 冷启动、合成向量不评语义质量）。我们不做公开基准，但 `web_ui` 的分数旁应标注「融合分/单路分、阈值是否生效、候选池大小」，避免自我误读。

---

## 6. 执行顺序与依赖

```
R0 测试基线 ──► R1 加权RRF/阈值拆分 ──► R2 分词与字段权重
                      │
                      └──► R4 诊断面板（依赖 R1 的 ranks 字段）
R3 持久化可靠性（可与 R1/R2 并行，但独立分支、单独验收）
```

| 阶段 | 预估 | 前置 |
|---|---|---|
| R0 | 0.5–1 天 | 无 |
| R1 | 0.5 天 + 1 次对照 | R0 |
| R2 | 0.5 天 + 同一次对照 | R1（共用验证集） |
| R3 | 1 天 | R0；先备份 `data/` |
| R4 | 0.5 天 | R1 |

建议先做 **R0 + R1**：改动小、有测试保护、且直接改善检索质量上限；R3 单独开分支，做完先在一份复制的数据集上演练断电/并发两种失败。

---

## 附：vrag 关键数据摘录（供后续对照，勿当作我们的目标值）

- SciFact（5183 docs/384d）：BM25 0.6622 / Dense 0.7246 / 1:1 RRF 0.7160 / 0.3:1 0.7264
- NFCorpus（3633 docs/384d）：BM25 0.3083 / Dense 0.3391 / 1:1 RRF 0.3575 / 0.3:1 0.3509
- SQ8 压缩 4×，Top-10 重合率 97.34% / 97.20%，余弦误差均值 0.0009
- 并发读：NFCorpus 16 线程 107,562 QPS（10.47×）；FiQA 57.6k docs 单线程 3.058ms vs OpenMP 1.625ms
- 自适应线程阈值：≤16,384 槽位单线程（向量驻 L3），以上并行
- 默认参数：BM25 `k1=1.2, b=0.75`，`rrf_k=60`，候选 200，Top-10
