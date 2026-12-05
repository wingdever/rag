#!/usr/bin/env python3
"""本地 Web 测试台：用浏览器调试检索效果，零新增依赖。

用法：
    .venv/bin/python scripts/web_ui.py [--port 8765] [--host 127.0.0.1]

然后浏览器打开 http://127.0.0.1:8765/ 。服务只监听本机，不对外暴露；
后端直接复用 RagIndex，集合 / top_k / 阈值等参数与 MCP 工具一致。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragdocs.config import load_settings, resolve_collection
from ragdocs.core.index import RagIndex

CFG = load_settings()
_INDEXES: dict[str, RagIndex] = {}
_LOCK = threading.Lock()          # 索引懒加载去重
_QUERY_LOCK = threading.Lock()    # 串行化查询，避免并发触发重复远程 embed


def get_index(name: str) -> RagIndex:
    with _LOCK:
        idx = _INDEXES.get(name)
        if idx is None:
            idx = RagIndex(resolve_collection(CFG, name)).load()
            _INDEXES[name] = idx
        return idx


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ragdocs 检索测试台</title>
<style>
:root { color-scheme: light; --bg:#f6f7f9; --card:#fff; --line:#e3e6ea;
        --ink:#1f2328; --muted:#6b7280; --accent:#2f6feb; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans CJK SC",sans-serif; }
.wrap { max-width:960px; margin:0 auto; padding:28px 20px 60px; }
h1 { font-size:20px; margin:0 0 4px; }
.sub { color:var(--muted); margin:0 0 20px; font-size:12px; word-break:break-all; }
.panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:18px; }
.row { display:flex; flex-wrap:wrap; gap:12px; align-items:flex-end; }
label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
select, input, textarea { width:100%; font:inherit; color:var(--ink); background:#fff;
       border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
textarea { resize:vertical; min-height:88px; margin:14px 0 10px; }
.field { min-width:120px; }
.field.grow { flex:1; }
button { font:inherit; font-weight:600; color:#fff; background:var(--accent); border:0;
         border-radius:6px; padding:9px 20px; cursor:pointer; }
button:disabled { opacity:.55; cursor:wait; }
.bar { display:flex; align-items:center; gap:12px; }
.status { color:var(--muted); font-size:12px; }
.err { color:#b42318; background:#fef3f2; border:1px solid #fecdca; border-radius:6px;
       padding:8px 10px; margin-top:12px; display:none; }
.warn { color:#7a4b00; background:#fff7e6; border:1px solid #ffd591; border-radius:6px;
        padding:8px 10px; margin-top:12px; display:none; }
.answer { background:#f0f6ff; border:1px solid #c7dcff; border-radius:8px;
          padding:14px; margin-top:18px; white-space:pre-wrap; display:none; }
.hit { background:var(--card); border:1px solid var(--line); border-radius:8px;
       padding:14px 16px; margin-top:12px; }
.hit .head { display:flex; gap:8px; align-items:center; margin-bottom:8px; flex-wrap:wrap; }
.rank { color:var(--muted); font-variant-numeric:tabular-nums; }
.score { font-size:12px; color:#1d6a3a; background:#e7f6ec; border-radius:10px; padding:1px 8px; }
.src { font-size:12px; color:#1d4ed8; background:#e8f0ff; border-radius:10px; padding:1px 8px; }
.path { font-family:ui-monospace,Menlo,Consolas,monospace; font-size:12px; word-break:break-all; }
.meta { color:var(--muted); font-size:12px; margin-left:auto; white-space:nowrap; }
pre { margin:0; white-space:pre-wrap; word-break:break-word;
      font:13px/1.6 ui-monospace,Menlo,Consolas,monospace; }
.empty { color:var(--muted); padding:24px 0; text-align:center; }
</style>
</head>
<body>
<div class="wrap">
  <h1>ragdocs 检索测试台</h1>
  <p class="sub" id="meta">载入集合信息…</p>
  <div class="panel">
    <div class="row">
      <div class="field grow"><label for="collection">文档集</label><select id="collection"></select></div>
      <div class="field"><label for="mode">模式</label><select id="mode">
        <option value="search">混合检索（快）</option>
        <option value="ask">检索 + 生成（需 Ollama）</option>
      </select></div>
      <div class="field"><label for="topk">top_k</label><input id="topk" type="number" min="1" max="50" value="5"></div>
      <div class="field"><label for="floor" title="融合前：语义候选余弦下限 0~1，会削语义候选并改变双路权重结构">语义下限</label><input id="floor" type="number" min="0" max="1" step="0.05" value="0"></div>
      <div class="field"><label for="minscore" title="融合后：融合分下限，只减少返回条数、不改排序（两路命中第1名约0.033）">融合下限</label><input id="minscore" type="number" min="0" step="0.002" value="0"></div>
      <div class="field"><label for="topic" title="按知识点过滤：等值匹配 metadata.topic">topic</label><input id="topic" type="text" placeholder="如 Career"></div>
      <div class="field grow"><label for="path" title="按路径过滤：子串匹配 metadata.path">path</label><input id="path" type="text" placeholder="如 career/agent-jobs"></div>
    </div>
    <textarea id="query" placeholder="输入查询词，例如：kb-tree 节点的 front matter 规范"></textarea>
    <div class="bar"><button id="go">检索</button><span class="status" id="status">Ctrl+Enter 也可提交</span></div>
    <div class="err" id="err"></div>
    <div class="warn" id="degraded">语义侧失败，本次结果为关键词单路（degraded）。</div>
  </div>
  <div class="answer" id="answer"></div>
  <div id="results"></div>
</div>
<script>
const $ = id => document.getElementById(id);
let collections = [];

async function loadCollections() {
  try {
    const r = await fetch('/api/collections');
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || '加载失败');
    collections = d.collections;
    const sel = $('collection');
    sel.replaceChildren();
    for (const c of collections) {
      const o = document.createElement('option');
      o.value = c.name;
      o.textContent = c.name + (c.description ? ' — ' + c.description : '');
      sel.appendChild(o);
    }
    const prefer = collections.find(c => c.name === 'kbtree') || collections[0];
    if (prefer) sel.value = prefer.name;
    updateMeta();
  } catch (e) { showError(e.message); }
}

function updateMeta() {
  const c = collections.find(x => x.name === $('collection').value);
  $('meta').textContent = c
    ? c.docs_root + ' · ' + c.files_indexed + ' 文件 / ' + c.chunks_indexed + ' chunk · ' +
      c.embed_model + (c.index_exists ? '' : ' · 索引不存在')
    : '';
}

function showError(msg) { const e = $('err'); e.textContent = msg; e.style.display = 'block'; }

async function run() {
  const q = $('query').value.trim();
  if (!q) { showError('请输入查询词'); return; }
  const payload = {
    query: q, collection: $('collection').value, mode: $('mode').value,
    top_k: Number($('topk').value) || 5,
    semantic_floor: Number($('floor').value) || 0,
    min_score: Number($('minscore').value) || 0,
    topic: $('topic').value.trim(), path: $('path').value.trim()
  };
  $('go').disabled = true;
  $('status').textContent = '检索中…';
  $('err').style.display = 'none';
  $('degraded').style.display = 'none';
  $('answer').style.display = 'none';
  $('results').replaceChildren();
  const t0 = performance.now();
  try {
    const r = await fetch('/api/query', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || '请求失败');
    const ms = Math.round(performance.now() - t0);
    if (d.degraded) $('degraded').style.display = 'block';
    if (d.answer) { $('answer').textContent = d.answer; $('answer').style.display = 'block'; }
    const hits = d.hits || [];
    const rc = d.route_counts || {};
    const drop = d.dropped_by_min_score ? ' · 融合下限丢弃 ' + d.dropped_by_min_score : '';
    const cacheTag = {hit: ' · query向量缓存命中', miss: ' · query向量已重新计算',
                      error: ' · 语义向量获取失败', disabled: ''}[d.embedding_cache] || '';
    $('status').textContent = hits.length + ' 条结果 · ' + ms + ' ms'
      + ' · 参与融合 语义' + (rc.semantic || 0) + '/词法' + (rc.keyword || 0) + drop + cacheTag;
    if (!hits.length) {
      const div = document.createElement('div');
      div.className = 'empty'; div.textContent = '没有命中，试试换词或调大 top_k';
      $('results').appendChild(div);
    }
    hits.forEach((h, i) => {
      const card = document.createElement('div'); card.className = 'hit';
      const head = document.createElement('div'); head.className = 'head';
      const rank = document.createElement('span'); rank.className = 'rank'; rank.textContent = '#' + (i + 1);
      const score = document.createElement('span'); score.className = 'score';
      score.textContent = 'score ' + (h.score == null ? '-' : h.score.toFixed(4));
      const src = document.createElement('span'); src.className = 'src';
      const ranks = h.raw_ranks || {};
      src.textContent = 'via ' + ((h.sources || [])
        .map(s => ranks[s] != null ? s + '#' + ranks[s] : s).join('+') || '-');
      src.title = '各路原始分: ' + JSON.stringify(h.raw_scores || {});
      const path = document.createElement('span'); path.className = 'path'; path.textContent = h.path;
      const meta = document.createElement('span'); meta.className = 'meta';
      meta.textContent = [h.topic, h.title].filter(Boolean).join(' / ');
      head.append(rank, score, src, path, meta);
      const pre = document.createElement('pre'); pre.textContent = h.text;
      card.append(head, pre);
      $('results').appendChild(card);
    });
  } catch (e) {
    showError(e.message);
    $('status').textContent = '失败';
  } finally { $('go').disabled = false; }
}

$('collection').addEventListener('change', updateMeta);
$('go').addEventListener('click', run);
$('query').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
});
loadCollections();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "ragdocs-web/0.1"

    def log_message(self, fmt, *args):
        print(f"[web] {self.command} {self.path} " + (fmt % args), file=sys.stderr)

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _error(self, msg: str, status: int = 400):
        self._json({"error": msg}, status)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 65536:
            raise ValueError("请求体为空或过大")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体应为 JSON 对象")
        return data

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/collections":
            try:
                cols = []
                for name in sorted(CFG.collections):
                    s = RagIndex(resolve_collection(CFG, name)).stats()
                    cols.append({"name": name,
                                 "description": CFG.collections[name].description,
                                 "docs_root": s["docs_root"],
                                 "index_exists": s["index_exists"],
                                 "files_indexed": s["files_indexed"],
                                 "chunks_indexed": s["chunks_indexed"],
                                 "embed_model": s["embed_model"]})
                self._json({"collections": cols})
            except Exception as e:
                self._error(f"读取集合失败：{e}", 500)
            return
        self._error("404 Not Found", 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/query":
            self._error("404 Not Found", 404)
            return
        try:
            data = self._body()
            query = str(data.get("query") or "").strip()
            if not query or len(query) > 2000:
                raise ValueError("query 不能为空且不能超过 2000 字")
            mode = data.get("mode", "search")
            if mode not in ("search", "ask"):
                raise ValueError("mode 只能是 search 或 ask")
            top_k = int(data.get("top_k") or 5)
            if not 1 <= top_k <= 50:
                raise ValueError("top_k 需在 1~50 之间")
            semantic_floor = float(data.get("semantic_floor") or 0)
            if not 0 <= semantic_floor <= 1:
                raise ValueError("语义下限需在 0~1 之间")
            min_score = float(data.get("min_score") or 0)
            if min_score < 0:
                raise ValueError("融合下限需 >= 0")
            topic = str(data.get("topic") or "").strip() or None
            path = str(data.get("path") or "").strip() or None

            t0 = time.monotonic()
            dropped = 0
            route_counts = {}
            embed_cache = ""
            with _QUERY_LOCK:
                idx = get_index(str(data.get("collection") or "default"))
                if mode == "ask":
                    answer, hits, degraded = idx.ask_detailed(
                        query, top_k=top_k, topic=topic, path=path
                    )
                else:
                    answer = None
                    found = idx.search_detailed(
                        query, top_k=top_k,
                        semantic_floor=semantic_floor, min_score=min_score,
                        topic=topic, path=path,
                    )
                    hits, degraded = found.hits, found.degraded
                    dropped, route_counts = found.dropped, found.route_counts
                    embed_cache = found.embed_cache
            self._json({
                "collection": str(data.get("collection") or "default"),
                "answer": answer,
                "hits": [h.__dict__ for h in hits],
                "degraded": degraded,
                "dropped_by_min_score": dropped,
                "route_counts": route_counts,
                "embedding_cache": embed_cache,
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
            })
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
            self._error(f"请求参数错误：{e}")
        except Exception as e:
            self._error(f"检索失败：{e}", 500)


def main():
    ap = argparse.ArgumentParser(description="ragdocs 本地 Web 检索测试台")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    ap.add_argument("--port", type=int, default=8765, help="端口，默认 8765")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ragdocs 测试台: http://{args.host}:{args.port}/  (Ctrl+C 退出)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
