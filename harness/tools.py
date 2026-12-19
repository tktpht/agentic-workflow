"""受控工具集。

工具一览（目录即 LIVE 模式暴露给模型的工具清单）：
  web_search   联网搜索（HARNESS_BENCH_SEARCH_ENGINE 选引擎，默认 bing，失败降级；-fake 时走假环境）
  web_fetch    受控 HTTPS 抓取（仅 https + 限长 + 超时）
  list_dir     工作区内列目录
  read_file    工作区内读文件
  write_file   工作区内写文件（Guard: ASK）
  delete_file  工作区内删文件（Guard: ASK，高风险）
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .errors import ToolError, ToolValidationError, WorkspaceBoundaryError
from .fake_backend import FakeWebBackend

__all__ = [
    "ToolError", "ToolValidationError", "WorkspaceBoundaryError",
    "ToolContext", "WebSearchTool", "WebFetchTool", "ListDirectoryTool",
    "ReadFileTool", "WriteFileTool", "DeleteFileTool",
    "TOOL_CATALOG", "TOOL_BY_NAME", "ALL_TOOLS", "TOOL_DESC_TOKENS",
    "FAKE_TOOL_LATENCY_MS", "tool_summary",
]


@dataclass(frozen=True)
class ToolContext:
    """工具执行上下文：工作区根 + 联网开关 + 假环境后端 + 资源限额。"""

    workspace_root: Path
    fake: bool = False
    fake_backend: FakeWebBackend | None = None
    timeout_seconds: float = 15.0
    max_output_bytes: int = 128 * 1024

    def __post_init__(self) -> None:
        if not self.workspace_root.is_absolute():
            raise ValueError("workspace_root must be absolute")
        if self.fake and self.fake_backend is None:
            raise ValueError("fake_backend is required when fake=True")

    def resolve_in_workspace(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = self.workspace_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.workspace_root.resolve()):
            raise WorkspaceBoundaryError(raw_path)
        return resolved


# --------------------------------------------------------------------- 工具实现

class WebSearchTool:
    """联网搜索：LIVE 走 HARNESS_BENCH_SEARCH_ENGINE 指定的引擎（默认 bing，
    请求失败或解析不到结果时自动降级到其余引擎；均无 API Key），-fake 走假环境。"""

    @property
    def name(self) -> str:
        return "web_search"

    def validate_arguments(self, arguments: dict) -> dict:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ToolValidationError("web_search requires a non-empty 'query' string")
        return {"query": query.strip()}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        if context.fake:
            time.sleep(0.4)  # 模拟一次真实搜索的网络往返
            return context.fake_backend.search(validated["query"])
        return _real_search(validated["query"], context.timeout_seconds, context.max_output_bytes)


class WebFetchTool:
    """受控 HTTPS 抓取（WebFetchTool，同步版）。"""

    @property
    def name(self) -> str:
        return "web_fetch"

    def validate_arguments(self, arguments: dict) -> dict:
        url = arguments.get("url")
        if not isinstance(url, str) or not url:
            raise ToolValidationError("web_fetch requires a 'url' string")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ToolValidationError("Only valid HTTPS URLs are allowed")
        return {"url": url}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        if context.fake:
            time.sleep(0.3)  # 模拟一次真实抓取的网络往返
            return context.fake_backend.fetch(validated["url"])
        return _fetch_text(validated["url"], context.timeout_seconds, context.max_output_bytes)


class ListDirectoryTool:
    @property
    def name(self) -> str:
        return "list_dir"

    def validate_arguments(self, arguments: dict) -> dict:
        path = arguments.get("path", ".")
        if not isinstance(path, str) or not path:
            raise ToolValidationError("list_dir requires a 'path' string")
        return {"path": path}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        target = context.resolve_in_workspace(validated["path"])
        if not target.is_dir():
            raise ToolError(f"not a directory: {validated['path']}")
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        time.sleep(0.015)
        return "\n".join(entries) if entries else "(empty directory)"


class ReadFileTool:
    @property
    def name(self) -> str:
        return "read_file"

    def validate_arguments(self, arguments: dict) -> dict:
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            raise ToolValidationError("read_file requires a 'path' string")
        return {"path": path}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        target = context.resolve_in_workspace(validated["path"])
        if not target.is_file():
            raise ToolError(f"file not found: {validated['path']}")
        time.sleep(0.025)
        text = target.read_text(encoding="utf-8", errors="replace")
        limit = context.max_output_bytes
        return text[:limit] + ("\n[output truncated]" if len(text) > limit else "")


class WriteFileTool:
    @property
    def name(self) -> str:
        return "write_file"

    def validate_arguments(self, arguments: dict) -> dict:
        path = arguments.get("path")
        content = arguments.get("content")
        if not isinstance(path, str) or not path:
            raise ToolValidationError("write_file requires a 'path' string")
        if not isinstance(content, str):
            raise ToolValidationError("write_file requires 'content' to be a string")
        return {"path": path, "content": content}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        target = context.resolve_in_workspace(validated["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(0.045)
        target.write_text(validated["content"], encoding="utf-8")
        return f"wrote {len(validated['content'])} chars to {validated['path']}"


class DeleteFileTool:
    @property
    def name(self) -> str:
        return "delete_file"

    def validate_arguments(self, arguments: dict) -> dict:
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            raise ToolValidationError("delete_file requires a 'path' string")
        return {"path": path}

    def run(self, arguments: dict, context: ToolContext) -> str:
        validated = self.validate_arguments(arguments)
        target = context.resolve_in_workspace(validated["path"])
        if not target.is_file():
            raise ToolError(f"file not found: {validated['path']}")
        time.sleep(0.035)
        target.unlink()
        return f"deleted {validated['path']}"


# --------------------------------------------------------------------- 目录注册

TOOL_CATALOG: tuple = (
    WebSearchTool(),
    WebFetchTool(),
    ListDirectoryTool(),
    ReadFileTool(),
    WriteFileTool(),
    DeleteFileTool(),
)
TOOL_BY_NAME: dict[str, object] = {t.name: t for t in TOOL_CATALOG}
ALL_TOOLS: int = len(TOOL_CATALOG)

#: 每个工具的描述 token 开销与 -fake 模拟延迟（毫秒），供延迟模型与实验计量使用
TOOL_DESC_TOKENS: dict[str, int] = {
    "web_search": 30,
    "web_fetch": 30,
    "list_dir": 20,
    "read_file": 26,
    "write_file": 28,
    "delete_file": 26,
}
FAKE_TOOL_LATENCY_MS: dict[str, int] = {
    "web_search": 400,
    "web_fetch": 300,
    "list_dir": 15,
    "read_file": 25,
    "write_file": 45,
    "delete_file": 35,
}


def tool_summary(name: str) -> str:
    """生成暴露给模型的工具描述文本（LIVE 模式注入 system prompt）。"""
    docs = {
        "web_search": "web_search(query): 联网搜索，返回标题/链接/摘要列表",
        "web_fetch": "web_fetch(url): 抓取 HTTPS 文本资源（仅 https，限长）",
        "list_dir": "list_dir(path): 列出工作区内目录内容",
        "read_file": "read_file(path): 读取工作区内文本文件",
        "write_file": "write_file(path, content): 写入工作区内文件（需审批）",
        "delete_file": "delete_file(path): 删除工作区内文件（需审批，高风险）",
    }
    return docs[name]


# --------------------------------------------------------------------- 真实联网实现

_BING_URL = "https://www.bing.com/search?q="
_DDG_URL = "https://html.duckduckgo.com/html/?q="
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) mini-harness-bench/1.0"
_TIMEOUT_SECONDS = 10.0

#: 搜索引擎清单与默认值（HARNESS_BENCH_SEARCH_ENGINE 可指定其一）
_SEARCH_ENGINES: tuple[str, ...] = ("bing", "ddg")
DEFAULT_SEARCH_ENGINE = "bing"


def _search_engine_chain() -> list[str]:
    """搜索引擎链：HARNESS_BENCH_SEARCH_ENGINE 指定首选（默认 bing），其余按序兑底。

    取值不区分大小写并容忍首尾空白；非法值回退默认 bing。
    """
    preferred = (os.environ.get("HARNESS_BENCH_SEARCH_ENGINE", "")
                 .strip().lower() or DEFAULT_SEARCH_ENGINE)
    if preferred not in _SEARCH_ENGINES:
        preferred = DEFAULT_SEARCH_ENGINE
    return [preferred] + [e for e in _SEARCH_ENGINES if e != preferred]


def _real_search(query: str, timeout: float, limit: int) -> str:
    """真实联网搜索：首选引擎由 HARNESS_BENCH_SEARCH_ENGINE 指定（默认 bing），
    请求失败或解析不到结果时自动降级到链上的其余引擎。无需 API Key。"""
    errors: list[str] = []
    for engine in _search_engine_chain():
        try:
            results = _search_with(engine, query, limit)
            if not results:
                raise RuntimeError("no results parsed")
        except Exception as exc:  # 单引擎失败须降级而非中断
            errors.append(f"{engine}: {exc}")
            continue
        lines = [f"[web_search:{engine}] query: {query!r} ({len(results)} results)"]
        for i, (href, title, snippet) in enumerate(results[:5], 1):
            lines.append(f"{i}. {title}\n   {href}\n   {snippet}")
        return "\n".join(lines)
    return f"[web_search:failed] query: {query!r} (" + "; ".join(errors) + ")"


def _search_with(engine: str, query: str, limit: int) -> list[tuple[str, str, str]]:
    """按引擎抓取并解析一次搜索，返回 (链接, 标题, 摘要) 列表。"""
    if engine == "bing":
        html = _http_get(_BING_URL + _urlencode_query(query) + "&count=10", limit * 4)
        return _parse_bing(html)
    html = _http_get(_DDG_URL + _urlencode_query(query), limit * 4)
    return _parse_ddg(html)


def _http_get(url: str, limit: int) -> str:
    """受控 GET：遵循 HTTPS_PROXY/HTTP_PROXY 环境变量（urllib 默认行为）。"""
    request = Request(url, headers={"User-Agent": _UA, "Accept-Language": "zh-CN,zh;q=0.9"})
    with urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
        return response.read(limit + 1).decode("utf-8", errors="replace")


_TAG_RE = re.compile(r"<[^>]+>")
_BING_BLOCK_RE = re.compile(r'<li class="b_algo".*?</li>', re.S)
_BING_LINK_RE = re.compile(r'<h2[^>]*><a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_BING_SNIPPET_RE = re.compile(r'<p[^>]*>(.*?)</p>', re.S)
_DDG_LINK_RE = re.compile(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_DDG_SNIPPET_RE = re.compile(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', re.S)


def _parse_bing(html: str) -> list[tuple[str, str, str]]:
    results: list[tuple[str, str, str]] = []
    for block in _BING_BLOCK_RE.findall(html):
        link = _BING_LINK_RE.search(block)
        if not link:
            continue
        snippet_m = _BING_SNIPPET_RE.search(block)
        snippet = _TAG_RE.sub("", snippet_m.group(1)).strip() if snippet_m else ""
        results.append((link.group(1), _TAG_RE.sub("", link.group(2)).strip(), snippet))
    return results


def _parse_ddg(html: str) -> list[tuple[str, str, str]]:
    links = _DDG_LINK_RE.findall(html)
    snippets = _DDG_SNIPPET_RE.findall(html)
    out = []
    for i, (href, title) in enumerate(links):
        snippet = _TAG_RE.sub("", snippets[i]).strip() if i < len(snippets) else ""
        out.append((href, _TAG_RE.sub("", title).strip(), snippet))
    return out


def _urlencode_query(query: str) -> str:
    from urllib.parse import quote_plus

    return quote_plus(query)


def _fetch_text(url: str, timeout: float, limit: int) -> str:
    """真实 HTTPS 抓取（受控抓取规则）。"""
    request = Request(
        url,
        headers={"User-Agent": "MiniHarnessBench/1.0 (+controlled fetch)"},
    )
    with urlopen(request, timeout=timeout) as response:
        body = response.read(limit + 1)
    truncated = len(body) > limit
    text = body[:limit].decode("utf-8", errors="replace")
    return f"{text}\n[output truncated]" if truncated else text
