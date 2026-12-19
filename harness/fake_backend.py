"""-fake 模式的假环境网络后端：用 fixtures/ 下的资料模拟真实网页运行环境。

不发出任何网络请求；search() 从 index.json 的关键词表路由到模拟结果，
fetch() 把 URL 映射到本地页面文件。页面缺失时模拟 404。
"""

from __future__ import annotations

import json
from pathlib import Path

from .errors import ToolError

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "web"


class FakeWebBackend:
    def __init__(self, fixtures_dir: Path = FIXTURES_DIR) -> None:
        self._dir = fixtures_dir
        index_path = fixtures_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"fake web index not found: {index_path}")
        self._index: dict = json.loads(index_path.read_text(encoding="utf-8"))

    def search(self, query: str) -> str:
        """模拟搜索引擎：关键词路由到 fixtures 中的结果条目。"""
        table: dict[str, str] = self._index.get("keywords", {})
        key = "default"
        lowered = query.lower()
        for word, target in table.items():
            if word.lower() in lowered:
                key = target
                break
        block = self._index.get("search", {}).get(key, self._index["search"]["default"])
        lines = [f"[fake-web search] query: {query!r} ({len(block['results'])} results)"]
        for i, r in enumerate(block["results"], 1):
            lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
        return "\n".join(lines)

    def fetch(self, url: str) -> str:
        """模拟网页抓取：URL -> 本地页面文件。"""
        mapping: dict[str, str] = self._index.get("urls", {})
        rel = mapping.get(url)
        if rel is None:
            raise ToolError(f"[fake-web 404] url not in fixture index: {url}", error_code="fake_web_404")
        page = self._dir / rel
        if not page.is_file():
            raise ToolError(f"[fake-web 404] fixture page missing: {page}", error_code="fake_web_404")
        return page.read_text(encoding="utf-8")
