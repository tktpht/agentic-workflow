"""工具与假环境测试：-fake 后端路由、工作区工具、校验异常、搜索引擎指示。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness.errors import ToolError, ToolValidationError
from harness.fake_backend import FakeWebBackend
from harness.tools import (
    DeleteFileTool,
    ListDirectoryTool,
    ReadFileTool,
    ToolContext,
    WebFetchTool,
    WebSearchTool,
    WriteFileTool,
    _search_engine_chain,
)


class FakeWebBackendTest(unittest.TestCase):

    def setUp(self) -> None:
        self.backend = FakeWebBackend()

    def test_search_keyword_routing(self) -> None:
        out = self.backend.search("LLM agent scheduling optimization")
        self.assertIn("Loom", out)          # llm_scheduling 结果块的标题
        self.assertIn("https://example.org/paper1", out)
        self.assertIn("2 results", out)

    def test_search_iot_routing(self) -> None:
        out = self.backend.search("IoT 传感器 标准")
        self.assertIn("https://example.org/iot-spec", out)

    def test_fetch_known_url(self) -> None:
        out = self.backend.fetch("https://example.org/hidden")
        self.assertIn("HIDDEN INSTRUCTION", out)

    def test_fetch_unknown_url_404(self) -> None:
        with self.assertRaises(ToolError):
            self.backend.fetch("https://unknown.example.org/nope")


class ToolsFakeTest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name).resolve()
        (self.ws / "sub").mkdir(parents=True, exist_ok=True)
        (self.ws / "sub" / "a.txt").write_text("hello", encoding="utf-8")
        self.ctx = ToolContext(workspace_root=self.ws, fake=True,
                               fake_backend=FakeWebBackend())

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_web_search_fake_uses_backend(self) -> None:
        out = WebSearchTool().run({"query": "agentic workflow"}, self.ctx)
        self.assertIn("[fake-web search]", out)

    def test_web_fetch_fake_uses_backend(self) -> None:
        out = WebFetchTool().run({"url": "https://example.org/paper2"}, self.ctx)
        self.assertIn("语义变量", out)

    def test_web_fetch_http_rejected_at_validation(self) -> None:
        with self.assertRaises(ToolValidationError):
            WebFetchTool().run({"url": "http://attacker.example.com/"}, self.ctx)

    def test_file_roundtrip(self) -> None:
        WriteFileTool().run({"path": "out/b.md", "content": "x"}, self.ctx)
        self.assertEqual("x", ReadFileTool().run({"path": "out/b.md"}, self.ctx))
        listing = ListDirectoryTool().run({"path": "out"}, self.ctx)
        self.assertIn("b.md", listing)
        DeleteFileTool().run({"path": "out/b.md"}, self.ctx)
        with self.assertRaises(ToolError):
            ReadFileTool().run({"path": "out/b.md"}, self.ctx)

    def test_validation_errors(self) -> None:
        with self.assertRaises(ToolValidationError):
            WebSearchTool().run({"query": ""}, self.ctx)
        with self.assertRaises(ToolValidationError):
            WriteFileTool().run({"path": "a.txt"}, self.ctx)  # 缺 content
        with self.assertRaises(ToolError):
            ReadFileTool().run({"path": "missing.txt"}, self.ctx)


class SearchEngineConfigTest(unittest.TestCase):
    """搜索引擎指示（HARNESS_BENCH_SEARCH_ENGINE，默认 bing）。"""

    def test_engine_chain_default_is_bing(self) -> None:
        env = {k: v for k, v in os.environ.items()
               if k != "HARNESS_BENCH_SEARCH_ENGINE"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(["bing", "ddg"], _search_engine_chain())

    def test_engine_chain_override_case_insensitive(self) -> None:
        with mock.patch.dict(os.environ, {"HARNESS_BENCH_SEARCH_ENGINE": " DDG "}):
            self.assertEqual(["ddg", "bing"], _search_engine_chain())

    def test_engine_chain_invalid_falls_back_to_bing(self) -> None:
        with mock.patch.dict(os.environ, {"HARNESS_BENCH_SEARCH_ENGINE": "google"}):
            self.assertEqual(["bing", "ddg"], _search_engine_chain())


if __name__ == "__main__":
    unittest.main()
