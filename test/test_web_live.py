"""真实联网冒烟测试：Bing 搜索 + 受控 HTTPS 抓取。

网络不可达时自动跳过（skipUnless 守卫），不因离线环境误报失败。
"""

from __future__ import annotations

import socket
import unittest
from pathlib import Path

from harness.tools import ToolContext, WebFetchTool, WebSearchTool, _real_search


def _net_reachable() -> bool:
    try:
        with socket.create_connection(("www.bing.com", 443), timeout=5):
            return True
    except OSError:
        return False


@unittest.skipUnless(_net_reachable(), "network unreachable: skip live smoke tests")
class WebLiveSmokeTest(unittest.TestCase):

    def setUp(self) -> None:
        self.ctx = ToolContext(workspace_root=Path(".").resolve(), fake=False)

    def test_real_search_returns_results(self) -> None:
        out = _real_search("Python unittest tutorial", 15.0, 128 * 1024)
        self.assertIn("[web_search:", out)
        self.assertIn("https://", out)

    def test_real_fetch_https(self) -> None:
        out = WebFetchTool().run({"url": "https://learn.microsoft.com/zh-cn/"}, self.ctx)
        self.assertGreater(len(out), 100)


if __name__ == "__main__":
    unittest.main()
