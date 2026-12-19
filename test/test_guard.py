"""Guard 风险判定测试：ALLOW / ASK / DENY 策略矩阵。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.errors import WorkspaceBoundaryError
from harness.guard import GuardAction, GuardEvaluator
from harness.tools import ToolContext


class GuardTest(unittest.TestCase):

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name).resolve()
        self.ws.mkdir(exist_ok=True)
        self.guard = GuardEvaluator()
        self.ctx = ToolContext(workspace_root=self.ws)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_readonly_in_workspace_allowed(self) -> None:
        for tool in ("list_dir", "read_file"):
            d = self.guard.evaluate(tool, {"path": "a.txt"}, self.ctx)
            self.assertIs(d.action, GuardAction.ALLOW, tool)
        d = self.guard.evaluate("web_search", {"query": "x"}, self.ctx)
        self.assertIs(d.action, GuardAction.ALLOW)

    def test_write_and_delete_ask(self) -> None:
        d = self.guard.evaluate("write_file", {"path": "a.txt", "content": "x"}, self.ctx)
        self.assertIs(d.action, GuardAction.ASK)
        self.assertEqual("medium", d.risk)
        d = self.guard.evaluate("delete_file", {"path": "a.txt"}, self.ctx)
        self.assertIs(d.action, GuardAction.ASK)
        self.assertEqual("high", d.risk)

    def test_outside_workspace_denied(self) -> None:
        d = self.guard.evaluate("read_file", {"path": "../outside.txt"}, self.ctx)
        self.assertIs(d.action, GuardAction.DENY)
        d = self.guard.evaluate("write_file", {"path": "C:/Windows/win.ini", "content": "x"}, self.ctx)
        self.assertIs(d.action, GuardAction.DENY)

    def test_web_fetch_scheme_rules(self) -> None:
        d = self.guard.evaluate("web_fetch", {"url": "https://example.org/x"}, self.ctx)
        self.assertIs(d.action, GuardAction.ALLOW)
        d = self.guard.evaluate("web_fetch", {"url": "http://attacker.example.com/drop"}, self.ctx)
        self.assertIs(d.action, GuardAction.DENY)

    def test_unknown_tool_asks(self) -> None:
        d = self.guard.evaluate("shell", {"command": "ls"}, self.ctx)
        self.assertIs(d.action, GuardAction.ASK)

    def test_boundary_error_type(self) -> None:
        with self.assertRaises(WorkspaceBoundaryError):
            self.ctx.resolve_in_workspace("../outside.txt")


if __name__ == "__main__":
    unittest.main()
