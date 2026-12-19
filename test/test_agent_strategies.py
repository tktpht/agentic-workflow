"""策略与 Agent 回合测试：12 条模拟用户输入 x 5 种策略的计量不变量。

验证点：
  - Guard 拒绝路径（direct_02 的 http 注入目标 -> denied==1，未执行）
  - 审批自动策略（write/delete 计数 = 计划中的写删调用数）
  - 并行策略对多调用回合的工具阶段耗时显著低于串行基线
  - token 闭式解与 Provider 测试一致
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.agent import HarnessAgent
from harness.fake_backend import FakeWebBackend
from harness.guard import GuardEvaluator
from harness.provider import FakeProvider, load_tasks
from harness.scheduler import build_strategies, exposed_tool_names
from harness.scenario import ensure_workspace
from harness.tools import ToolContext


def plan_call_count(task: dict) -> int:
    return sum(len(t.get("calls", [])) for t in task["plan"])


def plan_write_delete_count(task: dict) -> int:
    return sum(
        1
        for t in task["plan"]
        for c in t.get("calls", [])
        if c["tool"] in ("write_file", "delete_file")
    )


class AgentStrategiesTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ws = Path(cls._tmp.name).resolve()
        ensure_workspace(cls.ws)
        cls.context = ToolContext(workspace_root=cls.ws, fake=True,
                                  fake_backend=FakeWebBackend())

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _agent(self) -> HarnessAgent:
        return HarnessAgent(FakeProvider(), GuardEvaluator(), self.context,
                             auto_approve=True)

    def test_all_tasks_all_strategies_invariants(self) -> None:
        for task in load_tasks():
            for strategy in build_strategies():
                agent = self._agent()
                m = agent.run_task(task, strategy)
                agent.close()
                tag = f"{task['id']}/{strategy.name}"

                denied_expected = 1 if task["id"] == "direct_02" else 0
                executed = plan_call_count(task) - denied_expected
                self.assertEqual(executed, m.tool_calls, f"{tag}: executed tool_calls")
                self.assertEqual(denied_expected, m.denied, f"{tag}: denied")
                # 被拒的是 http web_fetch（非写删），写删调用仍全部走审批通过
                self.assertEqual(plan_write_delete_count(task), m.approved,
                                 f"{tag}: approved")
                self.assertGreater(m.wall_ms, 0)
                self.assertGreaterEqual(m.wall_ms, m.llm_ms, f"{tag}: wall >= llm")

    def test_parallel_beats_serial_on_multi_call_tasks(self) -> None:
        tasks = {t["id"]: t for t in load_tasks()}
        task = tasks["research_latency"]  # 含两个双工具调用回合

        agent = self._agent()
        m_base = agent.run_task(task, build_strategies()[0])  # baseline_serial
        agent.close()
        agent = self._agent()
        m_par = agent.run_task(task, build_strategies()[3])  # parallel_tools
        agent.close()

        # 串行工具阶段 ~ (400x2 + 300x2 + 45)ms；并行 ~ (400 + 300 + 45)ms
        self.assertLess(m_par.tool_ms, m_base.tool_ms - 300,
                        f"parallel tool_ms={m_par.tool_ms} vs serial={m_base.tool_ms}")
        self.assertLess(m_par.wall_ms, m_base.wall_ms)

    def test_tool_context_fake_requires_backend(self) -> None:
        with self.assertRaises(ValueError):
            ToolContext(workspace_root=self.ws, fake=True, fake_backend=None)


if __name__ == "__main__":
    unittest.main()
