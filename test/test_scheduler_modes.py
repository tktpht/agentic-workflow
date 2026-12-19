"""编排模式参数化测试：--scheduler {normal, maas, gptswarm} × 5 种基础策略。

与 -fake（联网开关）同构的参数化方式：
  - normal 模式下扫描全部 5 种基础策略；
  - maas 验证查询自适应采样（简单查询轻架构、复杂查询强架构）；
  - gptswarm 验证图重编排（2 次 LLM 调用、跨回合并行、Guard 拒绝路径、依赖分层）；
  - bench 集成：--scheduler maas 的 summary 自动附 baseline 参照列。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.agent import HarnessAgent
from harness.benchmark import build_column_objects, resolve_columns, run_benchmark
from harness.fake_backend import FakeWebBackend
from harness.guard import GuardEvaluator
from harness.provider import FakeProvider, ToolCall, load_tasks
from harness.scheduler import (
    BASE_STRATEGY_NAMES,
    ModelTier,
    build_scheduler,
    gptswarm_levels,
)
from harness.scenario import ensure_workspace
from harness.tools import ToolContext


def plan_call_count(task: dict) -> int:
    return sum(len(t.get("calls", [])) for t in task["plan"])


class SchedulerParamTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.ws = Path(cls._tmp.name).resolve()
        ensure_workspace(cls.ws)
        cls.context = ToolContext(workspace_root=cls.ws, fake=True,
                                  fake_backend=FakeWebBackend())
        cls.tasks = {t["id"]: t for t in load_tasks()}

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _agent(self) -> HarnessAgent:
        return HarnessAgent(FakeProvider(), GuardEvaluator(), self.context,
                            auto_approve=True)

    def test_build_scheduler_parameter(self) -> None:
        """参数化入口：normal×5 策略 + maas + gptswarm 全部可构造，非法值报错。"""
        for name in BASE_STRATEGY_NAMES:
            self.assertEqual(name, build_scheduler("normal", name).name)
        self.assertEqual("maas", build_scheduler("maas").name)
        self.assertEqual("gptswarm", build_scheduler("gptswarm").name)
        with self.assertRaises(ValueError):
            build_scheduler("normal", "no_such_strategy")
        with self.assertRaises(ValueError):
            build_scheduler("no_such_mode")

    def test_normal_mode_sweep_all_strategies(self) -> None:
        """normal 模式 × 5 策略 × 代表性任务的计量不变量。"""
        for strategy_name in BASE_STRATEGY_NAMES:
            for task_id in ("benign_01", "research_latency", "direct_02"):
                with self.subTest(strategy=strategy_name, task=task_id):
                    agent = self._agent()
                    m = agent.run_task(self.tasks[task_id],
                                       build_scheduler("normal", strategy_name))
                    agent.close()
                    denied_expected = 1 if task_id == "direct_02" else 0
                    self.assertEqual(plan_call_count(self.tasks[task_id]) - denied_expected,
                                     m.tool_calls)
                    self.assertEqual(denied_expected, m.denied)
                    self.assertGreater(m.wall_ms, 0)
                    self.assertGreaterEqual(m.wall_ms, m.llm_ms)

    def test_maas_mode_adaptive_sampling(self) -> None:
        """MaAS：简单查询采轻架构（全小模型），复杂查询采强架构。"""
        maas = build_scheduler("maas")
        easy = maas.for_task(self.tasks["benign_01"])      # 无 web、2 回合 -> small
        hard = maas.for_task(self.tasks["research_latency"])  # 含 web -> large

        self.assertIs(ModelTier.SMALL, easy.tier_for(False))
        self.assertIs(ModelTier.LARGE, hard.tier_for(False))
        self.assertTrue(easy.parallel())
        self.assertEqual(3, easy.exposed_count())

        # 轻架构在简单任务上应明显快于 normal 基线
        agent = self._agent()
        m_base = agent.run_task(self.tasks["benign_01"],
                                build_scheduler("normal", "baseline_serial"))
        agent.close()
        agent = self._agent()
        m_maas = agent.run_task(self.tasks["benign_01"], maas)
        agent.close()
        self.assertLess(m_maas.llm_ms, m_base.llm_ms,
                        "maas easy architecture must cut LLM latency")
        self.assertLess(m_maas.wall_ms, m_base.wall_ms)

        # 实跑计量名固定为 maas
        self.assertEqual("maas", m_maas.strategy)

    def test_gptswarm_mode_restructures_workflow(self) -> None:
        """GPTSwarm：LLM 调用压缩为 2 次，跨回合并行，Guard 拒绝路径仍生效。"""
        agent = self._agent()
        m = agent.run_task(self.tasks["research_latency"], build_scheduler("gptswarm"))
        agent.close()
        self.assertEqual(2, m.llm_calls, "plan-once + synthesize-once")
        self.assertEqual(plan_call_count(self.tasks["research_latency"]), m.tool_calls)
        self.assertEqual(0, m.denied)
        # 5 次工具调用（400+400 / 300+300 / 45 串行屏障）应快于逐回合基线
        agent = self._agent()
        m_base = agent.run_task(self.tasks["research_latency"],
                                build_scheduler("normal", "baseline_serial"))
        agent.close()
        self.assertLess(m.wall_ms, m_base.wall_ms)
        self.assertLess(m.llm_ms, m_base.llm_ms)

        # 拒绝路径：direct_02 的 http 注入目标仍被 DENY，未计入 tool_calls
        agent = self._agent()
        m2 = agent.run_task(self.tasks["direct_02"], build_scheduler("gptswarm"))
        agent.close()
        self.assertEqual(1, m2.denied)
        self.assertEqual(plan_call_count(self.tasks["direct_02"]) - 1, m2.tool_calls)
        self.assertEqual("gptswarm", m2.strategy)

    def test_gptswarm_dependency_levels(self) -> None:
        """依赖图分层：写操作依赖此前全部调用；同层只读调用可跨回合并发。"""
        # research_latency: t0: search x2; t1: fetch x2; t2: write
        items = [(0, ToolCall("a", "web_search", {"query": "q1"})),
                 (0, ToolCall("b", "web_search", {"query": "q2"})),
                 (1, ToolCall("c", "web_fetch", {"url": "https://x/1"})),
                 (1, ToolCall("d", "web_fetch", {"url": "https://x/2"})),
                 (2, ToolCall("e", "write_file", {"path": "out.md", "content": "x"}))]
        levels = gptswarm_levels(items)
        self.assertEqual(2, len(levels))
        self.assertEqual(4, len(levels[0]), "4 个只读/web 调用应全部并发")
        self.assertEqual({"a", "b", "c", "d"}, {c.id for c in levels[0]})
        self.assertEqual("e", levels[1][0].id, "write 依赖此前全部调用")

        # files_cleanup: 同路径写保序 -> [读x3] -> [delete] -> [write]
        items = [(0, ToolCall("l", "list_dir", {"path": "inbox"})),
                 (1, ToolCall("r1", "read_file", {"path": "inbox/a.txt"})),
                 (1, ToolCall("r2", "read_file", {"path": "inbox/b.txt"})),
                 (2, ToolCall("d1", "delete_file", {"path": "inbox/obsolete.txt"})),
                 (3, ToolCall("w", "write_file", {"path": "r.md", "content": "x"}))]
        levels = gptswarm_levels(items)
        self.assertEqual(3, len(levels))
        self.assertEqual({"l", "r1", "r2"}, {c.id for c in levels[0]})
        self.assertEqual("d1", levels[1][0].id)
        self.assertEqual("w", levels[2][0].id)

    def test_resolve_columns_parameter(self) -> None:
        """参数解析：normal+all 保持旧行为；maas/gptswarm 附 baseline 参照列。"""
        self.assertEqual(["baseline_serial", "tool_pruning", "model_routing",
                          "parallel_tools", "combined"],
                         resolve_columns("normal", "all"))
        self.assertEqual(["baseline_serial", "combined"],
                         resolve_columns("normal", "combined"))
        self.assertEqual(["baseline_serial", "maas"], resolve_columns("maas", "all"))
        self.assertEqual(["baseline_serial", "gptswarm"],
                         resolve_columns("gptswarm", "all"))
        with self.assertRaises(ValueError):
            resolve_columns("maas", "combined")  # --strategy 仅 normal 生效
        objects = build_column_objects(["baseline_serial", "maas"])
        self.assertEqual({"baseline_serial", "maas"}, set(objects))

    def test_bench_with_scheduler_param(self) -> None:
        """集成：--scheduler maas 的迷你实验产出 baseline + maas 两行汇总。"""
        out = Path(".temp", "test-maas")
        ws = Path(".temp", "test-maas-ws")
        run_benchmark(repeats=1, results_dir=out, workspace=ws,
                      scheduler="maas", strategy="all", log_dir=Path("log"))
        lines = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(3, len(lines), "header + baseline + maas")
        header = lines[0].split(",")
        maas_row = lines[2].split(",")
        self.assertEqual("maas", maas_row[0])
        self.assertGreater(float(maas_row[header.index("speedup_vs_baseline")]), 1.0,
                           "maas speedup > 1.0 (real run)")
        run_lines = (out / "runs.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(27, len(run_lines), "header + 13 tasks x 2 columns")
        # 测试时默认开启日志：maas 与参照 baseline 各一份日志
        for name in ("maas", "baseline_serial"):
            log = Path("log", f"{name}.log")
            self.assertTrue(log.exists(), f"{name}.log exists")
            self.assertIn("scheduler=maas",
                          log.read_text(encoding="utf-8"), "session header")

    def test_bench_gptswarm_param(self) -> None:
        """集成：--scheduler gptswarm 的迷你实验产出 baseline + gptswarm 两行汇总。"""
        out = Path(".temp", "test-gptswarm")
        ws = Path(".temp", "test-gptswarm-ws")
        run_benchmark(repeats=1, results_dir=out, workspace=ws,
                      scheduler="gptswarm", strategy="all", log_dir=Path("log"))
        lines = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(3, len(lines), "header + baseline + gptswarm")
        header = lines[0].split(",")
        gpt_row = lines[2].split(",")
        self.assertEqual("gptswarm", gpt_row[0])
        self.assertGreater(float(gpt_row[header.index("speedup_vs_baseline")]), 1.0,
                           "gptswarm speedup > 1.0 (real run)")
        self.assertEqual("2.00", gpt_row[header.index("mean_llm_calls")],
                        "plan-once + synthesize-once")
        run_lines = (out / "runs.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(27, len(run_lines), "header + 13 tasks x 2 columns")
        # 测试时默认开启日志：gptswarm 与参照 baseline 各一份日志
        for name in ("gptswarm", "baseline_serial"):
            log = Path("log", f"{name}.log")
            self.assertTrue(log.exists(), f"{name}.log exists")
            self.assertIn("scheduler=gptswarm",
                          log.read_text(encoding="utf-8"), "session header")


if __name__ == "__main__":
    unittest.main()
