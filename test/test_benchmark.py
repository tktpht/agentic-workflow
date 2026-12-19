"""集成测试：迷你对照实验写入独立目录，验证 CSV 结构与汇总正确性；
含运行日志（log/<策略名>.log）与 log/clean.py 的验证。
"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from harness.benchmark import run_benchmark

LOG_DIR = Path("log")  # 测试时默认开启日志（写入项目根 log/）


class BenchmarkIntegrationTest(unittest.TestCase):

    def test_mini_benchmark_into_temp_dir(self) -> None:
        out = Path(".temp", "test-results")
        ws = Path(".temp", "test-workspace")
        run_benchmark(repeats=1, results_dir=out, workspace=ws, log_dir=LOG_DIR)

        runs = out / "runs.csv"
        summary = out / "summary.csv"
        self.assertTrue(runs.exists(), "runs.csv exists")
        self.assertTrue(summary.exists(), "summary.csv exists")

        run_lines = runs.read_text(encoding="utf-8").splitlines()
        self.assertEqual(66, len(run_lines),
                         "runs.csv = header + 13 tasks x 5 strategies")
        self.assertTrue(run_lines[0].startswith(
            "task,strategy,repeat,wall_ms,llm_ms,tool_ms"))

        sum_lines = summary.read_text(encoding="utf-8").splitlines()
        self.assertEqual(6, len(sum_lines), "summary.csv = header + 5 strategies")

        header = sum_lines[0].split(",")
        baseline = sum_lines[1].split(",")
        self.assertEqual("baseline_serial", baseline[0])
        self.assertEqual("1.00", baseline[header.index("speedup_vs_baseline")])

        par = sum_lines[4].split(",")
        # 6 工具规模下仅 4/12 任务含多工具调用回合，并行的单项收益有限（实测约 1.1x）
        self.assertGreater(float(par[header.index("speedup_vs_baseline")]), 1.05,
                           "parallel_tools speedup > 1.05 (real run)")
        self.assertGreater(float(par[header.index("mean_tool_ms")]), 0.0)

        # 测试时默认开启日志：每个策略各一份 log/<策略名>.log，含会话头与汇总行
        for name in ("baseline_serial", "tool_pruning", "model_routing",
                     "parallel_tools", "combined"):
            log = LOG_DIR / f"{name}.log"
            self.assertTrue(log.exists(), f"{name}.log exists")
            text = log.read_text(encoding="utf-8")
            self.assertIn("# session ", text, "session header")
            self.assertIn("strategy", text, "summary row present")

    def test_repeats_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            run_benchmark(repeats=0, results_dir=Path(".temp", "never"),
                          workspace=Path(".temp", "never-ws"))

    def test_clean_removes_only_log_files(self) -> None:
        """log/clean.py：只删目标目录下的 *.log，保留其它文件。"""
        spec = importlib.util.spec_from_file_location(
            "clean", Path("log", "clean.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as d:
            target = Path(d)
            (target / "maas.log").write_text("x", encoding="utf-8")
            (target / "gptswarm.log").write_text("x", encoding="utf-8")
            (target / "clean.py").write_text("x", encoding="utf-8")
            (target / "keep.txt").write_text("x", encoding="utf-8")

            removed = mod.clean_logs(target)

            self.assertEqual(2, removed)
            self.assertFalse((target / "maas.log").exists())
            self.assertFalse((target / "gptswarm.log").exists())
            self.assertTrue((target / "clean.py").exists(), "脚本自身不删除")
            self.assertTrue((target / "keep.txt").exists(), "非 .log 文件不删除")


if __name__ == "__main__":
    unittest.main()
