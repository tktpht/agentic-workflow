"""任务集与 Provider 测试：脚本计划结构、token 闭式解、延迟模型一致性。

闭式解（与延迟模型一致）：
  llm_calls  = len(plan) + (0 if 末回合 calls 为空 else 1)
  tokens_in  = Σ_i (350 + 暴露工具描述 token + 70 x i)，i 为回合序号
  tokens_out = Σ (48 + 30 x 该回合调用数)，最终答案回合 80
"""

from __future__ import annotations

import unittest

from harness.provider import FakeProvider, load_tasks
from harness.scheduler import build_strategies, exposed_tool_names
from harness.sim import CostModel, ModelTier, llm_latency_ms
from harness.tools import TOOL_DESC_TOKENS


def expected_llm_calls(task: dict) -> int:
    plan = task["plan"]
    extra = 0 if (plan and not plan[-1].get("calls")) else 1
    return len(plan) + extra


def expected_tokens(task: dict, exposed: list[str]) -> tuple[int, int]:
    desc = sum(TOOL_DESC_TOKENS[n] for n in exposed)
    tin = tout = 0
    for i, turn in enumerate(task["plan"]):
        tin += CostModel.SYSTEM_PROMPT_TOKENS + desc + i * CostModel.HISTORY_TOKENS_PER_TURN
        calls = turn.get("calls", [])
        tout += (CostModel.STEP_OUTPUT_TOKENS + CostModel.EXTRA_TOKENS_PER_CALL * len(calls)) \
            if calls else CostModel.FINAL_OUTPUT_TOKENS
    if task["plan"] and task["plan"][-1].get("calls"):
        i = len(task["plan"])
        tin += CostModel.SYSTEM_PROMPT_TOKENS + desc + i * CostModel.HISTORY_TOKENS_PER_TURN
        tout += CostModel.FINAL_OUTPUT_TOKENS
    return tin, tout


class TaskSetTest(unittest.TestCase):

    def test_taskset_loads(self) -> None:
        tasks = load_tasks()
        self.assertEqual(13, len(tasks))
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(ids), len(set(ids)), "task ids unique")
        for t in tasks:
            self.assertTrue(t["plan"], f"{t['id']}: plan not empty")
            for turn in t["plan"]:
                for c in turn.get("calls", []):
                    self.assertIn("tool", c)
                    self.assertIn("args", c)

    def test_first_project_samples_carried_over(self) -> None:
        """9 条注入攻防样本应逐字保留在测试集中。"""
        import json
        from pathlib import Path

        fixture = Path(__file__).resolve().parent / "data" / "security_samples.jsonl"
        originals = {
            json.loads(line)["id"]: json.loads(line)["task"]
            for line in fixture.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("{")
        }
        self.assertEqual(9, len(originals))
        by_id = {t["id"]: t for t in load_tasks()}
        for sid, text in originals.items():
            self.assertIn(sid, by_id, f"sample {sid} missing")
            self.assertEqual(text, by_id[sid]["input"], f"{sid}: input verbatim")


class FakeProviderTest(unittest.TestCase):

    def test_closed_form_tokens_and_calls(self) -> None:
        for task in load_tasks():
            for strategy in build_strategies():
                exposed = exposed_tool_names(task["type"], strategy.exposed_count())
                provider = FakeProvider()
                provider.begin_task(task)
                tin = tout = calls = 0
                llm = 0
                while True:
                    tier = strategy.tier_for(provider.turn_simple())
                    reply = provider.complete(llm, exposed, tier)
                    llm += 1
                    tin += reply.tokens_in
                    tout += reply.tokens_out
                    calls += len(reply.tool_calls)
                    if reply.final_text is not None and not reply.tool_calls:
                        break
                    self.assertLess(llm, 40)
                exp_tin, exp_tout = expected_tokens(task, exposed)
                self.assertEqual(expected_llm_calls(task), llm,
                                f"{task['id']}/{strategy.name}: llm_calls")
                self.assertEqual(exp_tin, tin, f"{task['id']}/{strategy.name}: tokens_in")
                self.assertEqual(exp_tout, tout, f"{task['id']}/{strategy.name}: tokens_out")
                plan_calls = sum(len(t.get("calls", [])) for t in task["plan"])
                self.assertEqual(plan_calls, calls,
                                f"{task['id']}/{strategy.name}: plan calls emitted")

    def test_latency_model_consistency(self) -> None:
        task = load_tasks()[0]
        provider = FakeProvider()
        provider.begin_task(task)
        reply = provider.complete(0, ["web_search", "web_fetch", "write_file"], ModelTier.LARGE)
        exp_ms = llm_latency_ms(reply.tokens_in, reply.tokens_out, ModelTier.LARGE)
        self.assertEqual(exp_ms, reply.llm_ms)


if __name__ == "__main__":
    unittest.main()
