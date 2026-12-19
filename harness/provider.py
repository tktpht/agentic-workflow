"""Provider 层：-fake 的脚本化仿真 Provider 与 LIVE 的 OpenAI 兼容 Provider。

两者实现同一协议：
    begin_task(task)                     # -fake：装载脚本化执行计划；LIVE：初始化对话
    turn_simple() -> bool               # 当前回合是否为简单步骤（供模型路由决策）
    complete(turn_index, exposed, tier)  # 返回一次模型回复（工具调用或最终答案）
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import Request, urlopen

from .sim import CostModel, ModelTier, simulated_llm_call
from .tools import TOOL_DESC_TOKENS, tool_summary

TASKS_PATH = Path(__file__).resolve().parent.parent / "tasks" / "tasks.jsonl"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass(frozen=True)
class ModelReply:
    tool_calls: tuple[ToolCall, ...]
    final_text: str | None
    tokens_in: int
    tokens_out: int
    tier: ModelTier
    llm_ms: int


def load_tasks(path: Path = TASKS_PATH) -> list[dict]:
    """加载模拟用户输入测试集（tasks/tasks.jsonl，每行一个任务）。"""
    tasks: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("{"):
            tasks.append(json.loads(line))
    return tasks


class FakeProvider:
    """-fake 模式：按任务脚本化执行计划逐回合产出工具调用。

    延迟来自 token 成本模型：
      tokens_in  = 350 + 暴露工具数 x 28 + 回合序号 x 70
      tokens_out = 48 + 30 x 调用数（发工具调用）；最终答案回合 80
    """

    def __init__(self) -> None:
        self._plan: list[dict] = []
        self._idx = 0
        self._task_id = ""

    def begin_task(self, task: dict) -> None:
        self._plan = list(task.get("plan", []))
        self._idx = 0
        self._task_id = str(task.get("id", ""))

    def turn_simple(self) -> bool:
        if self._idx < len(self._plan):
            return bool(self._plan[self._idx].get("simple", False))
        return False

    def full_plan_calls(self) -> list[tuple[int, ToolCall]]:
        """展开整个脚本的 (turn_index, ToolCall) 序列（供 GPTSwarm 图重编排用）。"""
        items: list[tuple[int, ToolCall]] = []
        for ti, turn in enumerate(self._plan):
            for ci, c in enumerate(turn.get("calls", [])):
                items.append(
                    (ti, ToolCall(f"{self._task_id}#g{ti}c{ci}",
                                  str(c["tool"]), dict(c.get("args", {}))))
                )
        return items

    def complete(self, turn_index: int, exposed: list[str], tier: ModelTier) -> ModelReply:
        tokens_in = (
            CostModel.SYSTEM_PROMPT_TOKENS
            + sum(TOOL_DESC_TOKENS.get(n, 28) for n in exposed)
            + self._idx * CostModel.HISTORY_TOKENS_PER_TURN
        )

        if self._idx < len(self._plan):
            turn = self._plan[self._idx]
            raw_calls = turn.get("calls", [])
            self._idx += 1
            if raw_calls:
                calls = tuple(
                    ToolCall(
                        id=f"{self._task_id}#t{self._idx - 1}c{i}",
                        name=str(c["tool"]),
                        args=dict(c.get("args", {})),
                    )
                    for i, c in enumerate(raw_calls)
                )
                tokens_out = CostModel.STEP_OUTPUT_TOKENS + CostModel.EXTRA_TOKENS_PER_CALL * len(calls)
                st = simulated_llm_call(tokens_in, tokens_out, tier)
                return ModelReply(calls, None, st.tokens_in, st.tokens_out, tier, st.simulated_ms)
            tokens_out = CostModel.FINAL_OUTPUT_TOKENS
            st = simulated_llm_call(tokens_in, tokens_out, tier)
            return ModelReply((), f"[fake final] task {self._task_id} complete.",
                              st.tokens_in, st.tokens_out, tier, st.simulated_ms)

        # 计划耗尽：补一次最终答案调用
        tokens_out = CostModel.FINAL_OUTPUT_TOKENS
        st = simulated_llm_call(tokens_in, tokens_out, tier)
        return ModelReply((), f"[fake final] task {self._task_id} complete.",
                          st.tokens_in, st.tokens_out, tier, st.simulated_ms)


class OpenAICompatProvider:
    """LIVE 模式：OpenAI 兼容 /chat/completions（标准库实现，零第三方依赖）。

    环境变量：
      HARNESS_BENCH_API_KEY     API Key（必需）
      HARNESS_BENCH_BASE_URL    端点前缀，如 https://api.example.com/v1（必需）
      HARNESS_BENCH_MODEL_LARGE 强模型名（必需）
      HARNESS_BENCH_MODEL_SMALL 轻量模型名（缺省回退 LARGE）
    """

    def __init__(self) -> None:
        self._api_key = os.environ.get("HARNESS_BENCH_API_KEY", "")
        self._base_url = os.environ.get("HARNESS_BENCH_BASE_URL", "").rstrip("/")
        self._model_large = os.environ.get("HARNESS_BENCH_MODEL_LARGE", "")
        self._model_small = os.environ.get("HARNESS_BENCH_MODEL_SMALL", "") or self._model_large
        self._messages: list[dict] = []
        self._call_seq = 0

    @classmethod
    def configured(cls) -> bool:
        return bool(
            os.environ.get("HARNESS_BENCH_API_KEY")
            and os.environ.get("HARNESS_BENCH_BASE_URL")
            and os.environ.get("HARNESS_BENCH_MODEL_LARGE")
        )

    def begin_task(self, task: dict) -> None:
        self._messages = [
            {
                "role": "system",
                "content": (
                    "你是运行在 mini-harness-bench 中的智能体。可用工具：\n"
                    + "\n".join("- " + tool_summary(n) for n in task.get("_exposed_all", []))
                    + "\n请按用户要求完成任务，需要信息时调用工具，完成后直接给出最终答案。"
                ),
            },
            {"role": "user", "content": str(task.get("input", ""))},
        ]
        self._call_seq = 0

    def turn_simple(self) -> bool:
        return False  # LIVE 模式无脚本，模型路由统一使用强模型

    def complete(self, turn_index: int, exposed: list[str], tier: ModelTier) -> ModelReply:
        model = self._model_small if tier is ModelTier.SMALL else self._model_large
        payload = {
            "model": model,
            "messages": self._messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": n,
                        "description": tool_summary(n),
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
                for n in exposed
            ],
        }
        tokens_in = sum(len(str(m)) for m in self._messages) // 4  # 粗略 token 估计
        t0 = time.perf_counter()
        data = self._post(payload)
        llm_ms = int((time.perf_counter() - t0) * 1000)

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {}) or {}
        raw_calls = message.get("tool_calls") or []
        content = message.get("content")
        usage = data.get("usage", {}) or {}

        calls = []
        for c in raw_calls:
            fn = c.get("function", {}) or {}
            self._call_seq += 1
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=str(c.get("id") or f"call{self._call_seq}"),
                                   name=str(fn.get("name") or ""), args=args))

        if calls:
            self._messages.append(message)
            tokens_out = int(usage.get("completion_tokens", 0)) or 64
            tokens_in = int(usage.get("prompt_tokens", 0)) or tokens_in
            return ModelReply(tuple(calls), None, tokens_in, tokens_out, tier, llm_ms)

        final = content or "(empty reply)"
        self._messages.append(dict(message, role="assistant"))
        tokens_out = int(usage.get("completion_tokens", 0)) or 64
        tokens_in = int(usage.get("prompt_tokens", 0)) or tokens_in
        return ModelReply((), final, tokens_in, tokens_out, tier, llm_ms)

    def observe(self, observations: list[tuple[str, str]]) -> None:
        """把工具观察回填到对话（LIVE 模式由 Agent 调用）。"""
        for call_id, output in observations:
            self._messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": output[:4000]}
            )

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urlopen(request, timeout=120.0) as response:
            return json.loads(response.read().decode("utf-8", errors="replace"))
