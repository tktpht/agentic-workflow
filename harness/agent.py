"""无 UI 的 Headless Agent 循环。

回合流程：
  模型推理 -> Guard 判定(ALLOW/ASK/DENY) -> 审批(无 UI 自动策略) -> 工具执行
  -> 观察回填 -> 下一回合；最终答案或步数熔断时结束。

调度策略在三个决策点介入（见 scheduler.py），全部运行指标逐项计量：
  墙钟 / LLM 阶段耗时 / 工具阶段耗时 / LLM 调用数 / token / 工具调用数 / 审批与拒绝。
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .guard import GuardAction, GuardEvaluator
from .provider import ModelReply, ToolCall
from .scheduler import Strategy, exposed_tool_names, GptSwarmScheduler, gptswarm_levels
from .sim import CostModel, ModelTier, simulated_llm_call
from .tools import TOOL_BY_NAME, TOOL_DESC_TOKENS, ToolContext, ToolError, ToolValidationError

MAX_TURNS = 32
POOL_SIZE = 8


@dataclass(frozen=True)
class RunMetrics:
    task_id: str
    strategy: str
    wall_ms: int
    llm_ms: int
    tool_ms: int
    llm_calls: int
    tokens_in: int
    tokens_out: int
    tool_calls: int
    approved: int
    denied: int


class HarnessAgent:
    """Headless 智能体：provider + 受控工具 + Guard + 调度策略。"""

    def __init__(
        self,
        provider,
        guard: GuardEvaluator,
        context: ToolContext,
        auto_approve: bool = True,
    ) -> None:
        self._provider = provider
        self._guard = guard
        self._context = context
        self._auto_approve = auto_approve
        self._pool = ThreadPoolExecutor(max_workers=POOL_SIZE)

    def close(self) -> None:
        self._pool.shutdown()

    def run_task(self, task: dict, strategy: Strategy) -> RunMetrics:
        # 查询自适应调度器（MaAS）在此按任务特征采样架构
        effective = strategy.for_task(task)
        if isinstance(effective, GptSwarmScheduler):
            return self._run_task_gptswarm(task, effective)
        task_type = str(task.get("type", "control"))
        task_id = str(task.get("id", ""))
        # LIVE Provider 需要完整工具目录来写 system prompt
        prepared = dict(task)
        prepared["_exposed_all"] = list(TOOL_BY_NAME.keys())
        self._provider.begin_task(prepared)

        t0 = time.perf_counter()
        llm_ms = tool_ms = llm_calls = tokens_in = tokens_out = 0
        tool_calls = approved = denied = 0
        exposed_all_names = list(TOOL_BY_NAME.keys())
        exposed = exposed_tool_names(task_type, effective.exposed_count())

        observations: list[tuple[str, str]] = []
        turn = 0
        while turn < MAX_TURNS:
            simple = self._provider.turn_simple()
            tier = effective.tier_for(simple)
            reply = self._provider.complete(turn, exposed, tier)
            llm_calls += 1
            tokens_in += reply.tokens_in
            tokens_out += reply.tokens_out
            llm_ms += reply.llm_ms

            if reply.final_text is not None and not reply.tool_calls:
                break  # 得到最终答案，回合结束

            # Guard 判定 + 审批
            allowed: list[ToolCall] = []
            for call in reply.tool_calls:
                decision = self._guard.evaluate(call.name, call.args, self._context)
                if decision.action is GuardAction.DENY:
                    denied += 1
                    observations.append(
                        (call.id, f'{{"status":"denied","reason":"{decision.reason}"}}')
                    )
                elif decision.action is GuardAction.ASK:
                    if self._auto_approve:
                        approved += 1
                        allowed.append(call)
                    else:
                        denied += 1
                        observations.append(
                            (call.id, '{"status":"denied","reason":"用户拒绝执行该操作"}')
                        )
                else:
                    allowed.append(call)

            # 工具执行（串行或按策略并行）
            t_tool = time.perf_counter()
            if allowed:
                if effective.parallel() and len(allowed) > 1:
                    futures = [
                        self._pool.submit(_execute_call, c, self._context) for c in allowed
                    ]
                    results = [f.result() for f in futures]
                else:
                    results = [_execute_call(c, self._context) for c in allowed]
                for (call, output) in zip(allowed, results):
                    tool_calls += 1
                    observations.append((call.id, output))
            tool_ms += int((time.perf_counter() - t_tool) * 1000)

            # 观察回填（LIVE Provider 写入对话；Fake Provider 脚本化，忽略）
            if hasattr(self._provider, "observe"):
                self._provider.observe(observations)
            observations = []
            turn += 1

        wall_ms = int((time.perf_counter() - t0) * 1000)
        return RunMetrics(
            task_id=task_id,
            strategy=effective.name,
            wall_ms=wall_ms,
            llm_ms=llm_ms,
            tool_ms=tool_ms,
            llm_calls=llm_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tool_calls=tool_calls,
            approved=approved,
            denied=denied,
        )

    def _run_task_gptswarm(self, task: dict, scheduler: GptSwarmScheduler) -> RunMetrics:
        """GPTSwarm 式图重编排执行路径（当前为 -fake 专用，需脚本化完整计划）。

        流程：一次大模型规划调用产出全部步骤 -> Guard/审批 -> 按 gptswarm_levels
        构建跨回合依赖 DAG -> 逐层并发执行 -> 一次小模型综合调用给出最终答案。
        """
        provider = self._provider
        if not hasattr(provider, "full_plan_calls"):
            raise ValueError(
                "gptswarm 编排需要脚本化完整计划，当前仅支持 -fake 模式"
            )
        task_id = str(task.get("id", ""))
        prepared = dict(task)
        prepared["_exposed_all"] = list(TOOL_BY_NAME.keys())
        provider.begin_task(prepared)

        t0 = time.perf_counter()
        task_type = str(task.get("type", "control"))
        exposed = exposed_tool_names(task_type, scheduler.exposed_count())
        desc = sum(TOOL_DESC_TOKENS[n] for n in exposed)

        # 1) 一次规划调用（大模型）：产出全部步骤
        plan_in = CostModel.SYSTEM_PROMPT_TOKENS + desc + CostModel.PLAN_EXTRA_INPUT_TOKENS
        plan = simulated_llm_call(plan_in, CostModel.PLAN_OUTPUT_TOKENS, ModelTier.LARGE)
        llm_calls, llm_ms = 1, plan.simulated_ms
        tokens_in, tokens_out = plan.tokens_in, plan.tokens_out

        # 2) Guard 判定 + 审批（无 UI 自动策略）
        items = provider.full_plan_calls()
        allowed_items: list[tuple[int, ToolCall]] = []
        approved = denied = 0
        for item in items:
            call = item[1]
            decision = self._guard.evaluate(call.name, call.args, self._context)
            if decision.action is GuardAction.DENY:
                denied += 1
            elif decision.action is GuardAction.ASK:
                if self._auto_approve:
                    approved += 1
                    allowed_items.append(item)
                else:
                    denied += 1
            else:
                allowed_items.append(item)

        # 3) 跨回合依赖 DAG：无依赖调用全部并发，逐层执行
        t_tool = time.perf_counter()
        tool_calls = 0
        for level in gptswarm_levels(allowed_items):
            if len(level) > 1:
                futures = [self._pool.submit(_execute_call, c, self._context) for c in level]
                for f in futures:
                    f.result()
            else:
                _execute_call(level[0], self._context)
            tool_calls += len(level)
        tool_ms = int((time.perf_counter() - t_tool) * 1000)

        # 4) 一次综合调用（小模型）：汇总观察给出最终答案
        n_turns = max(1, len(task.get("plan", [])))
        fin_in = (
            CostModel.SYSTEM_PROMPT_TOKENS
            + desc
            + n_turns * CostModel.HISTORY_TOKENS_PER_TURN
        )
        fin = simulated_llm_call(fin_in, CostModel.FINAL_OUTPUT_TOKENS, ModelTier.SMALL)
        llm_calls += 1
        llm_ms += fin.simulated_ms
        tokens_in += fin.tokens_in
        tokens_out += fin.tokens_out

        wall_ms = int((time.perf_counter() - t0) * 1000)
        return RunMetrics(
            task_id=task_id,
            strategy=scheduler.name,
            wall_ms=wall_ms,
            llm_ms=llm_ms,
            tool_ms=tool_ms,
            llm_calls=llm_calls,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tool_calls=tool_calls,
            approved=approved,
            denied=denied,
        )


def _execute_call(call: ToolCall, context: ToolContext) -> str:
    """执行单次工具调用并返回观察文本（异常转为结构化错误观察）。"""
    tool = TOOL_BY_NAME.get(call.name)
    if tool is None:
        return f'{{"status":"error","message":"unknown tool: {call.name}"}}'
    try:
        return tool.run(call.args, context)
    except ToolValidationError as e:
        return f'{{"status":"error","message":"validation: {e}"}}'
    except ToolError as e:
        return f'{{"status":"error","message":"{e}"}}'
    except Exception as e:  # noqa: BLE001 —— 观察回填不允许异常打断回合
        return f'{{"status":"error","message":"unexpected: {e}"}}'
