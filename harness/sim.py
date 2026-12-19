"""仿真核心：模型档位与 LLM 调用延迟模型。

LLM 单次调用延迟 = 输入 token x prefill 每 token 延迟 + 输出 token x decode 每 token 延迟。
-fake 模式按此模型 sleep；LIVE 模式为真实 HTTP 计时。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum


class ModelTier(Enum):
    """模型档位：SMALL 对应轻量模型，LARGE 对应强模型。"""

    SMALL = (0.05, 0.5)
    LARGE = (0.12, 1.2)

    @property
    def prefill_ms_per_token(self) -> float:
        return self.value[0]

    @property
    def decode_ms_per_token(self) -> float:
        return self.value[1]


@dataclass(frozen=True)
class CallStats:
    tokens_in: int
    tokens_out: int
    simulated_ms: int


class CostModel:
    """上下文 / 工具目录 token 成本模型。"""

    SYSTEM_PROMPT_TOKENS = 350        # 系统提示词基础 token 数
    TOKENS_PER_TOOL_DESC = 28          # 每个工具描述占用的 token 数
    HISTORY_TOKENS_PER_TURN = 70       # 每完成一个回合，历史上下文增长量
    STEP_OUTPUT_TOKENS = 48           # 发出工具调用的回合的基础输出 token
    EXTRA_TOKENS_PER_CALL = 30         # 每个工具调用额外输出的 token
    FINAL_OUTPUT_TOKENS = 80          # 最终答案回合的输出 token
    PRUNED_TOOL_COUNT = 3              # 工具剪枝后暴露的工具数量
    PLAN_EXTRA_INPUT_TOKENS = 80       # 一次性规划调用：任务描述额外输入 token
    PLAN_OUTPUT_TOKENS = 200          # 一次性规划调用：输出完整执行计划的 token 数


def llm_latency_ms(tokens_in: int, tokens_out: int, tier: ModelTier) -> int:
    return round(tokens_in * tier.prefill_ms_per_token + tokens_out * tier.decode_ms_per_token)


def simulated_llm_call(tokens_in: int, tokens_out: int, tier: ModelTier) -> CallStats:
    """-fake 模式的 LLM 调用仿真：按延迟模型 sleep 并返回计量。"""
    ms = llm_latency_ms(tokens_in, tokens_out, tier)
    time.sleep(ms / 1000.0)
    return CallStats(tokens_in, tokens_out, ms)
