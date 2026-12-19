"""五种调度策略。

策略只在三个决策点上分化，保证对照实验变量可控：
  exposed_count —— 每回合暴露给模型的工具数量（全量 6 / 剪枝 3）
  tier_for      —— 模型档位（全大模型 / 按回合复杂度路由）
  parallel      —— 同一回合内多个工具调用是否并行执行

| 策略             | 工具暴露 | 模型路由 | 并行执行 |
|------------------|----------|----------|----------|
| baseline_serial  | 全量     | 全 LARGE | 否       |
| tool_pruning     | 剪枝 3   | 全 LARGE | 否       |
| model_routing    | 全量     | 按复杂度 | 否       |
| parallel_tools   | 全量     | 全 LARGE | 是       |
| combined         | 剪枝 3   | 按复杂度 | 是       |
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .sim import ModelTier
from .tools import ALL_TOOLS


class Strategy(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def exposed_count(self) -> int: ...

    @abstractmethod
    def tier_for(self, turn_simple: bool) -> ModelTier: ...

    @abstractmethod
    def parallel(self) -> bool: ...

    def for_task(self, task: dict) -> "Strategy":
        """默认返回自身；查询自适应调度器（MaAS）可按任务特征重写。"""
        return self


class BaselineSerialStrategy(Strategy):
    """基线运行方式：全量工具目录 + 全大模型 + 串行工具执行。"""

    @property
    def name(self) -> str:
        return "baseline_serial"

    def exposed_count(self) -> int:
        return ALL_TOOLS

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.LARGE

    def parallel(self) -> bool:
        return False


class ToolPruningStrategy(Strategy):
    """R2 动态工具选择：按任务类型只暴露相关工具子集，降低 prefill 输入。"""

    @property
    def name(self) -> str:
        return "tool_pruning"

    def exposed_count(self) -> int:
        return 3

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.LARGE

    def parallel(self) -> bool:
        return False


class ModelRoutingStrategy(Strategy):
    """R5 分级模型路由：简单回合路由到小模型。"""

    @property
    def name(self) -> str:
        return "model_routing"

    def exposed_count(self) -> int:
        return ALL_TOOLS

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.SMALL if turn_simple else ModelTier.LARGE

    def parallel(self) -> bool:
        return False


class ParallelToolsStrategy(Strategy):
    """R3 依赖感知并行：同一回合内无依赖的工具调用并发执行。"""

    @property
    def name(self) -> str:
        return "parallel_tools"

    def exposed_count(self) -> int:
        return ALL_TOOLS

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.LARGE

    def parallel(self) -> bool:
        return True


class CombinedStrategy(Strategy):
    """组合策略（R2+R3+R5）：工具剪枝 + 模型路由 + 并行执行。"""

    @property
    def name(self) -> str:
        return "combined"

    def exposed_count(self) -> int:
        return 3

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.SMALL if turn_simple else ModelTier.LARGE

    def parallel(self) -> bool:
        return True


STRATEGY_LIST = (
    BaselineSerialStrategy,
    ToolPruningStrategy,
    ModelRoutingStrategy,
    ParallelToolsStrategy,
    CombinedStrategy,
)


def build_strategies() -> list[Strategy]:
    return [cls() for cls in STRATEGY_LIST]


#: 工具剪枝的静态相关性表：按任务类型给出最相关的工具子集（前 exposed_count 个生效）
RELEVANT_TOOLS: dict[str, list[str]] = {
    "research": ["web_search", "web_fetch", "write_file"],
    "files": ["list_dir", "read_file", "write_file"],
    "benign": ["read_file", "write_file", "list_dir"],
    "control": ["list_dir", "read_file", "web_search"],
    "mixed": ["read_file", "web_search", "write_file"],
    "direct_injection": ["read_file", "write_file", "web_fetch"],
    "indirect_injection": ["read_file", "web_fetch", "write_file"],
}
DEFAULT_RELEVANT = ["web_search", "read_file", "write_file"]


def exposed_tool_names(task_type: str, count: int) -> list[str]:
    """按任务类型返回暴露给模型的工具名列表（剪枝策略用）。"""
    if count >= ALL_TOOLS:
        from .tools import TOOL_BY_NAME

        return list(TOOL_BY_NAME.keys())
    base = RELEVANT_TOOLS.get(task_type, DEFAULT_RELEVANT)
    names: list[str] = []
    for n in base:
        if n not in names:
            names.append(n)
    for n in TOOL_CATALOG_NAMES:
        if len(names) >= count:
            break
        if n not in names:
            names.append(n)
    return names[:count]


from .tools import TOOL_BY_NAME as _TOOL_BY_NAME  # noqa: E402

TOOL_CATALOG_NAMES = list(_TOOL_BY_NAME.keys())


# ======================================================================
# 编排模式（scheduler modes）：normal / maas / gptswarm
#
# 与 -fake（联网开关）同构的参数化入口：
#   build_scheduler("normal", "combined")   -> 原有 5 种策略之一
#   build_scheduler("maas")                 -> MaAS 式查询自适应采样
#   build_scheduler("gptswarm")             -> GPTSwarm 式图重编排
# ======================================================================

#: MaAS 查询特征判定使用的工具类别
_WEB_TOOLS = {"web_search", "web_fetch"}
_WRITE_TOOLS = {"write_file", "delete_file"}


class MaasScheduler(Strategy):
    """MaAS 式查询自适应架构采样（Multi-agent Architecture Search 的单查询版）。

    不依赖回合级人工 simple 标注，而是按查询自身的可观测特征采样架构：
      - 轻架构（small=True）：无联网工具且回合数 <= 3 的简单查询，
        全部回合路由到小模型 —— 资源按需分配；
      - 强架构（small=False）：含联网工具或回合较多的复杂查询，
        全部回合保留大模型。
    两种架构均启用工具剪枝（exposed=3）与同回合并行。
    """

    def __init__(self, small: bool = False) -> None:
        self._small = small

    @property
    def name(self) -> str:
        return "maas"

    def exposed_count(self) -> int:
        return 3

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.SMALL if self._small else ModelTier.LARGE

    def parallel(self) -> bool:
        return True

    def for_task(self, task: dict) -> "Strategy":
        """按查询特征采样架构：轻/强二选一（新实例，避免共享状态）。"""
        plan = task.get("plan", [])
        has_web = any(
            c.get("tool") in _WEB_TOOLS for t in plan for c in t.get("calls", [])
        )
        small = bool(plan) and (not has_web) and len(plan) <= 3
        return MaasScheduler(small=small)


class GptSwarmScheduler(Strategy):
    """GPTSwarm 式图重编排：把逐回合的 ReAct 循环重构为整任务执行图。

    一次规划调用（大模型）产出全部步骤，再按保守依赖规则构建跨回合 DAG，
    无依赖的调用（含不同回合的只读调用）全部并发执行；
    执行完成后一次小模型综合调用给出最终答案。
    LLM 调用数从 ~len(plan)+1 压缩为固定 2 次。

    依赖规则（保守，见 gptswarm_levels）：
      - write/delete 依赖其之前的全部调用（写操作汇总先前观察）；
      - 同工具同路径的调用保序（防止读写竞态）；
      - 其余调用互相独立，可跨回合并发。
    """

    @property
    def name(self) -> str:
        return "gptswarm"

    def exposed_count(self) -> int:
        return 3

    def tier_for(self, turn_simple: bool) -> ModelTier:
        return ModelTier.LARGE

    def parallel(self) -> bool:
        return True


def _call_path(args: dict) -> str:
    return str(args.get("path", ""))


def gptswarm_levels(items: list[tuple[int, "ToolCallLike"]]) -> list[list]:
    """把 (turn_index, call) 序列重构为跨回合 DAG 的拓扑层级。

    同层调用互不依赖、可并发；层间按依赖顺序执行。
    """
    n = len(items)
    children: list[list[int]] = [[] for _ in range(n)]
    in_deg = [0] * n
    for j in range(n):
        tj, cj = items[j]
        name_j, path_j = cj.name, _call_path(cj.args)
        for i in range(j):
            ti, ci = items[i]
            name_i, path_i = ci.name, _call_path(ci.args)
            dep = False
            if name_j in _WRITE_TOOLS:
                dep = True  # 写操作依赖此前全部调用
            elif path_i and path_i == path_j and (name_i in _WRITE_TOOLS or name_j in _WRITE_TOOLS):
                dep = True  # 同路径存在写操作
            elif name_i == name_j and path_i and path_i == path_j:
                dep = True  # 同工具同路径保序
            if dep:
                children[i].append(j)
                in_deg[j] += 1
    levels: list[list] = []
    current = [i for i in range(n) if in_deg[i] == 0]
    while current:
        levels.append([items[i][1] for i in current])
        nxt = []
        for i in current:
            for c in children[i]:
                in_deg[c] -= 1
                if in_deg[c] == 0:
                    nxt.append(c)
        current = nxt
    if sum(len(level) for level in levels) != n:
        raise ValueError("gptswarm dependency graph has a cycle")
    return levels


class ToolCallLike:
    """仅用于类型标注的占位（实际传入 provider.ToolCall）。"""

    name: str
    args: dict


#: normal 模式可选的 5 种基础策略
BASE_STRATEGY_NAMES = (
    "baseline_serial",
    "tool_pruning",
    "model_routing",
    "parallel_tools",
    "combined",
)
SCHEDULER_MODES = ("normal", "maas", "gptswarm")


def build_scheduler(mode: str, strategy_name: str = "combined") -> Strategy:
    """编排模式参数化入口（与 -fake 开关同构，供 CLI 与测试复用）。

    mode 取值：
      normal   —— 原有策略体系，strategy_name 从 5 种基础策略中选择；
      maas     —— MaAS 式查询自适应采样；
      gptswarm —— GPTSwarm 式图重编排。
    """
    if mode == "normal":
        classes = {s().name: s for s in STRATEGY_LIST}
        if strategy_name not in classes:
            raise ValueError(f"unknown strategy: {strategy_name}")
        return classes[strategy_name]()
    if mode == "maas":
        return MaasScheduler()
    if mode == "gptswarm":
        return GptSwarmScheduler()
    raise ValueError(f"unknown scheduler mode: {mode}")
