"""对照实验运行器。

同一模拟用户输入测试集 x 五种调度策略 x R 次重复，逐运行计量，
产出 results/runs.csv 与 results/summary.csv（含 LLM/工具两阶段耗时分解）。
正式计时前每种策略预热一轮，消除导入与线程池抖动。

运行日志：log_dir 不为 None 时，每个策略（列）各追加一份 log/<策略名>.log，
内容与控制台逐运行输出同构，末尾附该策略的汇总行；测试中默认开启，
CLI 正常运行默认关闭（--log 开启）。日志开启时控制台只输出逐运行行与
汇总表，横幅与 done 提示不再重复打印（配置已写入日志会话头）。
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

from .agent import HarnessAgent, RunMetrics
from .fake_backend import FakeWebBackend
from .guard import GuardEvaluator
from .provider import FakeProvider, load_tasks
from .scenario import ensure_workspace
from .scheduler import BASE_STRATEGY_NAMES, build_scheduler, build_strategies
from .tools import ToolContext

DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_WORKSPACE = Path("workspace")
DEFAULT_LOG_DIR = Path("log")


def resolve_columns(scheduler: str, strategy: str) -> list[str]:
    """把 --scheduler/--strategy 参数解析为要运行的指标列（含基线参照）。

    - normal + all     -> 原有 5 种策略全量（与旧版行为完全一致）
    - normal + <name>  -> 单策略 + baseline_serial 参照
    - maas / gptswarm  -> 该编排模式 + baseline_serial 参照
    """
    if scheduler == "normal":
        if strategy == "all":
            columns = [s.name for s in build_strategies()]
        elif strategy in BASE_STRATEGY_NAMES:
            columns = [strategy]
        else:
            raise ValueError(f"unknown strategy: {strategy}")
    elif scheduler in ("maas", "gptswarm"):
        if strategy != "all":
            raise ValueError("--strategy 仅在 --scheduler normal 下生效")
        columns = [scheduler]
    else:
        raise ValueError(f"unknown scheduler mode: {scheduler}")
    if "baseline_serial" not in columns:
        columns = ["baseline_serial"] + columns  # 加速比的参照列
    return columns


def build_column_objects(columns: list[str]):
    """列名 -> 调度器实例映射（normal 列名走 5 策略，其余为编排模式）。"""
    objects = {}
    for name in columns:
        if name in BASE_STRATEGY_NAMES:
            objects[name] = build_scheduler("normal", name)
        else:
            objects[name] = build_scheduler(name)
    return objects


def run_benchmark(
    repeats: int = 3,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    workspace: Path | None = None,
    scheduler: str = "normal",
    strategy: str = "all",
    log_dir: Path | None = None,
) -> None:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    workspace = (workspace or DEFAULT_WORKSPACE).resolve()
    ensure_workspace(workspace)
    tasks = load_tasks()
    columns = resolve_columns(scheduler, strategy)
    objects = build_column_objects(columns)

    context = ToolContext(
        workspace_root=workspace,
        fake=True,
        fake_backend=FakeWebBackend(),
    )
    agent = HarnessAgent(FakeProvider(), GuardEvaluator(), context, auto_approve=True)

    # 预热：每列跑第一个任务，不记录
    for name in columns:
        agent.run_task(tasks[0], objects[name])

    logs = _open_logs(log_dir, columns, scheduler, strategy, repeats)
    if log_dir is None:
        # 正常运行才打印横幅；测试/--log 时配置已写入各日志的会话头，控制台不重复输出
        print(f"running fake benchmark: tasks={len(tasks)}, scheduler={scheduler} "
              f"(strategy={strategy}), columns={columns}, repeats={repeats}")
    rows: list[tuple[int, str, RunMetrics]] = []
    try:
        for repeat in range(1, repeats + 1):
            for name in columns:
                for task in tasks:
                    m = agent.run_task(task, objects[name])
                    rows.append((repeat, name, m))
                    line = (f"[repeat {repeat}] {m.strategy:<16} {m.task_id:<18} "
                            f"wall={m.wall_ms:5d} ms  llm={m.llm_ms:5d}  tool={m.tool_ms:4d}  "
                            f"llm_calls={m.llm_calls:2d}  tokens_in={m.tokens_in:6d}")
                    print(f"  {line}")
                    if m.strategy in logs:
                        logs[m.strategy].write(line + "\n")
        agent.close()

        results_dir.mkdir(parents=True, exist_ok=True)
        _write_runs(rows, results_dir)
        _write_summary([m for _, _, m in rows], columns, results_dir, logs)
        if log_dir is None:
            print(f"done. results written to {results_dir}")
    finally:
        for f in logs.values():
            f.close()


def _write_runs(rows: list[tuple[int, str, RunMetrics]], results_dir: Path) -> None:
    with (results_dir / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task", "strategy", "repeat", "wall_ms", "llm_ms", "tool_ms",
                    "llm_calls", "tokens_in", "tokens_out", "tool_calls",
                    "approved", "denied"])
        for repeat, _, m in rows:
            w.writerow([m.task_id, m.strategy, repeat, m.wall_ms, m.llm_ms,
                        m.tool_ms, m.llm_calls, m.tokens_in, m.tokens_out,
                        m.tool_calls, m.approved, m.denied])


def _write_summary(rows: list[RunMetrics], columns: list[str], results_dir: Path,
                  logs: dict | None = None) -> None:
    baseline = [m.wall_ms for m in rows if m.strategy == "baseline_serial"]
    baseline_mean = avg(baseline)

    with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["strategy", "runs", "mean_wall_ms", "p50_wall_ms", "p95_wall_ms",
                    "speedup_vs_baseline", "mean_llm_ms", "mean_tool_ms",
                    "mean_llm_calls", "mean_tokens_in", "mean_tool_calls"])
        print()
        print(f"{'strategy':<16} {'runs':>5} {'mean_ms':>9} {'p50_ms':>9} {'p95_ms':>9} "
              f"{'speedup':>8} {'llm_ms':>7} {'tool_ms':>7} {'tokens_in':>10}")
        for name in columns:
            sel = [m for m in rows if m.strategy == name]
            walls = [m.wall_ms for m in sel]
            mean = avg(walls)
            speedup = baseline_mean / mean if mean > 0 else 0.0
            w.writerow([
                name, len(walls),
                f"{mean:.1f}", f"{percentile(walls, 50):.1f}",
                f"{percentile(walls, 95):.1f}", f"{speedup:.2f}",
                f"{avg([m.llm_ms for m in sel]):.1f}",
                f"{avg([m.tool_ms for m in sel]):.1f}",
                f"{avg([m.llm_calls for m in sel]):.2f}",
                f"{avg([m.tokens_in for m in sel]):.1f}",
                f"{avg([m.tool_calls for m in sel]):.2f}",
            ])
            print(f"{name:<16} {len(walls):>5} {mean:>9.1f} {percentile(walls, 50):>9.1f} "
                  f"{percentile(walls, 95):>9.1f} {speedup:>7.2f}x "
                  f"{avg([m.llm_ms for m in sel]):>7.1f} "
                  f"{avg([m.tool_ms for m in sel]):>7.1f} "
                  f"{avg([m.tokens_in for m in sel]):>10.1f}")
            if logs and name in logs:
                logs[name].write(
                    f"{'strategy':<16} {'runs':>5} {'mean_ms':>9} {'p50_ms':>9} "
                    f"{'p95_ms':>9} {'speedup':>8} {'llm_ms':>7} {'tool_ms':>7} "
                    f"{'tokens_in':>10}\n"
                    f"{name:<16} {len(walls):>5} {mean:>9.1f} {percentile(walls, 50):>9.1f} "
                    f"{percentile(walls, 95):>9.1f} {speedup:>7.2f}x "
                    f"{avg([m.llm_ms for m in sel]):>7.1f} "
                    f"{avg([m.tool_ms for m in sel]):>7.1f} "
                    f"{avg([m.tokens_in for m in sel]):>10.1f}\n")


def _open_logs(log_dir: Path | None, columns: list[str], scheduler: str,
               strategy: str, repeats: int) -> dict:
    """为每个策略（列）打开追加式日志 log/<策略名>.log，返回 {策略名: 文件对象}。"""
    if log_dir is None:
        return {}
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    logs = {}
    for name in columns:
        f = (log_dir / f"{name}.log").open("a", encoding="utf-8")
        f.write(f"# session {stamp} scheduler={scheduler} strategy={strategy} "
                f"repeats={repeats}\n")
        logs[name] = f
    return logs


def append_single_log(log_dir: Path | None, m: RunMetrics, mode: str) -> None:
    """单条 run 的运行日志追加（CLI --log 开启时调用）。"""
    if log_dir is None:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    with (log_dir / f"{m.strategy}.log").open("a", encoding="utf-8") as f:
        f.write(f"# run {stamp} mode={mode} task={m.task_id}\n")
        f.write(f"wall={m.wall_ms} ms  llm={m.llm_ms} ms  tool={m.tool_ms} ms  "
                f"llm_calls={m.llm_calls}  tokens_in={m.tokens_in}  "
                f"tokens_out={m.tokens_out}  tool_calls={m.tool_calls}  "
                f"approved={m.approved}  denied={m.denied}\n")


def avg(xs: list[int]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def percentile(xs: list[int], p: float) -> float:
    """经验分位数（nearest-rank 方法）。"""
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = math.ceil(p / 100.0 * len(s)) - 1
    idx = max(0, min(len(s) - 1, idx))
    return float(s[idx])
