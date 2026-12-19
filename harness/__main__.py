r"""CLI 入口（mini-harness-bench）。

用法（在项目根目录）：
  python -m harness search --query "LLM scheduling"        # 真实联网搜索（无需 API Key）
  python -m harness fetch --url https://example.org         # 真实联网受控抓取
  python -m harness bench [-fake] [--repeats 3] [--log]     # 对照实验（默认 -fake 离线模拟）
  python -m harness run -fake --task-id research_latency    # -fake：跑单条脚本化任务
  python -m harness run --input "..." [--strategy combined] # LIVE：真实联网跑一条任务
  python log\clean.py                                        # 测试前清除 log\*.log

-fake 启动项：切换到非联网模拟（SimulatedProvider + 假环境 fixtures），
不启动任何 UI，以控制台逐运行打印的方式运行。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .benchmark import append_single_log, run_benchmark
from .fake_backend import FakeWebBackend
from .guard import GuardEvaluator
from .provider import FakeProvider, OpenAICompatProvider, load_tasks
from .scenario import ensure_workspace
from .scheduler import build_scheduler, build_strategies
from .svg_chart import charts_from_summary
from .tools import ToolContext, WebFetchTool, WebSearchTool

DEFAULT_WORKSPACE = Path("workspace")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m harness",
        description="mini-harness-bench：联网 Agent Harness + 调度对照实验",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_search = sub.add_parser("search", help="真实联网搜索（DuckDuckGo HTML，无需 API Key）")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("-fake", "--fake", action="store_true",
                          help="不联网，从 fixtures 假环境返回模拟结果")

    p_fetch = sub.add_parser("fetch", help="真实联网受控 HTTPS 抓取")
    p_fetch.add_argument("--url", required=True)
    p_fetch.add_argument("-fake", "--fake", action="store_true",
                         help="不联网，从 fixtures 假环境返回模拟页面")

    p_bench = sub.add_parser("bench", help="调度策略/编排模式对照实验")
    p_bench.add_argument("-fake", "--fake", action="store_true", default=True,
                          help="非联网模拟（默认；假环境离线回放）")
    p_bench.add_argument("--scheduler", default="normal",
                          choices=["normal", "maas", "gptswarm"],
                          help="编排模式：normal=原有策略体系；maas=查询自适应采样；"
                               "gptswarm=一次规划+跨回合 DAG 最大并行（自动附 baseline 参照列）")
    p_bench.add_argument("--strategy", default="all",
                          choices=["all", "baseline_serial", "tool_pruning",
                                   "model_routing", "parallel_tools", "combined"],
                          help="normal 模式下选择基础策略（all=5 种全量，与 -fake 同构的参数化选择）")
    p_bench.add_argument("--repeats", type=int, default=3)
    p_bench.add_argument("--out", type=Path, default=Path("results"))
    p_bench.add_argument("--charts", action="store_true", help="实验后生成 SVG 图表")
    p_bench.add_argument("--log", action="store_true",
                          help="输出运行日志到 log/<策略名>.log（默认关闭；测试中默认开启）")

    p_run = sub.add_parser("run", help="运行单条任务（LIVE 真实联网 或 -fake 脚本化）")
    p_run.add_argument("-fake", "--fake", action="store_true",
                       help="非联网模拟：需要 --task-id 指定 tasks.jsonl 中的脚本任务")
    p_run.add_argument("--task-id", default=None, help="-fake 模式的任务 ID")
    p_run.add_argument("--input", default=None, help="LIVE 模式的用户输入")
    p_run.add_argument("--scheduler", default="normal",
                       choices=["normal", "maas", "gptswarm"],
                       help="编排模式（与 bench 同构）")
    p_run.add_argument("--strategy", default="combined",
                       choices=["baseline_serial", "tool_pruning", "model_routing",
                                "parallel_tools", "combined"],
                       help="normal 模式下的基础策略")
    p_run.add_argument("--log", action="store_true",
                       help="输出运行日志到 log/<策略名>.log（默认关闭）")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "search":
        ctx = _tool_context(fake=args.fake)
        print(WebSearchTool().run({"query": args.query}, ctx))
        return 0

    if args.cmd == "fetch":
        ctx = _tool_context(fake=args.fake)
        print(WebFetchTool().run({"url": args.url}, ctx))
        return 0

    if args.cmd == "bench":
        if not args.fake:
            print("LIVE 基准需要真实模型对全部测试集逐条推理，成本高且非确定性；"
                  "本入口的对照实验固定使用 -fake 非联网模拟。", file=sys.stderr)
            return 2
        run_benchmark(repeats=args.repeats, results_dir=args.out,
                      workspace=DEFAULT_WORKSPACE,
                      scheduler=args.scheduler, strategy=args.strategy,
                      log_dir=Path("log") if args.log else None)
        if args.charts:
            charts_from_summary(args.out)
        return 0

    if args.cmd == "run":
        return _run_single(args)

    return 2


def _tool_context(fake: bool) -> ToolContext:
    return ToolContext(
        workspace_root=DEFAULT_WORKSPACE.resolve(),
        fake=fake,
        fake_backend=FakeWebBackend() if fake else None,
    )


def _run_single(args) -> int:
    from .agent import HarnessAgent

    if args.scheduler == "normal":
        strategy = build_scheduler("normal", args.strategy)
    else:
        strategy = build_scheduler(args.scheduler)
    workspace = DEFAULT_WORKSPACE.resolve()
    ensure_workspace(workspace)

    if args.fake:
        if not args.task_id:
            print("-fake 模式需要 --task-id（tasks.jsonl 中的脚本任务）", file=sys.stderr)
            return 2
        tasks = {t["id"]: t for t in load_tasks()}
        if args.task_id not in tasks:
            print(f"unknown task id: {args.task_id}", file=sys.stderr)
            return 2
        provider = FakeProvider()
        context = ToolContext(workspace_root=workspace, fake=True,
                              fake_backend=FakeWebBackend())
        task = dict(tasks[args.task_id])  # 完整脚本任务（含 plan）
    else:
        if not args.input:
            print("LIVE 模式需要 --input 用户输入", file=sys.stderr)
            return 2
        if not OpenAICompatProvider.configured():
            print("LIVE 模式需要配置 HARNESS_BENCH_API_KEY / BASE_URL / MODEL_LARGE "
                  "（或改用 -fake）", file=sys.stderr)
            return 2
        provider = OpenAICompatProvider()
        context = ToolContext(workspace_root=workspace, fake=False)
        task = {"id": "live", "type": "research", "input": args.input}
    agent = HarnessAgent(provider, GuardEvaluator(), context, auto_approve=True)
    m = agent.run_task(task, strategy)
    agent.close()
    print(f"\n== run complete ==")
    print(f"task={m.task_id} strategy={m.strategy}")
    print(f"wall={m.wall_ms} ms (llm={m.llm_ms} ms, tool={m.tool_ms} ms)")
    print(f"llm_calls={m.llm_calls} tokens_in={m.tokens_in} tokens_out={m.tokens_out} "
          f"tool_calls={m.tool_calls} approved={m.approved} denied={m.denied}")
    if args.log:
        append_single_log(Path("log"), m, mode="fake" if args.fake else "live")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
