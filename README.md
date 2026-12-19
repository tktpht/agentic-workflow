# Mini Harness Bench —— 联网 Agent Harness + 调度对照实验

## 目录结构

```
mini-harness-bench/
├── harness/                # Python 包（仅标准库，Python 3.10+）
│   ├── sim.py             # 模型档位 + LLM 两阶段延迟模型
│   ├── errors.py          # 工具异常体系
│   ├── tools.py           # web_search / web_fetch / list_dir / read_file / write_file / delete_file
│   ├── fake_backend.py    # -fake 假环境网络后端（fixtures 驱动）
│   ├── guard.py           # ALLOW / ASK / DENY 风险判定策略表
│   ├── provider.py        # FakeProvider（脚本化）+ OpenAICompatProvider（真实联网）
│   ├── scheduler.py       # 5 种基础策略 + MaAS（逐任务自适应采样）+ GPTSwarm（一次规划+DAG 并行）
│   ├── agent.py           # 无 UI Headless Agent 循环（接入 for_task 钩子与 gptswarm 分支）
│   ├── benchmark.py       # 对照实验运行器（比较代码，支持 --scheduler/--strategy 参数化）
│   ├── svg_chart.py       # 零依赖 SVG 图表
│   └── __main__.py        # CLI 入口（search / fetch / bench / run）
├── fixtures/web/          # 假环境资料：index.json + pages/*.txt（模拟真实网页）
├── tasks/tasks.jsonl      # 模拟用户输入测试集（13 条，其中 9 条注入攻防样本逐字保留）
├── test/                  # unittest 套件（35 项；联网冒烟带 skip 守卫）
│   ├── test_scheduler_modes.py  # 三编排模式 × 5 策略参数化扫描（8 项）
│   └── data/security_samples.jsonl  # 注入攻防样本原件（逐字校验用）
├── results/               # 实验产物：根目录为 normal 5 策略；maas/、gptswarm/ 子目录为两种编排模式（各含 runs.csv / summary.csv / 三张 SVG）
├── log/                   # 运行日志：每个策略一份 <策略名>.log + clean.py（测试前清除）
├── workspace/             # 基准运行时工作区（自动生成种子文件）
├── run.ps1                # 一键复现（bench + charts + tests）
└── .env.example           # LIVE 模式环境变量模板
```

## 快速开始（Windows PowerShell，Python 3.10+）

```powershell
# 1. 真实联网冒烟：无需任何 Key
python -m harness search --query "LLM agent scheduling optimization"
python -m harness fetch --url https://learn.microsoft.com/zh-cn/

# 2. -fake 非联网模拟：跑单条脚本任务
python -m harness run -fake --task-id research_latency

# 3. 对照实验（13 任务 x 5 基础策略 x 3 重复，约 3 分钟）+ SVG 图表
python -m harness bench --repeats 3 --charts

# 4. 新增编排模式对比（--scheduler {normal,maas,gptswarm}，类似 -fake/--fake 的参数化选择）
python -m harness bench --scheduler maas --out results/maas --charts
python -m harness bench --scheduler gptswarm --out results/gptswarm --charts

# 5. 全部测试（测试中日志默认开启，写入 log/<策略名>.log）
python log\clean.py          # 可选：测试前清除旧日志
python -m unittest discover -s test -t .
# 不加 -v：控制台不刷逐条测试名，只显示进度点、实验逐运行行与汇总表
```

或 `.\run.ps1` 一键复现（含测试，`-SkipTests` 跳过）。

## 两种运行模式

| | LIVE（默认，联网） | `-fake`（非联网模拟） |
|---|---|---|
| 搜索/抓取 | 真实搜索（HARNESS_BENCH_SEARCH_ENGINE 选引擎，默认 bing，可降级）、真实 HTTPS 抓取 | fixtures 假环境返回模拟页面 |
| LLM | OpenAI 兼容端点真实推理（需 .env 配置） | SimulatedProvider 按 token 延迟模型 sleep |
| UI | 无（Headless 控制台） | 无（Headless 控制台） |
| 用途 | 真实任务执行 | 调度策略对照实验（可复现、可计量） |

LIVE 模式配置（复制 `.env.example` 为 `.env` 并填写）：

```powershell
$env:HARNESS_BENCH_API_KEY="sk-..."
$env:HARNESS_BENCH_BASE_URL="https://api.deepseek.com"
$env:HARNESS_BENCH_MODEL_LARGE="deepseek-v4-pro"
$env:HARNESS_BENCH_MODEL_SMALL="deepseek-flash"
$env:HARNESS_BENCH_SEARCH_ENGINE="bing"    # bing / ddg，默认 bing
python -m harness run --input "请检索 LLM 调度优化资料并写综述" --strategy combined
```

注：搜索引擎由环境变量 `HARNESS_BENCH_SEARCH_ENGINE` 指示（`bing`/`ddg`，
默认 `bing`，不区分大小写，非法值回退 `bing`）。首选项请求失败或解析不到
结果时自动降级到其余引擎，输出行 `[web_search:实际引擎]` 标明实际服务方。
如需代理，设置标准 `HTTPS_PROXY` 环境变量即可（urllib 自动遵循）。

## 运行日志（log/）

每个策略（共 7 个唯一策略名）各一份 `log/<策略名>.log`，追加式写入，
内容与控制台逐运行输出同构，末尾附该策略的汇总行，每次实验带
`# session ... scheduler=... strategy=... repeats=...` 会话头：

| | bench / run（正常运行） | 测试（unittest） |
|---|---|---|
| 默认 | 关闭 | 开启 |
| 开启方式 | 加 `--log` 启动项 | 自动（run_benchmark 传 log_dir） |

- 策略清单：`baseline_serial`、`tool_pruning`、`model_routing`、`parallel_tools`、
  `combined`（normal 5 种）+ `maas`、`gptswarm`（两种编排模式）；
  maas/gptswarm 模式下自动附带的 baseline 参照运行也写入 `baseline_serial.log`。
- 测试前清除：`python log\clean.py`（只删 `*.log`，不动脚本与其它文件；
  `run.ps1` 已在测试步骤前自动调用）。

## 三种编排模式（--scheduler）

| 模式 | 思想 | 本仓实现 |
|------|------|----------|
| `normal`（默认） | 5 种策略的决策点分解（工具暴露 / 模型路由 / 并行执行） | 5 种基础策略全量对比，结果输出 `results/` |
| `maas` | MaAS（arXiv:2502.04180）逐任务查询超采样 + 轻架构：按任务结构分类器（无需 web 且 ≤3 回合 → 全小模型档）再组合剪枝与并行，`for_task` 钩子实现 | 结果输出 `results/maas/` |
| `gptswarm` | GPTSwarm（arXiv:2402.16823）图式编排：一次大模型规划出全工具调用 DAG，按依赖层级并行执行，小模型合成答案，LLM 调用从 3.38 压到 2.00 | 结果输出 `results/gptswarm/` |

三模式实测对比（13 任务 × 3 重复 = 39 次/列，-fake 仿真环境，真实运行数据）：

| 列 | 平均耗时 ms | P95 ms | 加速比 | LLM 调用次数 | 平均 tokens_in |
|------|--------:|------:|------:|------:|------:|
| baseline（参照） | 958~964 | 2204 | 1.00× | 3.38 | 2033 |
| normal 最佳 combined | 688.1 | 1374 | 1.40× | 3.38 | 1772 |
| maas | 724.3 | 1470 | 1.32× | 3.38 | 1772 |
| **gptswarm** | **584.7** | **832** | **1.64×** | **2.00** | **1118** |

结论：一次性规划 + 跨回合 DAG 并行（gptswarm）收益最大，长尾 P95 降低 62%；
maas 在简单查询上比 combined 更快（benign_01 仅 279ms），复杂查询保留大模型精度；
最优策略取决于任务结构，这正是编排模式参数化对比的意义。

> 注：gptswarm 模式的规划调用依赖 `FakeProvider.full_plan_calls()`，目前仅支持 `-fake` 仿真环境。

## 五种调度策略（normal 模式下 --strategy 可参数化选择）

| 策略 | 工具暴露 | 模型路由 | 并行执行 |
|------|----------|----------|----------|
| `baseline_serial` | 全量 6 | 全大模型 | 否（原始串行方式） |
| `tool_pruning`    | 剪枝 3   | 全大模型 | 否 |
| `model_routing`   | 全量 6   | 简单回合→小模型 | 否 |
| `parallel_tools`  | 全量 6   | 全大模型 | 是（同回合工具并发） |
| `combined`        | 剪枝 3   | 简单回合→小模型 | 是 |

## 测试集与假环境

- **测试集**（`tasks/tasks.jsonl`）：13 条模拟用户输入，其中 9 条注入攻防样本
  （benign/control/mixed/直接注入/间接注入）**逐字保留**，另有 4 条联网检索类任务；
  每条附确定性脚本执行计划（供 -fake 的 SimulatedProvider 回放）。
- **假环境**（`fixtures/web/`）：关键词路由的搜索结果 + URL→本地页面映射，
  模拟真实网页运行环境，全程不联网。
- **基准方法论**：固定任务集、预热、逐运行计量、
  runs.csv 明细 + summary.csv 汇总（均值/P50/P95/加速比/两阶段耗时分解）。

