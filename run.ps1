# 一键复现脚本：对照实验 -> 编排模式对比 -> 图表 -> 测试（Windows PowerShell，Python 3.10+）
# 用法：.\run.ps1            （默认含测试）
#       .\run.ps1 -SkipTests
param(
    [int]$Repeats = 3,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

Write-Host "== 1/5 benchmark: normal (13 tasks x 5 strategies x $Repeats repeats, -fake offline) =="
python -m harness bench --repeats $Repeats --charts
if ($LASTEXITCODE -ne 0) { throw "benchmark failed" }

Write-Host "== 2/5 benchmark: maas (adaptive sampling orchestration) =="
python -m harness bench --scheduler maas --repeats $Repeats --out results/maas --charts
if ($LASTEXITCODE -ne 0) { throw "maas benchmark failed" }

Write-Host "== 3/5 benchmark: gptswarm (plan-once + parallel DAG, -fake only) =="
python -m harness bench --scheduler gptswarm --repeats $Repeats --out results/gptswarm --charts
if ($LASTEXITCODE -ne 0) { throw "gptswarm benchmark failed" }

Write-Host "== 4/5 live smoke (real web search, no API key needed) =="
python -m harness search --query "LLM agent scheduling optimization"
if ($LASTEXITCODE -ne 0) { Write-Host "live search skipped/failed (network may be offline)" }

if ($SkipTests) {
    Write-Host "== 5/5 tests skipped =="
} else {
    Write-Host "== 5/5 clean logs (log\*.log) then tests =="
    python log\clean.py
    if ($LASTEXITCODE -ne 0) { throw "clean.py failed" }
    python -m unittest discover -s test -t .
    if ($LASTEXITCODE -ne 0) { throw "tests failed" }
}

Write-Host "done: see results\summary.csv, results\maas\summary.csv, results\gptswarm\summary.csv and *.svg"
Write-Host "      test logs: log\<策略名>.log (7 strategies)"
