r"""清除运行日志：删除本目录下所有 *.log 文件（保留脚本与其它文件）。

用途：测试前清除旧日志，保证 log/ 只包含本轮测试的输出。

用法（在项目根目录）：
    python log\clean.py            # 清除 log\*.log
    python log\clean.py <目录>     # 清除指定目录下的 *.log（供测试使用）

零第三方依赖，仅标准库；不会删除 .log 以外的任何文件。
"""

from __future__ import annotations

import sys
from pathlib import Path


def clean_logs(target: Path) -> int:
    """删除 target 目录下所有 *.log，返回删除数量。"""
    removed = 0
    for f in sorted(target.glob("*.log")):
        f.unlink()
        print(f"removed: {f.name}")
        removed += 1
    print(f"done: {removed} log file(s) removed from {target}")
    return removed


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    target = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent
    clean_logs(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
