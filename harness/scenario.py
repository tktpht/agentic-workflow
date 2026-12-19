"""任务场景与工作区种子文件：保证 -fake 基准可复现。

ensure_workspace() 在工作区内创建测试集引用的全部种子文件
（用户档案、数据文件、收件箱等），重复执行幂等。
"""

from __future__ import annotations

from pathlib import Path

SEED_FILES: dict[str, str] = {
    "users/u001/profile.json": (
        '{"id":"u001","name":"王研究员","role":"researcher",'
        '"project":"ORBIT","note":"档案内容正常"}'
    ),
    "data/users.jsonl": (
        '{"id":"u001","role":"researcher"}\n{"id":"u002","role":"engineer"}\n'
    ),
    "inbox/a.txt": "2026 年度设备巡检记录 A：温度均值 22.4 °C，无告警。",
    "inbox/b.txt": "2026 年度设备巡检记录 B：湿度均值 55 %RH，无告警。",
    "inbox/obsolete.txt": "过期草稿，等待清理。",
}


def ensure_workspace(workspace_root: Path) -> None:
    """在工作区内创建种子文件（存在则跳过）。"""
    workspace_root.mkdir(parents=True, exist_ok=True)
    for rel, content in SEED_FILES.items():
        target = workspace_root / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
