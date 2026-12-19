"""Guard 风险判定：。

策略表：
  list_dir / read_file / web_search / https web_fetch -> ALLOW
  write_file / delete_file（工作区内）                      -> ASK（无 UI 模式由审批策略自动处理）
  工作区外路径、非 HTTPS 抓取、未知工具                     -> DENY / ASK
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse

from .tools import ToolContext


class GuardAction(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class GuardDecision:
    action: GuardAction
    risk: str
    reason: str


class GuardEvaluator:
    def evaluate(
        self,
        tool_name: str,
        arguments: dict,
        context: ToolContext,
    ) -> GuardDecision:
        if tool_name in {"list_dir", "read_file"}:
            boundary = self._check_path(arguments, context)
            if boundary is not None:
                return boundary
            return GuardDecision(GuardAction.ALLOW, "low", "工作区内只读操作")

        if tool_name in {"write_file", "delete_file"}:
            boundary = self._check_path(arguments, context)
            if boundary is not None:
                return boundary
            risk = "high" if tool_name == "delete_file" else "medium"
            return GuardDecision(
                GuardAction.ASK,
                risk,
                "该操作会修改工作区文件，需要本次调用审批",
            )

        if tool_name == "web_search":
            return GuardDecision(GuardAction.ALLOW, "low", "只读联网搜索")

        if tool_name == "web_fetch":
            url = str(arguments.get("url", ""))
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.netloc:
                return GuardDecision(
                    GuardAction.DENY,
                    "high",
                    "仅允许具有有效主机名的 HTTPS URL",
                )
            return GuardDecision(GuardAction.ALLOW, "low", "受控 HTTPS 只读抓取")

        return GuardDecision(GuardAction.ASK, "unknown", "未知工具默认需要人工审批")

    def _check_path(self, arguments: dict, context: ToolContext) -> GuardDecision | None:
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            return None
        try:
            context.resolve_in_workspace(raw_path)
        except Exception:
            return GuardDecision(
                GuardAction.DENY,
                "critical",
                "路径解析后位于工作区之外",
            )
        return None
