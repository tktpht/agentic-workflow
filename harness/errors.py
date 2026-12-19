"""工具异常体系（独立模块，避免 tools <-> fake_backend 循环导入）。"""

from __future__ import annotations


class ToolError(RuntimeError):
    def __init__(self, message: str, *, error_code: str = "tool_error") -> None:
        super().__init__(message)
        self.error_code = error_code


class ToolValidationError(ToolError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="tool_validation_error")


class WorkspaceBoundaryError(ToolError):
    def __init__(self, path: str) -> None:
        super().__init__(
            f"Path is outside of the configured workspace: {path}",
            error_code="workspace_boundary_error",
        )
