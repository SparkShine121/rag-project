"""lark-cli 只读子进程封装：调用、错误信封解析与多维表格记录分页读取。"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_INSTALL_HINT = "npx @larksuite/cli@latest install"
_STDERR_LIMIT = 500


class LarkCliError(RuntimeError):
    """lark-cli 缺失、超时、非零退出、错误信封或非法 JSON 响应。"""


@dataclass
class RecordPage:
    records: list[dict]
    has_more: bool
    next_offset: int | None


def _try_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _error_detail(payload: Any) -> str | None:
    """从错误信封抽取 error.message 与 error.hint。"""
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        message = str(error.get("message") or "").strip()
        hint = str(error.get("hint") or "").strip()
        parts = [p for p in (message, hint) if p]
        return "；".join(parts) if parts else None
    if isinstance(error, str) and error.strip():
        return error.strip()
    return None


def _failure_detail(code: int, stdout: str, stderr: str) -> str:
    """优先取 stdout/stderr 中的错误信封，否则取 stderr（或 stdout）截断文本。"""
    for text in (stdout, stderr):
        payload = _try_json(text)
        if isinstance(payload, dict) and payload.get("ok") is not True:
            detail = _error_detail(payload)
            if detail:
                return detail
    text = (stderr or stdout).strip()
    if text:
        return text[:_STDERR_LIMIT]
    return f"退出码 {code}"


class LarkCliRunner:
    def __init__(self, binary: str = "lark-cli", identity: str = "user",
                 timeout_secs: int = 60):
        self._binary = binary
        self._identity = identity
        self._timeout_secs = timeout_secs

    def _exec(self, cmd: list[str], cwd: str | None = None) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout_secs,
                check=False,
                cwd=cwd,
            )
        except FileNotFoundError as exc:
            raise LarkCliError(
                f"找不到飞书 CLI：{self._binary}——请先安装：{_INSTALL_HINT}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise LarkCliError(
                f"lark-cli 调用超时（{self._timeout_secs}s）：{' '.join(cmd[:3])}"
            ) from exc

    def run_json(self, args: list[str]) -> dict:
        cmd = [self._binary, *args, "--as", self._identity, "--format", "json"]
        res = self._exec(cmd)
        payload = _try_json(res.stdout)
        if (res.returncode != 0 or not isinstance(payload, dict)
                or payload.get("ok") is not True):
            detail = _failure_detail(res.returncode, res.stdout, res.stderr)
            raise LarkCliError(f"lark-cli 调用失败：{detail}")
        data = payload.get("data")
        if data is None:
            return payload
        if not isinstance(data, dict):
            raise LarkCliError(
                f"lark-cli 返回的 data 不是对象：{type(data).__name__}"
            )
        return data

    def record_page(self, base_token: str, table_id: str,
                    view_id: str | None = None, offset: int = 0,
                    limit: int = 2000) -> RecordPage:
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                self._binary, "base", "+record-list",
                "--base-token", base_token,
                "--table-id", table_id,
                "--format", "ndjson",
                "--output", "records.ndjson",
                "--limit", str(limit),
                "--offset", str(offset),
            ]
            if view_id is not None:
                cmd += ["--view-id", view_id]
            cmd += ["--as", self._identity]
            res = self._exec(cmd, cwd=tmpdir)
            payload = _try_json(res.stdout)
            if (res.returncode != 0 or not isinstance(payload, dict)
                    or ("ok" in payload and payload.get("ok") is not True)):
                detail = _failure_detail(res.returncode, res.stdout, res.stderr)
                raise LarkCliError(f"lark-cli 记录拉取失败：{detail}")
            if payload.get("ok") is True:
                data = payload.get("data")
                if not isinstance(data, dict):
                    raise LarkCliError(
                        f"lark-cli 记录拉取返回的 data 不是对象：{type(data).__name__}"
                    )
                manifest = data
            else:
                manifest = payload
            records_path = Path(tmpdir) / "records.ndjson"
            if not records_path.exists():
                raise LarkCliError("lark-cli 未生成记录文件 records.ndjson")
            records: list[dict] = []
            for lineno, line in enumerate(
                    records_path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise LarkCliError(
                        f"records.ndjson 第 {lineno} 行不是合法 JSON：{exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise LarkCliError(
                        f"records.ndjson 第 {lineno} 行不是 JSON 对象"
                    )
                records.append(record)
            raw_next = manifest.get("next_offset")
            next_offset = (raw_next if isinstance(raw_next, int)
                           and not isinstance(raw_next, bool) else None)
            return RecordPage(
                records=records,
                has_more=bool(manifest.get("has_more", False)),
                next_offset=next_offset,
            )
