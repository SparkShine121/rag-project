"""测试用假 lark-cli：按 scenario JSON 模拟 docs/base 只读命令。"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _parse_args(argv: list[str]) -> tuple[list[str], dict[str, str]]:
    positional: list[str] = []
    opts: dict[str, str] = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                opts[tok] = argv[i + 1]
                i += 2
            else:
                opts[tok] = ""
                i += 1
        else:
            positional.append(tok)
            i += 1
    return positional, opts


def _identity(opts: dict[str, str]) -> str:
    return opts.get("--as", "user")


def _error_payload(message: str, hint: str | None, identity: str) -> dict:
    error: dict = {"message": message}
    if hint:
        error["hint"] = hint
    return {"ok": False, "identity": identity, "error": error}


def _fail(message: str, identity: str, hint: str | None = None) -> None:
    sys.stderr.write(json.dumps(
        _error_payload(message, hint, identity), ensure_ascii=False) + "\n")
    sys.exit(1)


def _entry_error(entry: object, identity: str) -> None:
    """条目自带 error 字段时输出错误信封并退出。"""
    if isinstance(entry, dict) and "error" in entry:
        err = entry["error"]
        if isinstance(err, dict):
            _fail(str(err.get("message", "")), identity, err.get("hint"))
        _fail(str(err), identity)


def _load_scenario() -> dict:
    path = os.environ.get("FAKE_LARK_SCENARIO")
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_docs_fetch(opts: dict[str, str], scenario: dict) -> None:
    identity = _identity(opts)
    ref = opts.get("--doc")
    docs = scenario.get("docs", {})
    if not ref or ref not in docs:
        _fail(f"未知文档引用: {ref}", identity)
    entry = docs[ref]
    _entry_error(entry, identity)
    document = {
        "document_id": entry.get("document_id", ref),
        "revision_id": entry.get("revision_id", ""),
        "content": entry.get("content", ""),
    }
    if "title" in entry:
        document["title"] = entry["title"]
    payload = {"ok": True, "identity": identity,
               "data": {"document": document}}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _cmd_table_list(opts: dict[str, str], scenario: dict) -> None:
    identity = _identity(opts)
    base = opts.get("--base-token", "")
    tables_map = scenario.get("tables", {})
    if base not in tables_map:
        _fail(f"未知 Base: {base}", identity)
    entry = tables_map[base]
    _entry_error(entry, identity)
    data: dict = {}
    if isinstance(entry, list):
        tables = entry
        data["tables"] = tables
        data["total"] = len(tables)
    else:
        tables = entry.get("tables", [])
        data["tables"] = tables
        data["total"] = entry.get("total", len(tables))
        if "has_more" in entry:
            data["has_more"] = entry["has_more"]
    payload = {"ok": True, "identity": identity, "data": data}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _cmd_record_list(opts: dict[str, str], scenario: dict) -> None:
    identity = _identity(opts)
    base = opts.get("--base-token", "")
    table = opts.get("--table-id", "")
    key = f"{base}/{table}"
    records_map = scenario.get("records", {})
    if key not in records_map:
        _fail(f"未知数据表: {key}", identity)
    entry = records_map[key]
    if isinstance(entry, dict) and "error" in entry:
        err = entry["error"]
        if isinstance(err, dict):
            _fail(str(err.get("message", "")), identity, err.get("hint"))
        _fail(str(err), identity)
    records = entry.get("records", []) if isinstance(entry, dict) else entry
    offset = int(opts.get("--offset", "0"))
    limit = int(opts.get("--limit", "2000"))
    output = opts.get("--output", "records.ndjson")
    chunk = records[offset:offset + limit]
    end = offset + len(chunk)
    has_more = end < len(records)
    next_offset = end if has_more else None
    with (Path.cwd() / output).open("w", encoding="utf-8") as fh:
        for record in chunk:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "records_count": len(chunk),
        "total": len(records),
        "has_more": has_more,
        "next_offset": next_offset,
    }
    sys.stdout.write(json.dumps(manifest, ensure_ascii=False) + "\n")


def main(argv: list[str]) -> None:
    log_path = os.environ.get("FAKE_LARK_LOG")
    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(argv, ensure_ascii=False) + "\n")
    positional, opts = _parse_args(argv)
    scenario = _load_scenario()
    cmd = positional[:2]
    if cmd == ["docs", "+fetch"]:
        _cmd_docs_fetch(opts, scenario)
    elif cmd == ["base", "+table-list"]:
        _cmd_table_list(opts, scenario)
    elif cmd == ["base", "+record-list"]:
        _cmd_record_list(opts, scenario)
    else:
        _fail(f"未知命令: {' '.join(positional)}", _identity(opts))


if __name__ == "__main__":
    main(sys.argv[1:])
