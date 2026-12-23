from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from ragdb.ingest.lark_cli import LarkCliError, LarkCliRunner

FAKE_CLI = Path(__file__).parent / "fake_lark_cli.py"


def _write_wrapper(tmp_path: Path, name: str = "lark-cli") -> Path:
    wrapper = tmp_path / name
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_CLI}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    return wrapper


def _setup_fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                scenario: dict) -> tuple[Path, Path]:
    wrapper = _write_wrapper(tmp_path)
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(scenario, ensure_ascii=False),
                             encoding="utf-8")
    log_path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LARK_SCENARIO", str(scenario_path))
    monkeypatch.setenv("FAKE_LARK_LOG", str(log_path))
    return wrapper, log_path


def _calls(log_path: Path) -> list[list[str]]:
    return [json.loads(line) for line in
            log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_run_json_parses_docs_and_passes_flags(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch):
    wrapper, log_path = _setup_fake(tmp_path, monkeypatch, {
        "docs": {
            "https://x/docx/abc": {
                "document_id": "abc",
                "revision_id": "rev1",
                "content": "# T\n正文",
            },
        },
    })
    runner = LarkCliRunner(binary=str(wrapper))
    data = runner.run_json([
        "docs", "+fetch", "--doc", "https://x/docx/abc",
        "--doc-format", "markdown",
    ])
    assert data["document"]["content"] == "# T\n正文"
    assert data["document"]["document_id"] == "abc"

    argv = _calls(log_path)[0]
    assert "--doc" in argv and "https://x/docx/abc" in argv
    idx = argv.index("--doc-format")
    assert argv[idx + 1] == "markdown"
    as_idx = argv.index("--as")
    assert argv[as_idx + 1] == "user"
    fmt_idx = argv.index("--format")
    assert argv[fmt_idx + 1] == "json"


def test_run_json_identity_bot(tmp_path: Path,
                               monkeypatch: pytest.MonkeyPatch):
    wrapper, log_path = _setup_fake(tmp_path, monkeypatch, {
        "docs": {"tok": {"document_id": "tok", "content": "x"}},
    })
    runner = LarkCliRunner(binary=str(wrapper), identity="bot")
    runner.run_json(["docs", "+fetch", "--doc", "tok"])
    argv = _calls(log_path)[0]
    as_idx = argv.index("--as")
    assert argv[as_idx + 1] == "bot"


def test_run_json_error_envelope_includes_message_and_hint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    wrapper, _ = _setup_fake(tmp_path, monkeypatch, {
        "docs": {
            "tok": {"error": {
                "message": "permission denied",
                "hint": "run lark-cli auth login",
            }},
        },
    })
    runner = LarkCliRunner(binary=str(wrapper))
    with pytest.raises(LarkCliError) as exc:
        runner.run_json(["docs", "+fetch", "--doc", "tok"])
    msg = str(exc.value)
    assert "permission denied" in msg
    assert "run lark-cli auth login" in msg


def test_run_json_non_json_stderr_nonzero_exit(tmp_path: Path):
    script = tmp_path / "bad-cli"
    script.write_text("#!/bin/sh\necho 'boom stderr text' >&2\nexit 2\n",
                      encoding="utf-8")
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError) as exc:
        runner.run_json(["docs", "+fetch", "--doc", "tok"])
    assert "boom stderr text" in str(exc.value)


def test_run_json_timeout(tmp_path: Path):
    script = tmp_path / "slow-cli"
    script.write_text("#!/bin/sh\nexec sleep 2\n", encoding="utf-8")
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script), timeout_secs=0.1)
    with pytest.raises(LarkCliError, match="超时"):
        runner.run_json(["docs", "+fetch", "--doc", "tok"])


def test_run_json_non_utf8_stderr_raises_lark_cli_error(tmp_path: Path):
    script = tmp_path / "binary-cli"
    script.write_bytes(
        b"#!/bin/sh\nprintf '\\377\\376 bad bytes\\n' >&2\nexit 3\n"
    )
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError, match="bad bytes"):
        runner.run_json(["docs", "+fetch", "--doc", "tok"])


def test_run_json_missing_binary_hint(tmp_path: Path):
    runner = LarkCliRunner(binary=str(tmp_path / "no-such-lark-cli"))
    with pytest.raises(LarkCliError) as exc:
        runner.run_json(["docs", "+fetch", "--doc", "tok"])
    msg = str(exc.value)
    assert "找不到飞书 CLI" in msg
    assert "npx @larksuite/cli@latest install" in msg


def test_run_json_without_data_returns_whole_payload(tmp_path: Path):
    script = tmp_path / "no-data-cli"
    script.write_text(
        '#!/bin/sh\necho \'{"ok": true, "foo": "bar"}\'\n', encoding="utf-8")
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    assert runner.run_json(["docs", "+fetch"]) == {"ok": True, "foo": "bar"}


def test_run_json_non_dict_data_raises(tmp_path: Path):
    script = tmp_path / "list-data-cli"
    script.write_text(
        '#!/bin/sh\necho \'{"ok": true, "data": ["x"]}\'\n', encoding="utf-8")
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError, match="data"):
        runner.run_json(["docs", "+fetch"])


def test_record_page_pagination_and_flags(tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch):
    wrapper, log_path = _setup_fake(tmp_path, monkeypatch, {
        "records": {
            "base/tbl": {"records": [
                {"record_id": "rec1", "标题": "A"},
                {"record_id": "rec2", "标题": "B"},
                {"record_id": "rec3", "标题": "C"},
            ]},
        },
    })
    runner = LarkCliRunner(binary=str(wrapper))

    page1 = runner.record_page("base", "tbl", offset=0, limit=2)
    assert page1.records == [
        {"record_id": "rec1", "标题": "A"},
        {"record_id": "rec2", "标题": "B"},
    ]
    assert page1.has_more is True
    assert page1.next_offset == 2

    page2 = runner.record_page("base", "tbl", offset=2, limit=2, view_id="vew1")
    assert page2.records == [{"record_id": "rec3", "标题": "C"}]
    assert page2.has_more is False
    assert page2.next_offset is None

    calls = _calls(log_path)
    first, second = calls[0], calls[1]
    assert "--format" in second
    idx = second.index("--format")
    assert second[idx + 1] == "ndjson"
    out_idx = second.index("--output")
    assert second[out_idx + 1] == "records.ndjson"
    v_idx = second.index("--view-id")
    assert second[v_idx + 1] == "vew1"
    assert "--view-id" not in first
    for call, offset in ((first, "0"), (second, "2")):
        as_idx = call.index("--as")
        assert call[as_idx + 1] == "user"
        off_idx = call.index("--offset")
        assert call[off_idx + 1] == offset
        lim_idx = call.index("--limit")
        assert call[lim_idx + 1] == "2"


def test_record_page_accepts_envelope_manifest(tmp_path: Path):
    script = tmp_path / "envelope-cli"
    script.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' '{\"record_id\":\"r1\",\"标题\":\"A\"}' > records.ndjson\n"
        "echo '{\"ok\":true,\"data\":{\"records_count\":1,"
        "\"has_more\":true,\"next_offset\":5}}'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    page = runner.record_page("base", "tbl")
    assert page.records == [{"record_id": "r1", "标题": "A"}]
    assert page.has_more is True
    assert page.next_offset == 5


@pytest.mark.parametrize("data", ["bad", [], 123])
def test_record_page_envelope_non_dict_data_raises(tmp_path: Path,
                                                   data: object):
    script = tmp_path / "bad-data-cli"
    script.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' '{\"record_id\":\"r1\"}' > records.ndjson\n"
        f"echo '{{\"ok\":true,\"data\":{json.dumps(data)}}}'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError, match="data"):
        runner.record_page("base", "tbl")


def test_record_page_missing_ndjson_file_raises(tmp_path: Path):
    script = tmp_path / "no-file-cli"
    script.write_text(
        '#!/bin/sh\necho \'{"records_count":0,"has_more":false,'
        '"next_offset":null}\'\n',
        encoding="utf-8",
    )
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError, match="records.ndjson"):
        runner.record_page("base", "tbl")


def test_record_page_invalid_ndjson_line_raises(tmp_path: Path):
    script = tmp_path / "bad-ndjson-cli"
    script.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' 'not-json' > records.ndjson\n"
        "echo '{\"records_count\":1,\"has_more\":false,\"next_offset\":null}'\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    runner = LarkCliRunner(binary=str(script))
    with pytest.raises(LarkCliError, match="JSON"):
        runner.record_page("base", "tbl")


def test_record_page_error_envelope(tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch):
    wrapper, _ = _setup_fake(tmp_path, monkeypatch, {
        "records": {"base/tbl": {"error": "table not found"}},
    })
    runner = LarkCliRunner(binary=str(wrapper))
    with pytest.raises(LarkCliError, match="table not found"):
        runner.record_page("base", "tbl")
