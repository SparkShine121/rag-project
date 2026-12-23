from pathlib import Path

import pytest
from pydantic import ValidationError

from ragdb.config import Settings, SourceConfig


def test_defaults():
    s = Settings.load(path=None)
    assert s.port == 8770 and s.interval_secs == 30
    assert s.recall_k == 20 and s.top_k == 5 and s.token_budget == 6000
    assert s.chunk.min_chars == 100 and s.chunk.max_tokens == 500
    assert s.chunk.short_note_tokens == 600
    assert s.embed_model == "BAAI/bge-m3"
    assert s.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert s.device == "mps" and s.dtype == "float16" and s.embed_batch == 32


def test_toml_override(tmp_path: Path):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("port = 9000\ntop_k = 3\n", encoding="utf-8")
    s = Settings.load(path=cfg)
    assert s.port == 9000 and s.top_k == 3
    assert s.interval_secs == 30  # 未覆盖项保持默认


def test_dtype_rejects_invalid(tmp_path: Path):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('dtype = "int8"\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)


def test_env_overrides_toml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("port = 9000\n", encoding="utf-8")
    monkeypatch.setenv("RAGDB_PORT", "7000")
    assert Settings.load(path=cfg).port == 7000


def test_rerank_top_k_default():
    """冒烟实测：5 → 0.7-1.2s 达标且质量零损失（10 → 2.4s）。"""
    assert Settings.load(path=None).rerank_top_k == 5


def test_min_rerank_score_default():
    """近零分下限：实测不相关结果落在 0.0005-0.0008，相关结果 ≥ 0.05。"""
    assert Settings.load(path=None).min_rerank_score == 0.01


# ---------- v1.1 多源配置 ----------

def test_effective_sources_falls_back_to_vault_path(tmp_path: Path):
    from ragdb.config import SourceConfig

    s = Settings.load(path=None).model_copy(update={"vault_path": tmp_path})
    eff = s.effective_sources()
    assert eff == [SourceConfig(name="obsidian", type="obsidian",
                                path=str(tmp_path))]


def test_sources_toml_parsing(tmp_path: Path):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("""
[[sources]]
name = "obsidian"
type = "obsidian"
path = "~/Documents/Obsidian Vault"

[[sources]]
name = "docs"
type = "github"
repo = "owner/repo"
ref = "main"
token_env = "GITHUB_TOKEN"
""", encoding="utf-8")
    s = Settings.load(path=cfg)
    assert [x.name for x in s.sources] == ["obsidian", "docs"]
    assert s.sources[1].repo == "owner/repo"
    assert s.sources[1].token_env == "GITHUB_TOKEN"
    assert s.effective_sources() == s.sources  # 已显式配置时不回退


@pytest.mark.parametrize("toml,reason", [
    ((
        '[[sources]]\nname = "a"\ntype = "obsidian"\npath = "/tmp/x"\n'
        '[[sources]]\nname = "a"\ntype = "obsidian"\npath = "/tmp/y"\n'
     ), "重名"),
    ('[[sources]]\nname = "g"\ntype = "github"\n', "github 缺 repo"),
    ('[[sources]]\nname = "o"\ntype = "obsidian"\n', "obsidian 缺 path"),
])
def test_sources_validation_errors(tmp_path: Path, toml: str, reason: str):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text(toml, encoding="utf-8")
    with pytest.raises(Exception, match=reason):
        Settings.load(path=cfg)


@pytest.mark.parametrize("bad", ["a/b", "", "  ", "a//b"])
def test_source_name_forbids_slash_and_blank(bad: str):
    """终审 C1：前缀碰撞会让文档每轮 deleted→added 抖动，name 必须是单段标识。"""
    with pytest.raises(Exception, match="name"):
        SourceConfig(name=bad, type="obsidian", path="/tmp/x")


# ---------- v1.2 多类型过滤配置 ----------

def test_ingest_defaults():
    s = Settings.load(path=None)
    assert s.ingest.max_file_mb == 50
    assert s.ingest.max_files_per_source == 5000
    for ext in (".md", ".pdf", ".py", ".ts", ".json"):
        assert ext in s.ingest.include_exts
    assert "node_modules" in s.ingest.exclude_dirs
    assert ".git" in s.ingest.exclude_dirs


def test_ingest_toml_parsing(tmp_path: Path):
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('[ingest]\nmax_file_mb = 20\ninclude_exts = [".md", ".pdf"]\n',
                   encoding="utf-8")
    s = Settings.load(path=cfg)
    assert s.ingest.max_file_mb == 20
    assert s.ingest.include_exts == [".md", ".pdf"]


def test_effective_ingest_source_override():
    s = Settings.load(path=None)
    cfg = SourceConfig(name="a", type="folder", path="/tmp/x",
                       include_exts=[".md"], max_file_mb=10)
    eff = s.effective_ingest(cfg)
    assert eff.include_exts == [".md"]
    assert eff.max_file_mb == 10
    assert eff.max_files_per_source == 5000  # 未覆盖项取全局


def test_effective_ingest_global_fallback():
    s = Settings.load(path=None)
    cfg = SourceConfig(name="a", type="folder", path="/tmp/x")
    assert s.effective_ingest(cfg) == s.ingest


def test_recall_defaults(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_RECALL_MODE", raising=False)
    monkeypatch.delenv("RAGDB_RRF_K", raising=False)
    s = Settings.load(path=None)
    assert s.recall_mode == "hybrid"
    assert s.rrf_k == 60


def test_recall_toml_and_env_override(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RAGDB_RECALL_MODE", raising=False)
    monkeypatch.delenv("RAGDB_RRF_K", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('recall_mode = "dense"\nrrf_k = 30\n', encoding="utf-8")
    s = Settings.load(path=cfg)
    assert s.recall_mode == "dense" and s.rrf_k == 30
    monkeypatch.setenv("RAGDB_RRF_K", "10")
    # RAGDB_ 环境变量优先于 toml（既有 load 语义）
    assert Settings.load(path=cfg).rrf_k == 10
    assert Settings.load(path=cfg).recall_mode == "dense"


def test_recall_mode_rejects_unknown(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RAGDB_RECALL_MODE", raising=False)
    monkeypatch.delenv("RAGDB_RRF_K", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('recall_mode = "bm25"\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)


def test_rrf_k_rejects_nonpositive(tmp_path: Path, monkeypatch):
    """rrf_k=0/-1 会让 RRFReranker 在检索期抛异常 → 必须在配置期拒绝。"""
    monkeypatch.delenv("RAGDB_RECALL_MODE", raising=False)
    monkeypatch.delenv("RAGDB_RRF_K", raising=False)
    for bad in (0, -1):
        cfg = tmp_path / f"ragdb-{bad}.toml"
        cfg.write_text(f"rrf_k = {bad}\n", encoding="utf-8")
        with pytest.raises(ValidationError):
            Settings.load(path=cfg)


# ---------- v1.4 检索分组键 ----------

def test_retrieval_group_key_defaults(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_GROUP_BY", raising=False)
    monkeypatch.delenv("RAGDB_MAX_CHUNKS_PER_NOTE", raising=False)
    monkeypatch.delenv("RAGDB_SNIPPET_TOKEN_CAP", raising=False)
    s = Settings.load(path=None)
    assert s.group_by == "note"
    assert s.max_chunks_per_note == 0
    assert s.snippet_token_cap == 1200


def test_group_by_rejects_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_GROUP_BY", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text('group_by = "x"\n', encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)


def test_max_chunks_per_note_accepts_zero_as_unlimited(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_MAX_CHUNKS_PER_NOTE", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("max_chunks_per_note = 0\n", encoding="utf-8")
    assert Settings.load(path=cfg).max_chunks_per_note == 0


def test_max_chunks_per_note_rejects_negative(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAGDB_MAX_CHUNKS_PER_NOTE", raising=False)
    cfg = tmp_path / "ragdb.toml"
    cfg.write_text("max_chunks_per_note = -1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings.load(path=cfg)


# ---------- feishu 数据源配置 ----------

def test_feishu_requires_docs_or_bitables():
    with pytest.raises(ValueError, match="docs|bitables"):
        SourceConfig(name="feishu", type="feishu")


@pytest.mark.parametrize("field", ["docs", "bitables"])
@pytest.mark.parametrize("bad_item", ["", "   ", "\t"])
def test_feishu_rejects_blank_items(field: str, bad_item: str):
    with pytest.raises(ValueError, match="docs|bitables"):
        SourceConfig(name="feishu", type="feishu", **{field: [bad_item]})


def test_feishu_accepts_docs_and_identity():
    cfg = SourceConfig(name="feishu", type="feishu", docs=["docxToken"],
                       identity="bot")
    assert cfg.docs == ["docxToken"]
    assert cfg.bitables is None and cfg.identity == "bot"


def test_feishu_defaults():
    cfg = SourceConfig(name="feishu", type="feishu", bitables=["baseToken"])
    assert cfg.cli_bin == "lark-cli"
    assert cfg.identity == "user"
    assert cfg.timeout_secs == 60


@pytest.mark.parametrize("bad", [0, -1])
def test_feishu_timeout_must_be_positive(bad: int):
    with pytest.raises(ValidationError):
        SourceConfig(name="feishu", type="feishu", docs=["docxToken"],
                     timeout_secs=bad)
