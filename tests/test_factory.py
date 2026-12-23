"""来源装配工厂测试：配置 → 连接器实例的分发与鉴权。"""

import pytest

from ragdb.config import Settings, SourceConfig
from ragdb.ingest.connector import ObsidianConnector
from ragdb.ingest.factory import build_connectors
from ragdb.ingest.feishu import FeishuConnector
from ragdb.ingest.github import GitHubConnector
from ragdb.ingest.multi import MultiSourceConnector


def _settings(*sources: SourceConfig) -> Settings:
    return Settings(sources=list(sources))


def test_obsidian_source_builds_obsidian_connector(tmp_path):
    cfg = SourceConfig(name="obsidian", type="obsidian", path=str(tmp_path))
    items = build_connectors(_settings(cfg))
    assert len(items) == 1
    assert items[0][0].name == "obsidian"
    assert isinstance(items[0][1], ObsidianConnector)


def test_github_source_builds_github_connector_anonymous():
    cfg = SourceConfig(name="docs", type="github", repo="o/r")
    items = build_connectors(_settings(cfg))
    assert isinstance(items[0][1], GitHubConnector)


def test_github_token_from_env(monkeypatch):
    cfg = SourceConfig(name="docs", type="github", repo="o/r",
                       token_env="MY_TOKEN")
    monkeypatch.setenv("MY_TOKEN", "tok-xyz")
    items = build_connectors(_settings(cfg))
    assert items[0][1]._token == "tok-xyz"


def test_github_token_env_missing_rejects():
    cfg = SourceConfig(name="docs", type="github", repo="o/r",
                       token_env="MISSING_TOKEN_XYZ")
    with pytest.raises(ValueError, match="MISSING_TOKEN_XYZ"):
        build_connectors(_settings(cfg))


def test_feishu_source_builds_connector(tmp_path):
    fake = tmp_path / "lark-cli"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    cfg = SourceConfig(name="feishu", type="feishu", docs=["tok123"],
                       cli_bin=str(fake))
    items = build_connectors(_settings(cfg))
    assert len(items) == 1
    assert items[0][0].name == "feishu"
    assert isinstance(items[0][1], FeishuConnector)


def test_feishu_missing_cli_rejects():
    cfg = SourceConfig(name="feishu", type="feishu", docs=["tok123"],
                       cli_bin="definitely-missing-lark-cli-xyz")
    with pytest.raises(ValueError, match="lark-cli|安装|auth") as exc_info:
        build_connectors(_settings(cfg))
    msg = str(exc_info.value)
    assert "feishu" in msg
    assert "definitely-missing-lark-cli-xyz" in msg
    assert "npx @larksuite/cli@latest install" in msg
    assert "lark-cli config init" in msg
    assert "lark-cli auth login" in msg


def test_factory_passes_ingest_cfg_to_feishu(tmp_path):
    fake = tmp_path / "lark-cli"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    cfg = SourceConfig(name="feishu", type="feishu", docs=["tok123"],
                       cli_bin=str(fake), max_files_per_source=7)
    items = build_connectors(_settings(cfg))
    assert isinstance(items[0][1], FeishuConnector)
    assert items[0][1]._ingest.max_files_per_source == 7


def test_multi_source_wrapped_in_multi_connector(tmp_path):
    cfgs = [SourceConfig(name="obsidian", type="obsidian", path=str(tmp_path)),
            SourceConfig(name="docs", type="github", repo="o/r")]
    items = build_connectors(_settings(*cfgs))
    assert isinstance(items, list) and len(items) == 2


def test_core_connector_is_multi_source(tmp_path):
    from ragdb.core import Core

    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path / "d", "vault_path": tmp_path}
    )
    core = Core.from_settings(settings)
    assert isinstance(core.connector, MultiSourceConnector)
    assert core.connector.source_prefixes == ["obsidian/"]


def test_core_construction_rejects_missing_github_token(tmp_path, monkeypatch):
    """终审 I3：token 缺失必须在装配时失败，serve/CLI 不得带病启动。"""
    from ragdb.core import Core

    cfg = SourceConfig(name="docs", type="github", repo="o/r",
                       token_env="NO_SUCH_TOKEN")
    settings = Settings(sources=[cfg])
    monkeypatch.delenv("NO_SUCH_TOKEN", raising=False)
    with pytest.raises(ValueError, match="NO_SUCH_TOKEN"):
        Core.from_settings(settings)


def test_github_only_config_skips_vault_check(tmp_path):
    """终审 I5：vault_path 校验只针对 obsidian 源，github-only 配置合法。"""
    from ragdb.core import Core

    cfg = SourceConfig(name="docs", type="github", repo="o/r")
    core = Core.from_settings(Settings(sources=[cfg],
                                       data_dir=str(tmp_path / "d")))
    assert core.connector.source_prefixes == ["docs/"]
