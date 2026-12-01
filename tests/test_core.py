"""Core 装配点测试。"""

from pathlib import Path

from ragdb.config import Settings
from ragdb.core import Core
from tests.helpers import FakeEmbedder


def test_store_dim_derived_from_embedder(tmp_path: Path):
    """终审决策：dim 不得是魔法数字，由 embedder 声明推导（防换模型静默建错表）。"""
    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path / "d", "vault_path": tmp_path}
    )
    core = Core.from_settings(settings)
    core.__dict__["embedder"] = FakeEmbedder(dim=8)
    assert core.store.dim == 8


def test_store_gets_recall_config_from_settings(tmp_path: Path):
    """关键装配点：非默认 recall_mode / rrf_k 必须真正透传到 VectorStore。"""
    settings = Settings.load(path=None).model_copy(
        update={
            "data_dir": tmp_path,
            "vault_path": tmp_path,
            "recall_mode": "dense",
            "rrf_k": 7,
        }
    )
    core = Core.from_settings(settings)
    core.__dict__["embedder"] = FakeEmbedder(dim=8)
    assert core.store._mode == "dense"
    assert core.store._rrf_k == 7


def test_core_wires_group_key_settings(tmp_path):
    settings = Settings.load(path=None).model_copy(update={
        "data_dir": tmp_path, "vault_path": tmp_path,
        "group_by": "chunk", "max_chunks_per_note": 3,
        "snippet_token_cap": 900,
    })
    core = Core.from_settings(settings)
    assert core.retriever._group_by == "chunk"
    assert core.retriever._max_chunks_per_note == 3
    assert core.retriever._snippet_token_cap == 900


def test_core_defaults_unlimited_chunks(tmp_path):
    """默认配置下 chunk 模式不限制单篇块数（0=不限）。"""
    settings = Settings.load(path=None).model_copy(
        update={"data_dir": tmp_path, "vault_path": tmp_path}
    )
    core = Core.from_settings(settings)
    assert core.retriever._max_chunks_per_note == 0
