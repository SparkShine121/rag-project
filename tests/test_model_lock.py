"""模型调用串行化：MPS 上下文非线程安全。

同步线程（SyncEngine）与请求线程（Retriever）共用同一组模型实例，并发调用会在
Metal command buffer 上触发断言（2026-11-26 实测：serve 进程崩溃重启）。
契约：同一进程内 embed / embed_query / rerank 三者互斥，且 release 与在飞调用互斥。
"""

import threading
import time

import numpy as np

from ragdb.config import Settings
from ragdb.models.hub import ModelHub


class Detector:
    """记录并发进入模型的峰值（用于证明互斥生效）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def enter(self) -> None:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def exit(self) -> None:
        with self._lock:
            self.active -= 1


class SlowEmbedder:
    dim = 8

    def __init__(self, detector: Detector, delay: float = 0.05):
        self._detector = detector
        self._delay = delay
        self.releases = 0

    def embed(self, texts):
        self._detector.enter()
        try:
            time.sleep(self._delay)
        finally:
            self._detector.exit()
        return np.zeros((len(texts), self.dim), dtype="float32")

    def embed_query(self, query):
        return self.embed([query])[0]

    def release(self):
        self.releases += 1


class SlowReranker:
    def __init__(self, detector: Detector, delay: float = 0.05):
        self._detector = detector
        self._delay = delay

    def rerank(self, query, docs):
        self._detector.enter()
        try:
            time.sleep(self._delay)
        finally:
            self._detector.exit()
        return [0.0 for _ in docs]


def _hub(detector: Detector) -> ModelHub:
    settings = Settings.load(path=None)
    return ModelHub(
        settings,
        embedder_factory=lambda _s: SlowEmbedder(detector),
        reranker_factory=lambda _s: SlowReranker(detector),
        ttl_secs=0,
    )


def _run_simultaneously(*fns) -> None:
    barrier = threading.Barrier(len(fns))
    errors: list[BaseException] = []

    def wrap(fn):
        def run():
            barrier.wait()
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001 —— 线程内异常需回传主线程
                errors.append(exc)

        return run

    threads = [threading.Thread(target=wrap(fn)) for fn in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def test_concurrent_embed_calls_are_serialized():
    detector = Detector()
    emb = _hub(detector).embedder
    _run_simultaneously(lambda: emb.embed(["a"]), lambda: emb.embed(["b"]))
    assert detector.max_active == 1


def test_embed_and_rerank_share_one_lock():
    detector = Detector()
    hub = _hub(detector)
    _run_simultaneously(
        lambda: hub.embedder.embed(["a"]),
        lambda: hub.reranker.rerank("q", ["d"]),
    )
    assert detector.max_active == 1


def test_embed_query_also_serialized():
    detector = Detector()
    emb = _hub(detector).embedder
    _run_simultaneously(
        lambda: emb.embed_query("a"), lambda: emb.embed_query("b")
    )
    assert detector.max_active == 1


def test_wrapper_preserves_dim_and_delegates_release():
    detector = Detector()
    hub = _hub(detector)
    assert hub.embedder.dim == 8
    inner = hub._embedder
    hub.release()
    assert inner.releases == 1


class TimedEmbedder(SlowEmbedder):
    """记录一次 embed 的起止与释放时刻，用于证明 release 会等待在飞调用。"""

    def __init__(self, detector: Detector):
        super().__init__(detector, delay=0.2)
        self.entered = threading.Event()
        self.embed_end = 0.0
        self.release_at = 0.0

    def embed(self, texts):
        self.entered.set()
        out = super().embed(texts)
        self.embed_end = time.monotonic()
        return out

    def release(self):
        self.release_at = time.monotonic()
        super().release()


def test_release_waits_for_inflight_embed():
    detector = Detector()
    settings = Settings.load(path=None)
    timed = TimedEmbedder(detector)
    hub = ModelHub(settings, embedder_factory=lambda _s: timed, ttl_secs=0)
    emb = hub.embedder

    worker = threading.Thread(target=lambda: emb.embed(["a"]))
    worker.start()
    assert timed.entered.wait(1.0), "embed 未进入临界区"
    hub.release()
    worker.join()

    assert timed.embed_end > 0, "embed 未执行"
    assert timed.release_at >= timed.embed_end, "release 在嵌入完成前执行，锁未覆盖"


def test_hub_is_prebuilt_by_core_before_threads(tmp_path):
    """Core.hub 为普通属性（装配期构建），避免 3.12 无锁 cached_property 的并发双建。"""
    from ragdb.config import Settings as _S
    from ragdb.core import Core

    vault = tmp_path / "vault"
    vault.mkdir()
    settings = _S.load(path=None).model_copy(
        update={"data_dir": tmp_path / "data", "vault_path": vault}
    )
    core = Core.from_settings(settings)
    assert "hub" in core.__dict__, "hub 应在单线程装配阶段构建"
    assert core.hub is core.hub


def test_concurrent_hub_embedder_builds_once():
    detector = Detector()
    calls = []

    def factory(_s):
        calls.append(1)
        time.sleep(0.05)
        return SlowEmbedder(detector)

    hub = ModelHub(Settings.load(path=None), embedder_factory=factory, ttl_secs=0)

    def get():
        _ = hub.embedder

    _run_simultaneously(get, get)
    assert len(calls) == 1, "惰性构建必须只发生一次"
    assert hub.embedder is hub.embedder

