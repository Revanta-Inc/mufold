import io
import json
import threading
import time
from concurrent.futures import CancelledError
from typing import Any

import ml_dtypes
import numpy as np
import pytest
import tensorferry as tf

from mufold.convert.dump import repack_safetensors, write_safetensors
from mufold.weights import load_params


def test_cancelling_load_params_cancels_the_download():
    gate = threading.Event()
    buffer = io.BytesIO()
    np.savez(buffer, w=np.ones(3, np.float32))

    class Stalled(tf.MemoryStore):
        def fetch(self, name: str, start: int, stop: int) -> Any:
            if start > 0:
                gate.wait(30)
            return super().fetch(name, start, stop)

    try:
        pending = load_params(tf.Blob(Stalled({"m.npz": buffer.getvalue()}), "m.npz"), lambda params: params["w"])
        time.sleep(0.1)
        began = time.perf_counter()
        pending.cancel()
        with pytest.raises(CancelledError):
            pending.result(timeout=5)
        assert time.perf_counter() - began < 1.0
    finally:
        gate.set()


def test_write_and_repack_safetensors_enforce_shard_limit(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {
        "a.weight": rng.standard_normal((16, 16)).astype(np.float32),
        "b.weight": rng.standard_normal((16, 16)).astype(np.float32),
        "c.bf16": rng.standard_normal((16, 16)).astype(ml_dtypes.bfloat16),
        "scalar": np.asarray(3.5, dtype=np.float32),
    }
    meta = {"format": "test/v1"}

    single = write_safetensors(tensors, tmp_path / "single" / "model.safetensors", meta, max_shard_bytes=1 << 20)
    assert single.name == "model.safetensors"

    limit = 1600
    index_path = write_safetensors(tensors, tmp_path / "sharded" / "model.safetensors", meta, max_shard_bytes=limit)
    assert index_path.name == "model.safetensors.index.json"
    shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    assert len(shards) >= 2
    assert all((index_path.parent / s).stat().st_size <= limit for s in shards)

    loaded = tf.load_arrays(index_path).result()
    for k, want in tensors.items():
        got = loaded[k]
        assert got.shape == want.shape
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got.reshape(-1).view(np.uint8), want.reshape(-1).view(np.uint8))

    with pytest.raises(ValueError, match="exceeds max_shard_bytes"):
        write_safetensors(tensors, tmp_path / "too_small" / "m.safetensors", meta, max_shard_bytes=512)

    repacked = repack_safetensors(single, tmp_path / "repacked" / "model.safetensors.index.json", max_shard_bytes=limit)
    assert set(tf.load_arrays(repacked).result()) == set(tensors)


def test_corrupt_download_can_resume_without_publishing_the_shard_index(tmp_path, monkeypatch):
    from hashlib import sha256

    from mufold import weights

    remote = tmp_path / "remote" / "model"
    remote.mkdir(parents=True)
    first, second, index = "model-1.safetensors", "model-2.safetensors", "model.safetensors.index.json"
    contents = {first: b"one", second: b"two", index: b'{"weight_map":{}}'}
    checksums = {name: sha256(data).hexdigest() for name, data in contents.items()}
    for name, data in contents.items():
        (remote / name).write_bytes(data)
    (remote / second).write_bytes(b"corrupt")
    monkeypatch.setattr(weights, "DEFAULT_ROOT", remote.parent.as_uri())
    dest = tmp_path / "installed"

    with pytest.raises(ValueError, match="SHA-256"):
        weights.fetch_files("model", dest, checksums)
    assert {file.name for file in dest.iterdir()} == {first}

    (remote / second).write_bytes(contents[second])
    (remote / first).unlink()  # The verified shard can be reused after an interruption.
    weights.fetch_files("model", dest, checksums)
    assert {file.name: file.read_bytes() for file in dest.iterdir()} == contents


def test_every_model_package_exposes_load_model_and_pending_consumers_unwrap():
    from importlib import import_module
    from pathlib import Path
    from types import SimpleNamespace

    import jax.numpy as jnp

    from mufold.models.esmc.design import EsmcDesigner
    from mufold.models.mpnn import MPNN, MPNNSequenceSampler
    from mufold.models.mpnn.design import InverseFoldingSequenceRecovery
    from mufold.models.proton_potts import AcidOnLoss, PottsMPNNPHEngine, ProtonPottsMPNN
    from mufold.weights import resolve_model

    models_root = Path("src/mufold/models")
    for pkg in sorted(p.name for p in models_root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        mod = import_module(f"mufold.models.{pkg}")
        assert callable(getattr(mod, "load_model", None)), f"mufold.models.{pkg} must export load_model"

    sentinel = object()
    assert resolve_model(sentinel) is sentinel
    assert resolve_model(tf.Pending(lambda _: sentinel, shape=sentinel)) is sentinel

    mpnn_model = MPNN("soluble_mpnn", {"w": jnp.ones(1)})
    mpnn_pending = tf.Pending(lambda _: mpnn_model, shape=mpnn_model)
    assert InverseFoldingSequenceRecovery(mpnn_pending).kind == "soluble_mpnn"

    adapter = SimpleNamespace(supported_kinds=("soluble_mpnn",), design_rows=jnp.array([0]))
    assert MPNNSequenceSampler(mpnn_pending, adapter).kind == "soluble_mpnn"

    potts_model = ProtonPottsMPNN({"w": jnp.ones(1)})
    potts_pending = tf.Pending(lambda _: potts_model, shape=potts_model)
    assert AcidOnLoss(potts_pending, switch_sites=[(0, "HIS-P")]).model is potts_model
    assert PottsMPNNPHEngine(model=potts_pending).model is potts_model

    esmc_model = SimpleNamespace(tag="esmc")
    esmc_pending = tf.Pending(lambda _: esmc_model, shape=esmc_model)
    assert EsmcDesigner(esmc_pending, layer=0).model is esmc_model


def test_weights_configures_tensorferry_user_agent_and_respects_overrides(monkeypatch):
    import mufold
    from mufold import weights

    expected = f"mufold/{mufold.__version__} tensorferry/{tf.__version__}"
    assert expected == weights.USER_AGENT

    prev = tf.user_agent()
    try:
        monkeypatch.delenv("TENSORFERRY_USER_AGENT", raising=False)
        tf.set_user_agent(None)
        weights._configure_user_agent()
        assert tf.user_agent() == expected

        tf.set_user_agent(None)
        monkeypatch.setenv("TENSORFERRY_USER_AGENT", "custom-env/1.0")
        weights._configure_user_agent()
        assert tf.user_agent() == "custom-env/1.0"

        monkeypatch.delenv("TENSORFERRY_USER_AGENT")
        tf.set_user_agent("custom-call/2.0")
        weights._configure_user_agent()
        assert tf.user_agent() == "custom-call/2.0"
    finally:
        tf.set_user_agent(prev if prev != tf.default_user_agent() else None)
