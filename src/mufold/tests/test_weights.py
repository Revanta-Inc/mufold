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

from mufold.convert.dump import repack_safetensors, to_numpy_state_dict, write_safetensors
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
        **to_numpy_state_dict({"scalar": np.float16(3.5)}),
    }
    assert (tensors["scalar"].shape, tensors["scalar"].dtype) == ((), np.float32)
    meta = {"format": "test/v1"}

    single = write_safetensors(tensors, tmp_path / "single" / "model.safetensors", meta, max_shard_bytes=1 << 20)
    assert single.name == "model.safetensors"

    limit = 1600
    sibling = write_safetensors(tensors, tmp_path / "sharded" / "model-v2.safetensors", meta, max_shard_bytes=limit)
    index_path = write_safetensors(tensors, tmp_path / "sharded" / "model.safetensors", meta, max_shard_bytes=limit)
    assert index_path.name == "model.safetensors.index.json"
    shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    assert len(shards) >= 2
    assert all((index_path.parent / s).stat().st_size <= limit for s in shards)

    assert set(tf.load_arrays(sibling).result()) == set(tensors)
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

    casted = repack_safetensors(
        single,
        tmp_path / "repacked_bf16" / "model.safetensors.index.json",
        dtypes={"a.weight": ml_dtypes.bfloat16},
        metadata={"precision": "selective_bf16"},
        max_shard_bytes=limit,
    )
    cast_meta = json.loads(casted.read_text())["metadata"]
    assert cast_meta["precision"] == "selective_bf16"
    assert cast_meta["format"] == "test/v1"
    cast_loaded = tf.load_arrays(casted).result()
    assert cast_loaded["a.weight"].dtype == np.dtype(ml_dtypes.bfloat16)
    assert cast_loaded["b.weight"].dtype == np.float32
    np.testing.assert_array_equal(
        cast_loaded["a.weight"].view(np.uint16),
        tensors["a.weight"].astype(ml_dtypes.bfloat16).view(np.uint16),
    )
    np.testing.assert_array_equal(cast_loaded["b.weight"].view(np.uint32), tensors["b.weight"].view(np.uint32))
    assert cast_meta["total_size"] == sum(arr.nbytes for arr in cast_loaded.values())
    with pytest.raises(KeyError, match="unknown tensor key"):
        repack_safetensors(
            single, tmp_path / "bad_dtype" / "model.safetensors.index.json", dtypes={"missing": np.float32}
        )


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


def test_resolve_catalog_checkpoint_aliases_paths_and_errors(tmp_path):
    from pathlib import Path

    from mufold.models.esmfold2.catalog import CATALOG as ESM_CAT
    from mufold.models.mol1.catalog import CATALOG as MOL_CAT
    from mufold.models.opendde.catalog import CATALOG as DDE_CAT
    from mufold.models.simplefold2.catalog import CATALOG as SF_CAT
    from mufold.models.simplefold2.catalog import CONFIDENCE_CHECKPOINT as SF_CONF
    from mufold.weights import resolve_catalog_checkpoint

    assert SF_CONF == "simplefold2_confidence_bf16"
    assert all(entry.file == f"{name}_bf16/model.safetensors.index.json" for name, entry in SF_CAT.items())

    for spec, fam, cat, default, expected in (
        ("esmfold2:fast", "esmfold2", ESM_CAT, "esmfold2", "esmfold2_fast"),
        ("opendde2:co", "opendde", DDE_CAT, "opendde-v1", "opendde-v2-co"),
        (" OPENDDE-V2-CO ", "opendde", DDE_CAT, "opendde-v1", "opendde-v2-co"),
        ("simplefold2:3b-pdbonly", "simplefold2", SF_CAT, "simplefold2_3b", "simplefold2_3b_pdbonly"),
        ("mol1", "mol1", MOL_CAT, "mol-1-base", "mol-1-base"),
    ):
        entry, _ = resolve_catalog_checkpoint(spec, family=fam, catalog=cat, default=default)
        assert entry is not None
        assert entry.name == expected
    for bad, fam, cat, default in (
        ("opendde2:typo", "opendde", DDE_CAT, "opendde-v1"),
        ("", "opendde", DDE_CAT, "opendde-v1"),
        ("esmfold2-fast", "esmfold2", ESM_CAT, "esmfold2"),
    ):
        with pytest.raises(ValueError, match=f"unknown {fam} checkpoint"):
            resolve_catalog_checkpoint(bad, family=fam, catalog=cat, default=default)
    local_entry, local_src = resolve_catalog_checkpoint(
        tmp_path, family="opendde", catalog=DDE_CAT, default="opendde-v1"
    )
    assert local_entry is None
    assert Path(local_src).parent == tmp_path
    url_entry, url_src = resolve_catalog_checkpoint("s3://b/c", family="opendde", catalog=DDE_CAT, default="opendde-v1")
    assert url_entry is None
    assert str(url_src).startswith("s3://b/c/")


def test_combine_pending_propagates_lifecycle_and_progress():
    from mufold.weights import combine_pending

    owned = tf.Pending(lambda _: "owned", shape="owned")
    shared = tf.Pending(lambda _: "shared", shape="shared")
    combined = combine_pending(lambda _: (owned.result(), shared.result()), shape=None, owned=(owned,))
    assert combined.result(timeout=5) == ("owned", "shared")
    owned._done_bytes, owned._total_bytes = 30, 100
    assert combined.progress == (30, 100)
    combined.close()
    with pytest.raises(RuntimeError, match="closed"):
        owned.result()
    assert shared.result(timeout=5) == "shared"

    gate = threading.Event()
    slow = tf.Pending(lambda _: (gate.wait(5), "slow")[1], shape="slow")
    boom = tf.Pending(lambda _: (_ for _ in ()).throw(RuntimeError("boom")), shape="boom")
    try:
        with pytest.raises(RuntimeError, match="boom"):
            combine_pending(lambda _: (boom.result(), slow.result()), shape=None, owned=(boom, slow)).result(timeout=5)
        assert slow._cancelled.is_set()
    finally:
        gate.set()
