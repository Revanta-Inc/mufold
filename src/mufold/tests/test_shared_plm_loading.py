import dataclasses
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file
from tensorferry import Pending

import mufold.models.esmfold2.inference as esmfold2_inference
import mufold.models.promera2.inference as promera2_inference
import mufold.models.simplefold2.inference as simplefold2_inference
from mufold import Assembly, Protein
from mufold.convert.load import tree_keys
from mufold.models.esmc.config import EsmcConfig
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.tests._fixtures import tiny_model as tiny_esmfold2
from mufold.models.promera2.tests._tiny import tiny_esmc as tiny_promera2_esmc
from mufold.models.promera2.tests._tiny import tiny_model as tiny_promera2
from mufold.models.simplefold2.tests._tiny import spread_tree, tiny_e1_model
from mufold.models.simplefold2.tests._tiny import tiny_model as tiny_simplefold2


@dataclass(frozen=True)
class _ModelSpec:
    name: str
    module: Any
    folds: dict[str, tuple[Path, Any]]
    plms: dict[str, Any]
    check_distinct_folds: Callable[[Any, Any], None]
    check_plm_dtypes: Callable[[Any], None]
    bad_configs: tuple[tuple[str, Callable[[Any], Any], str], ...]
    run_split_vs_full: Callable[[Path, Any, dict[str, Any]], None]

    def load(self, path: Path, config: Any, plms: dict[str, Any], **extra: Any):
        return self.module.load_model(path, config=config, cache=False, precision="fp32", **plms, **extra)


def _esmfold2_split_vs_full(path: Path, config: Any, plms: dict[str, Any]) -> None:
    from mufold.models.esmfold2.data.ccd import Ccd
    from mufold.models.esmfold2.data.pipeline import features_for_job

    encoder = plms["esmc"]
    job = features_for_job(Assembly([Protein("ACDEFG", ids="A")]), ccd=Ccd(None))
    sampler = esmfold2_inference.SamplerConfig(num_steps=2, num_samples=1)

    with Pending(lambda _: encoder, shape=eqx.filter_eval_shape(lambda: encoder)) as lm:
        states = esmfold2_inference.embed(lm, job, precision="fp32")
    with pytest.raises(RuntimeError, match="closed"):
        lm.result()

    with esmfold2_inference.load_model(path, config=config, esmc=None, precision="fp32", cache=False) as fold_only:
        assert fold_only.shape.esmc is None
        pred_split = esmfold2_inference.predict(
            fold_only, job, key=0, recycling_steps=1, sampler=sampler, lm_hidden_states=states, precision="fp32"
        )

    full = esmfold2_inference.load_model(path, config=config, esmc=encoder, precision="fp32", cache=False).result()
    pred_full = esmfold2_inference.predict(full, job, key=0, recycling_steps=1, sampler=sampler, precision="fp32")
    np.testing.assert_allclose(
        np.asarray(pred_split.distogram_logits), np.asarray(pred_full.distogram_logits), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(np.asarray(pred_split.coords), np.asarray(pred_full.coords), atol=1e-2, rtol=1e-2)


def _promera2_split_vs_full(path: Path, config: Any, plms: dict[str, Any]) -> None:
    from mufold.models.promera2.tests._tiny import store_available

    if not store_available():
        pytest.skip("no promera conformer store")

    encoder = plms["esmc"]
    job = promera2_inference.features_for_job(Assembly([Protein("ACDEFG", ids="A")]), rng=np.random.RandomState(0))
    cfg = promera2_inference.InferenceConfig(recycling_steps=1, diffusion_steps=2, diffusion_samples=1)

    with Pending(lambda _: encoder, shape=eqx.filter_eval_shape(lambda: encoder)) as lm:
        states = promera2_inference.embed(lm, job, precision="fp32")
    with pytest.raises(RuntimeError, match="closed"):
        lm.result()

    with promera2_inference.load_model(path, config=config, esmc=None, precision="fp32", cache=False) as fold_only:
        assert fold_only.shape.esmc is None
        pred_split = promera2_inference.predict(
            fold_only, job, key=0, cfg=cfg, lm_hidden_states=states, kernel="xla", precision="fp32"
        )

    full = promera2_inference.load_model(path, config=config, esmc=encoder, precision="fp32", cache=False).result()
    pred_full = promera2_inference.predict(full, job, key=0, cfg=cfg, kernel="xla", precision="fp32")
    np.testing.assert_allclose(
        np.asarray(pred_split.distogram_logits), np.asarray(pred_full.distogram_logits), atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(np.asarray(pred_split.coords), np.asarray(pred_full.coords), atol=1e-2, rtol=1e-2)
    np.testing.assert_allclose(
        np.asarray(pred_split.confidence.pae), np.asarray(pred_full.confidence.pae), atol=1e-4, rtol=1e-4
    )


def _simplefold2_split_vs_full(path: Path, config: Any, plms: dict[str, Any]) -> None:
    esmc, e1 = plms["esmc"], plms["e1"]
    job = Assembly([Protein("ACDEFG", ids="A")])
    sampler = simplefold2_inference.SamplerConfig(num_steps=2, num_samples=1)

    with (
        Pending(lambda _: esmc, shape=eqx.filter_eval_shape(lambda: esmc)) as lm_esmc,
        Pending(lambda _: e1, shape=eqx.filter_eval_shape(lambda: e1)) as lm_e1,
    ):
        layers = simplefold2_inference.embed(lm_esmc, lm_e1, job, key=7, config=config, precision="fp32")
    for lm in (lm_esmc, lm_e1):
        with pytest.raises(RuntimeError, match="closed"):
            lm.result()

    with simplefold2_inference.load_model(
        path, config=config, esmc=None, e1=None, precision="fp32", cache=False
    ) as fold_only:
        assert fold_only.shape.esmc is None
        assert fold_only.shape.e1 is None
        with pytest.raises(ValueError, match="load_model"):
            simplefold2_inference.predict(fold_only, job, key=7, sampler=sampler, precision="fp32")
        pred_split = simplefold2_inference.predict(
            fold_only, job, key=7, sampler=sampler, esm_layers=layers, precision="fp32"
        )

    full = simplefold2_inference.load_model(
        path, config=config, esmc=esmc, e1=e1, precision="fp32", cache=False
    ).result(timeout=30)
    pred_full = simplefold2_inference.predict(full, job, key=7, sampler=sampler, precision="fp32")
    np.testing.assert_allclose(np.asarray(pred_split.coords), np.asarray(pred_full.coords), atol=1e-5, rtol=1e-5)


@pytest.fixture(scope="module", params=["esmfold2", "promera2", "simplefold2"])
def spec(request, tmp_path_factory) -> _ModelSpec:
    kind = request.param
    root = tmp_path_factory.mktemp(f"{kind}-loading")
    if kind == "esmfold2":
        folds = {}
        for variant in ("experimental", "release"):
            model = tiny_esmfold2(variant)
            path = root / f"{variant}.safetensors"
            save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(path))
            folds[variant] = (path, model.config)
        esmc = tiny_esmfold2(esmc=True).esmc
        assert esmc is not None

        def check_distinct(first, second):
            assert type(first) is not type(second)
            assert first.distogram_head.weight is not second.distogram_head.weight

        def check_dtypes(model):
            assert model.esmc is not None
            assert model.esmc.embed.weight.dtype == jnp.float32

        return _ModelSpec(
            name="esmfold2",
            module=esmfold2_inference,
            folds=folds,
            plms={"esmc": esmc},
            check_distinct_folds=check_distinct,
            check_plm_dtypes=check_dtypes,
            bad_configs=(
                ("lm_d_model", lambda c: c.evolve(lm_d_model=c.lm_d_model + 1), "lm_d_model"),
                ("lm_num_layers", lambda c: c.evolve(lm_num_layers=c.lm_num_layers + 1), "lm_num_layers"),
            ),
            run_split_vs_full=_esmfold2_split_vs_full,
        )

    if kind == "promera2":
        folds = {}
        for name, seed in (("first", 0), ("second", 1)):
            model = tiny_promera2(seed=seed)
            path = root / f"{name}.safetensors"
            save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(path))
            folds[name] = (path, model.config)
        esmc = tiny_promera2_esmc(seed=5)

        def check_distinct_p2(first, second):
            assert first.distogram_module.distogram.weight is not second.distogram_module.distogram.weight

        def check_dtypes_p2(model):
            assert model.esmc is not None
            assert model.esmc.embed.weight.dtype == jnp.float32

        return _ModelSpec(
            name="promera2",
            module=promera2_inference,
            folds=folds,
            plms={"esmc": esmc},
            check_distinct_folds=check_distinct_p2,
            check_plm_dtypes=check_dtypes_p2,
            bad_configs=(
                (
                    "lm_dim",
                    lambda c: dataclasses.replace(c, esmc=dataclasses.replace(c.esmc, lm_dim=c.esmc.lm_dim + 1)),
                    "lm_dim",
                ),
                (
                    "num_layers",
                    lambda c: dataclasses.replace(
                        c, esmc=dataclasses.replace(c.esmc, num_layers=c.esmc.num_layers + 1)
                    ),
                    "num_layers",
                ),
            ),
            run_split_vs_full=_promera2_split_vs_full,
        )

    folds = {}
    for name, seed in (("first", 0), ("second", 1)):
        model = tiny_simplefold2(seed=seed)
        path = root / f"{name}.safetensors"
        save_file({k: np.asarray(v) for k, v in tree_keys(model)}, str(path))
        folds[name] = (path, model.config)
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    )
    e1 = tiny_e1_model(seed=4)

    def check_distinct_sf(first, second):
        assert first.atom_input_proj.proj.weight is not second.atom_input_proj.proj.weight

    def check_dtypes_sf(model):
        assert model.esmc is not None
        assert model.esmc.embed.weight.dtype == jnp.float32
        assert model.e1 is not None
        assert model.e1.embed_tokens.weight.dtype == jnp.float32

    return _ModelSpec(
        name="simplefold2",
        module=simplefold2_inference,
        folds=folds,
        plms={"esmc": esmc, "e1": e1},
        check_distinct_folds=check_distinct_sf,
        check_plm_dtypes=check_dtypes_sf,
        bad_configs=(
            (
                "esmc_dim",
                lambda c: dataclasses.replace(c, plm_dims=(c.resolved_plm_dims[0], c.resolved_plm_dims[1] + 1)),
                "must match",
            ),
            (
                "esmc_layers",
                lambda c: dataclasses.replace(
                    c, plm_num_layers=(c.resolved_plm_num_layers[0], c.resolved_plm_num_layers[1] + 1)
                ),
                "must match",
            ),
            (
                "e1_dim",
                lambda c: dataclasses.replace(c, plm_dims=(c.resolved_plm_dims[0] + 1, c.resolved_plm_dims[1])),
                "must match",
            ),
            (
                "e1_layers",
                lambda c: dataclasses.replace(
                    c, plm_num_layers=(c.resolved_plm_num_layers[0] + 1, c.resolved_plm_num_layers[1])
                ),
                "must match",
            ),
        ),
        run_split_vs_full=_simplefold2_split_vs_full,
    )


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
@pytest.mark.parametrize("stacked", [False, True], ids=["unstacked", "stacked"])
def test_two_checkpoints_share_supplied_plm_arrays(spec: _ModelSpec, pending: bool, stacked: bool):
    encoders = {k: (v.prestacked() if stacked else v) for k, v in spec.plms.items()}
    ready = threading.Event()

    def finish(encoder):
        def _run(_):
            if not ready.wait(timeout=30):
                raise TimeoutError("load_model waited for PLM before returning")
            return encoder

        return _run

    supplied = {
        k: (Pending(finish(v), shape=eqx.filter_eval_shape(lambda v=v: v)) if pending else v)
        for k, v in encoders.items()
    }
    try:
        models = [spec.load(path, config, supplied, stacked=not stacked) for path, config in spec.folds.values()]
        for model in models:
            for attr, expected_tree in encoders.items():
                actual_tree = getattr(model.shape, attr)
                assert jax.tree.structure(actual_tree) == jax.tree.structure(expected_tree)
                for shape, array in zip(jax.tree.leaves(actual_tree), jax.tree.leaves(expected_tree), strict=True):
                    if pending:
                        assert isinstance(shape, jax.ShapeDtypeStruct)
                    else:
                        assert shape is array
                    assert (shape.shape, shape.dtype) == (array.shape, array.dtype)
            if pending:
                assert not model.done()
    finally:
        ready.set()

    first, second = [model.result(timeout=30) for model in models]
    spec.check_distinct_folds(first, second)
    for model in (first, second):
        spec.check_plm_dtypes(model)
        for attr, expected_tree in encoders.items():
            actual_tree = getattr(model, attr)
            assert jax.tree.structure(actual_tree) == jax.tree.structure(expected_tree)
            for actual, expected in zip(jax.tree.leaves(actual_tree), jax.tree.leaves(expected_tree), strict=True):
                assert actual is expected


def test_loaded_plms_keep_explicit_device_placement_in_compile_view(spec: _ModelSpec):
    placed = {k: jax.device_put(v, jax.devices()[0]) for k, v in spec.plms.items()}
    path, config = next(iter(spec.folds.values()))
    pending = spec.load(path, config, placed)
    loaded = pending.result(timeout=30)
    for view in (pending.shape, loaded):
        for attr, expected_tree in placed.items():
            for actual, expected in zip(
                jax.tree.leaves(getattr(view, attr)), jax.tree.leaves(expected_tree), strict=True
            ):
                assert actual is expected
                assert actual.committed


@pytest.mark.parametrize("bad", ["auto", "s3://bucket/plm", Path("plm")])
@pytest.mark.parametrize(
    ("load_fn", "kwarg"),
    [
        (esmfold2_inference.load_model, "esmc"),
        (promera2_inference.load_model, "esmc"),
        (simplefold2_inference.load_model, "esmc"),
        (simplefold2_inference.load_model, "e1"),
    ],
)
def test_plm_argument_requires_a_model_or_pending(load_fn, kwarg, bad):
    with pytest.raises(TypeError, match=f"{kwarg} must be"):
        load_fn(**{kwarg: bad})


def test_load_model_without_plms_and_embed_matches_attached_prediction(spec: _ModelSpec):
    path, config = next(iter(spec.folds.values()))
    spec.run_split_vs_full(path, config, spec.plms)


@pytest.mark.parametrize("pending", [False, True], ids=["loaded", "pending"])
def test_incompatible_plm_is_rejected_before_loading_fold_weights(spec: _ModelSpec, monkeypatch, pending: bool):
    path, base_config = next(iter(spec.folds.values()))
    supplied = {
        k: (Pending(lambda _, v=v: v, shape=eqx.filter_eval_shape(lambda v=v: v)) if pending else v)
        for k, v in spec.plms.items()
    }

    def unexpected_load(*args, **kwargs):
        pytest.fail("an incompatible PLM must be rejected before loading fold weights")

    monkeypatch.setattr(spec.module, "load_weights_async", unexpected_load)
    for _case, mutate, match in spec.bad_configs:
        with pytest.raises(ValueError, match=match):
            spec.load(path, mutate(base_config), supplied)


def test_shared_plm_load_failure_reaches_both_fold_models(spec: _ModelSpec):
    for failing in spec.plms:

        def fail(_, name=failing):
            raise RuntimeError(f"shared {name} load failed")

        supplied = {
            k: (Pending(fail, shape=eqx.filter_eval_shape(lambda v=v: v)) if k == failing else v)
            for k, v in spec.plms.items()
        }
        models = [spec.load(path, config, supplied) for path, config in spec.folds.values()]
        for model in models:
            with pytest.raises(RuntimeError, match=f"shared {failing} load failed"):
                model.result(timeout=30)


def test_default_load_model_auto_loads_plms_and_closes_only_owned_encoders(spec: _ModelSpec, monkeypatch):
    import mufold.models.esmc.loading as esmc_loading

    path, config = next(iter(spec.folds.values()))
    created: dict[str, list[Pending]] = {k: [] for k in spec.plms}

    def fake_loader(name: str):
        enc = spec.plms[name]

        def load(loc, *, stacked=False, cache=None):
            assert stacked is True
            p = Pending(lambda _: enc, shape=eqx.filter_eval_shape(lambda: enc))
            created[name].append(p)
            return p

        return load

    monkeypatch.setattr(esmc_loading, "load_model", fake_loader("esmc"))
    if "e1" in spec.plms:
        monkeypatch.setattr(simplefold2_inference, "load_e1", fake_loader("e1"))

    with spec.load(path, config, {}) as auto_loaded:
        loaded = auto_loaded.result(timeout=30)
        for attr, expected in spec.plms.items():
            assert getattr(auto_loaded.shape, attr) is not None
            assert all(
                a is b for a, b in zip(jax.tree.leaves(getattr(loaded, attr)), jax.tree.leaves(expected), strict=True)
            )
    for handles in created.values():
        assert len(handles) == 1
        with pytest.raises(RuntimeError, match="closed"):
            handles[0].result()

    shared = Pending(lambda _: spec.plms["esmc"], shape=eqx.filter_eval_shape(lambda: spec.plms["esmc"]))
    borrowed = {"esmc": shared, **({"e1": None} if "e1" in spec.plms else {})}
    with spec.load(path, config, borrowed) as m:
        assert all(
            a is b
            for a, b in zip(jax.tree.leaves(m.result(timeout=30).esmc), jax.tree.leaves(spec.plms["esmc"]), strict=True)
        )
    assert shared.result(timeout=30) is spec.plms["esmc"]
