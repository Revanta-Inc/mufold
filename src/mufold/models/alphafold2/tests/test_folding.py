from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.model.folding import (
    FoldIteration,
    InvariantPointAttention,
    MultiRigidSidechain,
    StructureModule,
    generate_new_affine,
)
from mufold.models.alphafold2.model.heads import (
    DistogramHead,
    ExperimentallyResolvedHead,
    MaskedMsaHead,
    PredictedAlignedErrorHead,
    PredictedLDDTHead,
)
from mufold.models.alphafold2.model.quat_affine import QuatAffine
from mufold.models.alphafold2.nn import load_params
from mufold.models.alphafold2.tests.parity import Fixture, assert_close, build, load_fixture, parity
from mufold.models.alphafold2.tests.test_all_atom import (
    compare,
    flatten,
    function_parity,
    load_function_fixture,
)
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

TOL: dict[str, Any] = {"atol": 1e-6, "rtol": 1e-6}
REAL_WEIGHTS = repo_path("alphafold2", "params_model_1_ptm.safetensors")


@parity("folding_invariant_point_attention")
def test_invariant_point_attention(on_cpu):
    f = load_fixture("folding_invariant_point_attention")
    sm = f.config.model.heads.structure_module
    module = build(lambda key: InvariantPointAttention(sm, sm.num_channel, 128, key=key), f)
    x = f.inputs
    out = module(x["inputs_1d"], x["inputs_2d"], x["mask"], QuatAffine.from_tensor(jnp.asarray(x["affine"])))
    compare(out, f.outputs, what=f.name, **TOL)


@parity("folding_multi_rigid_sidechain")
def test_multi_rigid_sidechain(on_cpu):
    f = load_fixture("folding_multi_rigid_sidechain")
    sm = f.config.model.heads.structure_module
    module = build(lambda key: MultiRigidSidechain(sm.sidechain, sm.num_channel, key=key), f)
    x = f.inputs
    affine = QuatAffine.from_tensor(jnp.asarray(x["affine"])).scale_translation(sm.position_scale)
    out = module(affine, [x["act"], x["initial_act"]], x["aatype"])
    compare(out, f.outputs, what=f.name, **TOL)


@parity("folding_fold_iteration")
def test_fold_iteration(on_cpu):
    f = load_fixture("folding_fold_iteration")
    sm = f.config.model.heads.structure_module
    module = build(lambda key: FoldIteration(sm, 128, key=key), f)
    x = f.inputs
    out = module(
        {"act": x["act"], "affine": x["affine"]},
        sequence_mask=x["sequence_mask"],
        initial_act=x["initial_act"],
        static_feat_2d=x["static_feat_2d"],
        aatype=x["aatype"],
    )
    compare(out, f.outputs, what=f.name, **TOL)


def _structure_module(f: Fixture) -> StructureModule:
    sm = model_config("model_1_ptm").model.heads.structure_module
    return build(lambda key: StructureModule(sm, 384, 128, key=key), f)


def _residue_axis(key: str) -> int | None:
    if "breaks" in key or "bin_edges" in key:
        return None
    return 1 if key.split("/")[-1] == "traj" or "sidechains" in key or "masked_msa" in key else 0


def _compare_by_residue(
    actual: object,
    expected: dict[str, np.ndarray],
    num_real: int,
    *,
    real: dict[str, float],
    padded: dict[str, float],
    what: str,
) -> None:
    flat = flatten(actual)
    assert set(flat) == set(expected), sorted(set(flat) ^ set(expected))
    for key, want in expected.items():
        got = flat[key]
        if not np.issubdtype(want.dtype, np.floating):
            np.testing.assert_array_equal(got, want, err_msg=f"{what}:{key}")
            continue
        axis = _residue_axis(key)
        if axis is None:
            assert_close(got, want, what=f"{what}:{key}", **TOL)
            continue
        n = want.shape[axis]
        for rows, tol in ((range(num_real), real), (range(num_real, n), padded)):
            assert_close(
                np.take(got, rows, axis=axis),
                np.take(want, rows, axis=axis),
                what=f"{what}:{key}",
                **tol,
            )


# Fully masked rows quantize shifted logits on a coarser float32 grid.
REAL_ROWS = {"atol": 1e-3, "rtol": 1e-5}
PADDING_ROWS = {"atol": 1e-1, "rtol": 1e-3}


@parity("folding_structure_module")
def test_structure_module():
    f = load_fixture("folding_structure_module")
    x = f.inputs
    batch = {k: v for k, v in x.items() if k not in ("single", "pair")}
    out = _structure_module(f)({"single": x["single"], "pair": x["pair"]}, batch)
    num_real = int(x["seq_mask"].sum())
    _compare_by_residue(out, f.outputs, num_real, real=REAL_ROWS, padded=PADDING_ROWS, what=f.name)


@function_parity("folding_structure_module_jit")
def test_structure_module_jit():
    f = load_fixture("folding_structure_module")
    expected = load_function_fixture("folding_structure_module_jit").outputs
    x = {k: jnp.asarray(v) for k, v in f.inputs.items()}
    reps = {"single": x.pop("single"), "pair": x.pop("pair")}
    out = jax.jit(lambda m, r, b: m(r, b))(_structure_module(f), reps, x)
    num_real = int(x["seq_mask"].sum())
    _compare_by_residue(out, expected, num_real, real=REAL_ROWS, padded=PADDING_ROWS, what=f"{f.name}_jit")


def test_structure_module_unrolled_is_bit_identical(on_cpu):
    f = load_fixture("folding_structure_module")
    x = {k: jnp.asarray(v) for k, v in f.inputs.items()}
    m = _structure_module(f)
    sequence_mask = x["seq_mask"][:, None]
    act = m.single_layer_norm(x["single"])
    initial_act, act = act, m.initial_projection(act)
    affine = generate_new_affine(sequence_mask).to_tensor()
    act_2d = m.pair_layer_norm(x["pair"])
    for _ in range(m.num_layer):
        new, _ = m.fold_iteration({"act": act, "affine": affine}, sequence_mask, initial_act, act_2d, x["aatype"])
        act, affine = new["act"], new["affine"]
    np.testing.assert_array_equal(act, f.outputs["representations/structure_module"])
    traj = f.outputs["traj"]
    np.testing.assert_array_equal(affine[:, :4], traj[-1, :, :4])


def test_structure_module_padding_is_inert():
    f = load_fixture("folding_structure_module")
    x = {k: jnp.asarray(v) for k, v in f.inputs.items()}
    n_real = int(x["seq_mask"].sum())
    module = _structure_module(f)
    full = module({"single": x["single"], "pair": x["pair"]}, x)
    cut = {k: v[:n_real] for k, v in x.items() if k != "pair"}
    cropped = module({"single": cut.pop("single"), "pair": x["pair"][:n_real, :n_real]}, cut)
    np.testing.assert_allclose(full["final_atom_positions"][:n_real], cropped["final_atom_positions"], atol=1e-3)


def _real_modules() -> dict[str, object]:
    cfg = model_config("model_1_ptm")
    heads = cfg.model.heads
    e = cfg.model.embeddings_and_evoformer
    sm = heads.structure_module
    makers = {
        "structure_module": lambda key: StructureModule(sm, e.seq_channel, e.pair_channel, key=key),
        "predicted_lddt_head": lambda key: PredictedLDDTHead(heads.predicted_lddt, sm.num_channel, key=key),
        "predicted_aligned_error_head": lambda key: PredictedAlignedErrorHead(
            heads.predicted_aligned_error, e.pair_channel, key=key
        ),
        "distogram_head": lambda key: DistogramHead(heads.distogram, e.pair_channel, key=key),
        "experimentally_resolved_head": lambda key: ExperimentallyResolvedHead(
            heads.experimentally_resolved, e.seq_channel, key=key
        ),
        "masked_msa_head": lambda key: MaskedMsaHead(heads.masked_msa, e.msa_channel, key=key),
    }
    return {
        name: load_params(
            eqx.filter_eval_shape(make, jax.random.key(0)),
            REAL_WEIGHTS,
            scope=f"alphafold/alphafold_iteration/{name}",
            strict=True,
        )
        for name, make in makers.items()
    }


needs_weights = pytest.mark.skipif(not exists(REAL_WEIGHTS), reason="released weights not in weights/alphafold2/")


@pytest.mark.parametrize("preset", ["model_1", "model_3_ptm", "model_5"])
def test_real_checkpoint_structure_module_all_monomers(preset: str):
    path = join(repo_path("alphafold2"), f"params_{preset}.safetensors")
    if not exists(path):
        pytest.skip("released weights not in weights/alphafold2/")
    cfg = model_config(preset).model
    e = cfg.embeddings_and_evoformer
    shaped = eqx.filter_eval_shape(
        lambda key: StructureModule(cfg.heads.structure_module, e.seq_channel, e.pair_channel, key=key),
        jax.random.key(0),
    )
    scope = "alphafold/alphafold_iteration/structure_module"
    load_params(shaped, path, scope=scope, strict=True)


def _run_real(modules: dict[str, Any], reps: dict[str, jax.Array], batch: dict) -> dict:
    reps = dict(reps)
    out = {"structure_module": modules["structure_module"](reps, batch)}
    reps["structure_module"] = out["structure_module"]["representations"]["structure_module"]
    out["predicted_lddt"] = modules["predicted_lddt_head"](reps)
    out["predicted_aligned_error"] = modules["predicted_aligned_error_head"](reps)
    out["distogram"] = modules["distogram_head"](reps)
    out["experimentally_resolved"] = modules["experimentally_resolved_head"](reps)
    out["masked_msa"] = modules["masked_msa_head"](reps)
    return out


# Released weights amplify roundoff on synthetic trunk outputs.
REAL_WEIGHT_TOL = {"atol": 3e-2, "rtol": 1e-4}


@function_parity("folding_real_weights")
@needs_weights
@pytest.mark.parametrize("mode", ["eager", "jit"])
def test_real_weights(mode: str):
    f = load_function_fixture("folding_real_weights")
    modules = _real_modules()
    x = f.jnp_inputs
    reps = {"single": x.pop("single"), "pair": x.pop("pair"), "msa": x.pop("msa")}
    run = jax.jit(_run_real) if mode == "jit" else _run_real
    out = flatten(run(modules, reps, x))
    expected = {k.removeprefix(f"{mode}/"): v for k, v in f.outputs.items() if k.startswith(mode)}
    assert set(out) == set(expected)
    downstream = ("structure_module/", "predicted_lddt/")
    loose = {k for k in expected if k.startswith(downstream)}
    _compare_by_residue(
        {k: out[k] for k in loose},
        {k: expected[k] for k in loose},
        int(x["seq_mask"].sum()),
        real=REAL_WEIGHT_TOL,
        padded=PADDING_ROWS,
        what=f"{f.name}/{mode}",
    )
    compare(
        {k: v for k, v in out.items() if k not in loose},
        {k: v for k, v in expected.items() if k not in loose},
        what=f"{f.name}/{mode}",
        **TOL,
    )
