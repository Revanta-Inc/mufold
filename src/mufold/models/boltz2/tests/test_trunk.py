from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.boltz2.model.pairformer import (
    PairformerLayer,
    PairformerModule,
    PairformerNoSeqLayer,
    PairformerNoSeqModule,
)
from mufold.models.boltz2.model.trunk import (
    BFactorModule,
    ContactConditioning,
    DistogramModule,
    MSALayer,
    MSAModule,
    RelativePositionEncoder,
    TemplateV2Module,
    torch_linspace,
)
from mufold.models.boltz2.tests._fixtures import compare, inputs, load_fixture, weights
from mufold.nn.precision import autocast
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "trunk"
KEY = jax.random.key(0)
ATOL, RTOL = 1e-5, 1e-5

type Fixture = dict[str, np.ndarray]


def load[M](module: M, fx: Fixture, prefix: str = "") -> M:
    return load_weights(module, weights(fx, prefix))


def _pair(mask: jax.Array) -> jax.Array:
    return mask[:, None] * mask[None, :]


def _feats(i: dict[str, Any]) -> dict[str, jax.Array]:
    return {k.removeprefix("feat."): v for k, v in i.items() if k.startswith("feat.")}


def run_pairformer_layer_v2(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(PairformerLayer(32, 16, 4, 8, 2, key=KEY), fx)
    s, z = m(i["s"], i["z"], i["mask"], _pair(i["mask"]), kernel="xla")
    return {"s": s, "z": z}


def run_pairformer_module_v2(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(PairformerModule(32, 16, 2, 4, 8, 2, key=KEY), fx)
    s, z = m(i["s"], i["z"], i["mask"], _pair(i["mask"]), kernel="xla")
    return {"s": s, "z": z}


def run_pairformer_noseq_layer(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(PairformerNoSeqLayer(16, 8, 2, key=KEY), fx)
    return m(i["z"], _pair(i["mask"]), kernel="xla")


def run_pairformer_noseq_module(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(PairformerNoSeqModule(16, 2, 8, 2, key=KEY), fx)
    return m(i["z"], _pair(i["mask"]), kernel="xla")


def run_msa_layer(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(MSALayer(16, 16, 8, 2, key=KEY), fx)
    z, msa = m(i["z"], i["m"], i["token_mask"], i["msa_mask"], kernel="xla")
    return {"z": z, "m": msa}


def run_msa_module(fx: Fixture, i: dict[str, Any]) -> Any:
    m = load(MSAModule(16, 16, 32, 2, 8, 2, use_paired_feature=True, key=KEY), fx)
    return m(i["z"], i["emb"], _feats(i), kernel="xla")


def _template(fx: Fixture) -> TemplateV2Module:
    return load(TemplateV2Module(16, 16, 2, 8, 2, key=KEY), fx)


def run_template(fx: Fixture, i: dict[str, Any]) -> Any:
    return _template(fx)(i["z"], _feats(i), _pair(i["mask"]), kernel="xla")


def run_contact_conditioning(fx: Fixture, i: dict[str, Any]) -> Any:
    return load(ContactConditioning(16, 4.0, 20.0, key=KEY), fx)(_feats(i))


def _relpos(*, fix_sym_check: bool, cyclic_pos_enc: bool) -> Callable:
    def run(fx: Fixture, i: dict[str, Any]) -> Any:
        m = RelativePositionEncoder(16, fix_sym_check=fix_sym_check, cyclic_pos_enc=cyclic_pos_enc, key=KEY)
        return load(m, fx)(_feats(i))

    return run


def run_distogram(fx: Fixture, i: dict[str, Any]) -> Any:
    return load(DistogramModule(16, 8, key=KEY), fx)(i["z"])


def run_bfactor(fx: Fixture, i: dict[str, Any]) -> Any:
    return load(BFactorModule(32, 8, key=KEY), fx)(i["s"])


def run_linspace(fx: Fixture, i: dict[str, Any]) -> Any:
    return torch_linspace(float(fx["in.start"]), float(fx["in.end"]), int(fx["in.steps"]))


RUNNERS: dict[str, Callable[[Fixture, dict[str, Any]], Any]] = {
    "pairformer_layer_v2": run_pairformer_layer_v2,
    "pairformer_module_v2": run_pairformer_module_v2,
    "pairformer_noseq_layer": run_pairformer_noseq_layer,
    "pairformer_noseq_module": run_pairformer_noseq_module,
    "msa_layer": run_msa_layer,
    "msa_module": run_msa_module,
    "template_v2": run_template,
    "template_v2_dummy": run_template,
    "contact_conditioning": run_contact_conditioning,
    "relpos_cyclic": _relpos(fix_sym_check=True, cyclic_pos_enc=True),
    "relpos_no_cyclic": _relpos(fix_sym_check=True, cyclic_pos_enc=True),
    "relpos_flags_off": _relpos(fix_sym_check=False, cyclic_pos_enc=False),
    "distogram": run_distogram,
    "bfactor": run_bfactor,
    "linspace_template": run_linspace,
    "linspace_confidence": run_linspace,
}
EXACT = {"linspace_template", "linspace_confidence"}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = load_fixture(AREA, name)
    tol = 0.0 if name in EXACT else ATOL
    worst = compare(RUNNERS[name](fx, inputs(fx)), fx, atol=tol, rtol=0.0 if tol == 0 else RTOL)
    print(f"{name}: worst |d| = {worst:.2e}")


def test_relpos_wraps_long_offsets_only_when_a_chain_is_cyclic() -> None:
    fx = load_fixture(AREA, "relpos_cyclic")
    m = load(RelativePositionEncoder(16, key=KEY), fx)
    w = np.asarray(m.linear_layer.weight)
    r = m.r_max
    with_cyclic = _feats(inputs(fx))
    without = with_cyclic | {"cyclic_period": jnp.zeros_like(with_cyclic["cyclic_period"])}
    rest = w[:, 2 * (2 * r + 2) + 1 + 2] + w[:, 2 * r + 2 + 2 * r + 1] + w[:, 2 * (2 * r + 2)]
    for feats, bin_ in ((with_cyclic, 2 * r), (without, 0)):
        got = np.asarray(m(feats))[0, 5]
        np.testing.assert_allclose(got, w[:, bin_] + rest, atol=1e-6)


def test_pairformer_sequence_track_is_float32_under_bf16() -> None:
    fx = load_fixture(AREA, "pairformer_layer_v2")
    m = load(PairformerLayer(32, 16, 4, 8, 2, key=KEY), fx)

    def outputs(l: PairformerLayer) -> list[jax.Array]:
        projections = (l.tri_mul_out.p_out, l.tri_mul_in.p_out, l.tri_att_start.mha.linear_o)
        projections += (l.tri_att_end.mha.linear_o, l.transition_z.fc3)
        return [p.weight for p in projections]

    m = eqx.tree_at(outputs, m, [jnp.zeros_like(w) for w in outputs(m)])
    i = inputs(fx)
    args = (i["s"], i["z"], i["mask"], _pair(i["mask"]))
    s32, _ = m(*args, kernel="xla")
    with autocast(jnp.bfloat16):
        s16, z16 = m(*args, kernel="xla")
    assert s16.dtype == z16.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(z16), np.asarray(i["z"]))
    np.testing.assert_allclose(np.asarray(s16), np.asarray(s32), atol=1e-6, rtol=1e-6)


def test_template_unit_vector_is_componentwise_sign() -> None:
    m = TemplateV2Module(4, 3, 1, 2, 1, key=KEY)
    nb = m.num_bins
    select = jnp.zeros_like(m.a_proj.weight).at[jnp.arange(3), nb + 1 + jnp.arange(3)].set(1.0)
    m = eqx.tree_at(lambda t: t.a_proj.weight, m, select)
    feats = {
        "template_restype": jnp.zeros((1, 2, 33)),
        "template_frame_rot": jnp.broadcast_to(jnp.eye(3), (1, 2, 3, 3)),
        "template_frame_t": jnp.zeros((1, 2, 3)),
        "template_cb": jnp.zeros((1, 2, 3)),
        "template_ca": jnp.array([[[3.0, -4.0, 0.0], [0.0, 0.0, 0.0]]]),
        "template_mask_cb": jnp.ones((1, 2)),
        "template_mask_frame": jnp.ones((1, 2)),
        "visibility_ids": jnp.zeros((1, 2)),
    }
    np.testing.assert_array_equal(np.asarray(m.template_features(feats))[0, 0, 1], [1, -1, 0])


def test_template_adds_pair_stack_output_doubling_v() -> None:
    fx = load_fixture(AREA, "template_v2")
    m = _template(fx)

    def outputs(t: TemplateV2Module) -> list[jax.Array]:
        return [
            p.weight
            for layer in t.pairformer.layers
            for p in (
                layer.tri_mul_out.p_out,
                layer.tri_mul_in.p_out,
                layer.tri_att_start.mha.linear_o,
                layer.tri_att_end.mha.linear_o,
                layer.transition_z.fc3,
            )
        ]

    m = eqx.tree_at(outputs, m, [jnp.zeros_like(w) for w in outputs(m)])
    i = inputs(fx)
    feats = _feats(i)
    v = m.z_proj(m.z_norm(i["z"]))[None] + m.template_features(feats)
    t_mask = np.any(np.asarray(feats["template_mask"]) != 0, axis=1).astype(np.float32)
    u = jnp.einsum("tijd,t->ijd", m.v_norm(2 * v), t_mask) / t_mask.sum()
    want = m.u_proj(jax.nn.relu(u))
    got = m(i["z"], feats, _pair(i["mask"]), kernel="xla")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-6, rtol=1e-6)
