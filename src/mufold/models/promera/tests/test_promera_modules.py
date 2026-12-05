from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.convert import load_weights
from mufold.models.promera.config import MSAConfig, PairformerConfig
from mufold.models.promera.model.confidence import ConfidenceHeads
from mufold.models.promera.model.encoders import (
    PairwiseConditioning,
    RelativePositionEncoder,
    SingleConditioning,
)
from mufold.models.promera.model.transformers import (
    AdaLN,
    AtomTransformer,
    ConditionedTransitionBlock,
    DiffusionTransformerLayer,
    indexing_matrix,
)
from mufold.models.promera.model.trunk import MSALayer, PairformerLayer
from mufold.models.promera.nn import (
    AttentionPairBias,
    OuterProductMean,
    PairWeightedAveraging,
    Transition,
    TriangleMultiplication,
)
from mufold.models.promera.sampler import weighted_rigid_align
from mufold.models.promera.tests._fixtures import fixture_path
from mufold.nn.triangle import TriangleAttention
from mufold.tests._fixtures import highest_precision as highest_precision

AREA = "promera_modules"
KEY = jax.random.key(0)


def _load[M: eqx.Module](module: M, fx: dict[str, np.ndarray]) -> M:
    weights = {k.removeprefix("w."): v for k, v in fx.items() if k.startswith("w.")}
    return load_weights(module, weights)


def _pf_cfg(no_update_s: bool = False) -> PairformerConfig:
    return PairformerConfig(
        num_blocks=1,
        num_heads=4,
        pairwise_head_width=8,
        pairwise_num_heads=4,
        no_update_s=no_update_s,
    )


def run_transition(fx, i):
    return _load(Transition(32, 64, key=KEY), fx)(i["x"])


def run_attention_pair_bias(fx, i):
    m = _load(AttentionPairBias(32, 8, 4, key=KEY), fx)
    return m(i["s"], m.pair_bias(i["z"]), i["mask"])


def _trimul(outgoing: bool) -> Callable:
    def run(fx, i):
        m = _load(TriangleMultiplication(32, outgoing=outgoing, key=KEY), fx)
        return m(i["x"], i["mask"], kernel="xla")

    return run


def _triatt(starting: bool) -> Callable:
    def run(fx, i):
        m = _load(TriangleAttention(32, 8, 4, starting=starting, inf=1e9, key=KEY), fx)
        return m(i["x"], i["mask"], kernel="xla")

    return run


def run_opm(fx, i):
    return _load(OuterProductMean(16, 8, 12, key=KEY), fx)(i["m"], i["mask"])


def run_pwa(fx, i):
    return _load(PairWeightedAveraging(16, 8, 4, 2, key=KEY), fx)(i["m"], i["z"], i["mask"])


def run_msa_layer(fx, i):
    cfg = MSAConfig(msa_s=16, msa_blocks=1, pairwise_head_width=8, pairwise_num_heads=4)
    m = _load(MSALayer(16, 32, cfg, key=KEY), fx)
    z, msa = m(i["z"], i["m"], i["token_mask"], i["msa_mask"], kernel="xla")
    return {"z": z, "m": msa}


def _pairformer(no_s: bool) -> Callable:
    def run(fx, i):
        m = _load(PairformerLayer(32, 32, _pf_cfg(no_s), key=KEY), fx)
        k = i["mask"]
        s, z = m(i["s"], i["z"], k, k[:, None] * k[None, :], kernel="xla")
        return {"s": s, "z": z}

    return run


def run_adaln(fx, i):
    return _load(AdaLN(16, 24, key=KEY), fx)(i["a"], i["s"])


def run_conditioned_transition(fx, i):
    return _load(ConditionedTransitionBlock(16, 24, key=KEY), fx)(i["a"], i["s"])


def run_diffusion_transformer_layer(fx, i):
    m = _load(DiffusionTransformerLayer(4, 32, 24, 8, key=KEY), fx)
    return m(i["a"], i["s"], m.pair_bias_attn.pair_bias(i["z"]), i["mask"])


def run_atom_transformer(fx, i):
    m = AtomTransformer(32, 128, dim=16, dim_single_cond=16, dim_pairwise=4, depth=2, heads=2, key=KEY)
    m = _load(m, fx)
    biases = m.pair_biases(i["p"], n_samples=2)
    return m(i["q"], i["c"][None], biases, i["mask"], jnp.asarray(indexing_matrix(3, 32, 128)))


def run_single_conditioning(fx, i):
    m = _load(SingleConditioning(86, 16, 8, key=KEY), fx)
    return m(i["times"], i["s_trunk"], i["s_inputs"])


def run_pairwise_conditioning(fx, i):
    return _load(PairwiseConditioning(16, 16, key=KEY), fx)(i["z_trunk"], i["relpos"])


def run_relative_position(fx, i):
    return _load(RelativePositionEncoder(8, key=KEY), fx)(i)


def run_confidence_heads(fx, i):
    out = _load(ConfidenceHeads(16, 8, key=KEY), fx)(i["s"], i["z"])
    return out


def run_weighted_rigid_align(fx, i):
    return weighted_rigid_align(i["true"], i["pred"], i["weights"], i["mask"])


RUNNERS: dict[str, Callable] = {
    "transition": run_transition,
    "attention_pair_bias": run_attention_pair_bias,
    "trimul_out": _trimul(True),
    "trimul_in": _trimul(False),
    "tri_att_start": _triatt(True),
    "tri_att_end": _triatt(False),
    "opm_shallow": run_opm,
    "opm_deep": run_opm,
    "pair_weighted_averaging": run_pwa,
    "msa_layer": run_msa_layer,
    "pairformer_layer": _pairformer(False),
    "pairformer_layer_no_s": _pairformer(True),
    "adaln": run_adaln,
    "conditioned_transition": run_conditioned_transition,
    "diffusion_transformer_layer": run_diffusion_transformer_layer,
    "atom_transformer": run_atom_transformer,
    "single_conditioning": run_single_conditioning,
    "pairwise_conditioning": run_pairwise_conditioning,
    "relative_position": run_relative_position,
    "confidence_heads": run_confidence_heads,
    "weighted_rigid_align": run_weighted_rigid_align,
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_matches_reference(name):
    fx = dict(np.load(fixture_path(AREA, f"{name}.npz")))
    inputs = {k.removeprefix("in."): jnp.asarray(v) for k, v in fx.items() if k.startswith("in.")}
    out = RUNNERS[name](fx, inputs)
    expected = {k.removeprefix("out."): v for k, v in fx.items() if k.startswith("out.")}
    if "out" in fx:
        expected = {"": fx["out"]}
        out = {"": out}
    assert expected
    assert max(float(np.abs(want).max()) for want in expected.values()) > 1e-2
    if name != "weighted_rigid_align":
        assert any(k.startswith("w.") for k in fx), name
    for key, want in expected.items():
        np.testing.assert_allclose(np.asarray(out[key]), want, atol=1e-5, rtol=1e-5, err_msg=key)
