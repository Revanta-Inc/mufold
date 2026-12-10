from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.convert import load_weights
from mufold.models.boltz2.config import Boltz2Config, boltz2_conf
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import (
    BFactorModule,
    ContactConditioning,
    DistogramModule,
    MSAModule,
    RelativePositionEncoder,
    TemplateV2Module,
    has_templates,
    token_bonds_linear,
    token_bonds_type_embedding,
    trunk_forward,
    trunk_inputs,
)
from mufold.nn.embedding import Embedding
from mufold.nn.linear import Linear, linear
from mufold.nn.norm import LayerNorm
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.weights import repo_path

WEIGHTS = repo_path("boltz2", "boltz2_conf.safetensors.index.json")
REFERENCE = Path(__file__).resolve().parent / "fixtures" / "reference"
CASES = ("protein", "complex")
RECYCLES = 3
RELATIVE = 1e-4

pytestmark = pytest.mark.skipif(
    not exists(WEIGHTS) or not all((REFERENCE / f"{c}.npz").exists() for c in CASES),
    reason="needs weights/boltz2/boltz2_conf.safetensors and the local reference captures",
)


class Trunk(eqx.Module):
    s_init: Linear
    z_init_1: Linear
    z_init_2: Linear
    rel_pos: RelativePositionEncoder
    token_bonds: Linear
    token_bonds_type: Embedding
    contact_conditioning: ContactConditioning
    s_norm: LayerNorm
    z_norm: LayerNorm
    s_recycle: Linear
    z_recycle: Linear
    template_module: TemplateV2Module | None
    msa_module: MSAModule
    pairformer_module: PairformerModule
    distogram_module: DistogramModule
    bfactor_module: BFactorModule

    def __init__(self, cfg: Boltz2Config, *, key: jax.Array) -> None:
        d = cfg.dims
        k = iter(jax.random.split(key, 16))
        self.s_init = linear(d.token_s, d.token_s, next(k))
        self.z_init_1 = linear(d.token_s, d.token_z, next(k))
        self.z_init_2 = linear(d.token_s, d.token_z, next(k))
        self.rel_pos = RelativePositionEncoder(
            d.token_z,
            fix_sym_check=cfg.fix_sym_check,
            cyclic_pos_enc=cfg.cyclic_pos_enc,
            key=next(k),
        )
        self.token_bonds = token_bonds_linear(d.token_z, key=next(k))
        self.token_bonds_type = token_bonds_type_embedding(d.token_z, key=next(k))
        self.contact_conditioning = ContactConditioning(
            d.token_z, cfg.conditioning_cutoff_min, cfg.conditioning_cutoff_max, key=next(k)
        )
        self.s_norm = LayerNorm(d.token_s)
        self.z_norm = LayerNorm(d.token_z)
        self.s_recycle = linear(d.token_s, d.token_s, next(k))
        self.z_recycle = linear(d.token_z, d.token_z, next(k))
        self.template_module = TemplateV2Module(
            d.token_z, cfg.template.template_dim, cfg.template.template_blocks, key=next(k)
        )
        self.msa_module = MSAModule(
            cfg.msa.msa_s,
            d.token_z,
            d.token_s,
            cfg.msa.msa_blocks,
            cfg.msa.pairwise_head_width,
            cfg.msa.pairwise_num_heads,
            cfg.msa.use_paired_feature,
            key=next(k),
        )
        pf = cfg.pairformer
        self.pairformer_module = PairformerModule(
            d.token_s,
            d.token_z,
            pf.num_blocks,
            pf.num_heads,
            pf.pairwise_head_width,
            pf.pairwise_num_heads,
            key=next(k),
        )
        self.distogram_module = DistogramModule(d.token_z, d.num_bins, key=next(k))
        self.bfactor_module = BFactorModule(d.token_s, d.num_bins, key=next(k))


@pytest.fixture(scope="module")
def trunk() -> Trunk:
    shape = eqx.filter_eval_shape(Trunk, boltz2_conf(), key=jax.random.key(0))
    fields = [f for f in shape.__dataclass_fields__ if getattr(shape, f) is not None]
    return eqx.tree_at(
        lambda t: [getattr(t, f) for f in fields],
        shape,
        [load_weights(getattr(shape, f), WEIGHTS, prefix=f) for f in fields],
    )


@pytest.fixture(scope="module", params=CASES)
def case(request: pytest.FixtureRequest) -> tuple[str, dict[str, np.ndarray]]:
    with np.load(REFERENCE / f"{request.param}.npz") as f:
        return request.param, dict(f)


def _feats(ref: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k.removeprefix("feat."): jnp.asarray(v) for k, v in ref.items() if k.startswith("feat.")}


def _check(name: str, got: jax.Array, want: np.ndarray, *, exact: bool = False) -> None:
    value = np.asarray(got)
    assert value.shape == want.shape, f"{name}: {value.shape} != {want.shape}"
    worst, scale = float(np.max(np.abs(value - want))), float(np.abs(want).max())
    print(f"{name}: worst |d| = {worst:.2e} / max |x| {scale:.1f} = {worst / scale:.1e}")
    if exact:
        np.testing.assert_array_equal(value, want, err_msg=name)
    else:
        assert worst <= RELATIVE * scale, f"{name}: {worst:.2e} > {RELATIVE} * {scale:.1f}"


def _masks(feats: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
    mask = feats["token_pad_mask"].astype(jnp.float32)
    return mask, mask[:, None] * mask[None, :]


def test_relative_position_encoding(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    _check(f"{name}/relpos", trunk.rel_pos(_feats(ref)), ref["relpos"], exact=True)


def test_trunk_inputs(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    embedded = eqx.filter_jit(trunk_inputs)(trunk, jnp.asarray(ref["s_inputs"]), _feats(ref))
    assert embedded.s_init is not None
    _check(f"{name}/s_init", embedded.s_init, ref["s_init"])
    _check(f"{name}/z_init", embedded.z_init, ref["z_init"])


def test_first_recycle(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    z = ref["z_init"] + trunk.z_recycle(trunk.z_norm(jnp.zeros_like(ref["z_init"])))
    _check(f"{name}/z_recycled0", z, ref["z_recycled0"])


def test_template_module(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    feats = _feats(ref)
    assert not has_templates({"template_mask": ref["feat.template_mask"]})
    _, pair_mask = _masks(feats)
    template = trunk.template_module
    assert template is not None
    z = jnp.asarray(ref["z_recycled0"])
    delta = eqx.filter_jit(lambda m, z: m(z, feats, pair_mask, kernel="xla"))(template, z)
    assert not np.any(np.asarray(delta))
    _check(f"{name}/z_template0", z + delta, ref["z_template0"], exact=True)


def test_msa_module_output_is_added_to_z_doubling_it(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    feats = _feats(ref)
    z = jnp.asarray(ref["z_template0"])
    out = eqx.filter_jit(lambda m, z: m(z, jnp.asarray(ref["s_inputs"]), feats, kernel="xla"))(trunk.msa_module, z)
    _check(f"{name}/z_msa0", z + out, ref["z_msa0"])


def test_pairformer_pass(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    feats = _feats(ref)
    mask, pair_mask = _masks(feats)
    s = ref["s_init"] + trunk.s_recycle(trunk.s_norm(jnp.zeros_like(ref["s_init"])))
    s, z = eqx.filter_jit(lambda m, s, z: m(s, z, mask, pair_mask, kernel="xla"))(
        trunk.pairformer_module, s, jnp.asarray(ref["z_msa0"])
    )
    _check(f"{name}/s_pass0", s, ref["s_pass0"])
    _check(f"{name}/z_pass0", z, ref["z_pass0"])


def test_heads(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    _check(f"{name}/pdistogram", trunk.distogram_module(ref["z"]), ref["pdistogram"])
    _check(f"{name}/pbfactor", trunk.bfactor_module(ref["s"]), ref["pbfactor"])


def test_full_trunk(trunk: Trunk, case: tuple[str, dict]) -> None:
    name, ref = case
    feats = _feats(ref)

    @eqx.filter_jit
    def run(trunk: Trunk, s_inputs: jax.Array, s_init: jax.Array, z_init: jax.Array):
        return trunk_forward(trunk, s_inputs, s_init, z_init, feats, recycling_steps=RECYCLES, kernel="xla")

    s, z = run(trunk, *(jnp.asarray(ref[k]) for k in ("s_inputs", "s_init", "z_init")))
    _check(f"{name}/s", s, ref["s"])
    _check(f"{name}/z", z, ref["z"])
