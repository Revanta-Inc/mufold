from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.protenix2.tests._fixtures import compare, inputs, load, load_fixture, needs
from mufold.nn.alphafold3.atom import AtomAttentionDecoder, AtomAttentionEncoder
from mufold.nn.alphafold3.diffusion import DiffusionConditioning, DiffusionModule
from mufold.nn.alphafold3.embedders import FourierEmbedding, InputFeatureEmbedder, RelativePositionEncoding
from mufold.nn.alphafold3.heads import ConfidenceHead, DistogramHead
from mufold.nn.alphafold3.msa import MSABlock, MSAModule, MSAPairWeightedAveraging, MSAStack, OuterProductMean
from mufold.nn.alphafold3.norm import AdaptiveLayerNorm
from mufold.nn.alphafold3.pairformer import PairformerBlock, PairformerStack
from mufold.nn.alphafold3.sampler import SamplerConfig, noise_schedule, sample_diffusion
from mufold.nn.alphafold3.template import TemplateEmbedder, template_pair_features
from mufold.nn.alphafold3.transformer import AttentionPairBias, ConditionedTransitionBlock, DiffusionTransformer
from mufold.nn.alphafold3.transition import Transition
from mufold.nn.triangle import TriangleAttention
from mufold.nn.trimul import TriangleMultiplicativeUpdate
from mufold.sampling import SamplerDraws

AREA = "modules"
KEY = jax.random.key(0)
XLA: dict[str, Any] = {"kernel": "xla"}
KERNELS: dict[str, Any] = {"trimul_kernel": "xla", "triattn_kernel": "xla"}
TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}
# The initial 2560 Å noise amplifies float32 roundoff.
TOLERANCES = {"sample_diffusion": {"atol": 1e-3, "rtol": 1e-5}}

pytestmark = [needs(AREA), pytest.mark.usefixtures("on_cpu")]

type Fixture = dict[str, np.ndarray]


def _atoms(x: dict[str, Any]) -> dict[str, Any]:
    return {
        "ref_pos": x["ref_pos"],
        "ref_charge": x["ref_charge"],
        "ref_mask": x["ref_mask"],
        "ref_element": x["ref_element"],
        "ref_atom_name_chars": x["ref_atom_name_chars"].reshape(-1, 4, 64),
        "d_lm": x["d_lm"],
        "v_lm": x["v_lm"].astype(jnp.float32),
        "atom_to_token_idx": x["atom_to_token_idx"],
    }


def _encode(module: AtomAttentionEncoder, x: dict[str, Any], **kw: Any) -> tuple:
    a = _atoms(x)
    return module(
        a["ref_pos"],
        a["ref_charge"],
        a["ref_mask"],
        a["ref_element"],
        a["ref_atom_name_chars"],
        a["d_lm"],
        a["v_lm"],
        a["atom_to_token_idx"],
        **kw,
    )


def run_transition(fx: Fixture, x: dict[str, Any]) -> Any:
    return load(Transition(x["x"].shape[-1], 4, key=KEY), fx)(x["x"], chunk_size=0)


def run_adaptive_layer_norm(fx: Fixture, x: dict[str, Any]) -> Any:
    return load(AdaptiveLayerNorm(c_a=x["a"].shape[-1], c_s=x["s"].shape[-1], key=KEY), fx)(x["a"], x["s"])


def run_conditioned_transition_block(fx: Fixture, x: dict[str, Any]) -> Any:
    module = ConditionedTransitionBlock(x["a"].shape[-1], x["s"].shape[-1], key=KEY)
    return load(module, fx)(x["a"], x["s"])


def run_attention_pair_bias_trunk(fx: Fixture, x: dict[str, Any]) -> Any:
    c_a, c_z = x["a"].shape[-1], x["z"].shape[-1]
    module = AttentionPairBias(has_s=False, create_offset_ln_z=True, n_heads=4, c_a=c_a, c_z=c_z, key=KEY)
    return load(module, fx)(x["a"], None, x["z"])


def run_attention_pair_bias_conditioned(fx: Fixture, x: dict[str, Any]) -> Any:
    c_a, c_s, c_z = x["a"].shape[-1], x["s"].shape[-1], x["z"].shape[-1]
    module = AttentionPairBias(has_s=True, n_heads=4, c_a=c_a, c_s=c_s, c_z=c_z, key=KEY)
    return load(module, fx)(x["a"], x["s"], x["z"])


def run_diffusion_transformer(fx: Fixture, x: dict[str, Any]) -> Any:
    c_a, c_s, c_z = x["a"].shape[-1], x["s"].shape[-1], x["z"].shape[-1]
    module = DiffusionTransformer(c_a, c_s, c_z, 2, 4, key=KEY)
    return load(module, fx)(x["a"], x["s"], x["z"])


def _trimul(fx: Fixture, x: dict[str, Any], outgoing: bool) -> Any:
    c_z = x["z"].shape[-1]
    return load(TriangleMultiplicativeUpdate(c_z, 16, outgoing=outgoing, key=KEY), fx)(x["z"], x["mask"], **XLA)


def run_tri_mul_out(fx: Fixture, x: dict[str, Any]) -> Any:
    return _trimul(fx, x, outgoing=True)


def run_tri_mul_in(fx: Fixture, x: dict[str, Any]) -> Any:
    return _trimul(fx, x, outgoing=False)


def run_tri_att_start(fx: Fixture, x: dict[str, Any]) -> Any:
    return load(TriangleAttention(x["z"].shape[-1], 8, 4, key=KEY), fx)(x["z"], x["mask"], **XLA)


def run_tri_att_end(fx: Fixture, x: dict[str, Any]) -> Any:
    module = load(TriangleAttention(x["z"].shape[-1], 8, 4, key=KEY), fx)
    return jnp.swapaxes(module(jnp.swapaxes(x["z"], 0, 1), x["mask"].T, **XLA), 0, 1)


def _pairformer_block(fx: Fixture, x: dict[str, Any], *, scaled: bool, single: bool) -> Any:
    c_z = x["z"].shape[-1]
    if single:
        module = PairformerBlock(key=KEY, n_heads=4, c_z=c_z, c_s=x["s"].shape[-1], hidden_scale_up=scaled)
        s, z = load(module, fx)(x["s"], x["z"], **KERNELS)
        return {"0": s, "1": z}
    module = PairformerBlock(key=KEY, c_z=c_z, c_s=0, hidden_scale_up=scaled)
    return load(module, fx)(None, x["z"], **KERNELS)[1]


def run_pairformer_block_plain(fx: Fixture, x: dict[str, Any]) -> Any:
    return _pairformer_block(fx, x, scaled=False, single=True)


def run_pairformer_block_scaled(fx: Fixture, x: dict[str, Any]) -> Any:
    return _pairformer_block(fx, x, scaled=True, single=True)


def run_pairformer_block_pair_only_plain(fx: Fixture, x: dict[str, Any]) -> Any:
    return _pairformer_block(fx, x, scaled=False, single=False)


def run_pairformer_block_pair_only_scaled(fx: Fixture, x: dict[str, Any]) -> Any:
    return _pairformer_block(fx, x, scaled=True, single=False)


def run_pairformer_stack(fx: Fixture, x: dict[str, Any]) -> Any:
    c_z, c_s = x["z"].shape[-1], x["s"].shape[-1]
    module = PairformerStack(key=KEY, n_blocks=2, n_heads=4, c_z=c_z, c_s=c_s, hidden_scale_up=True)
    s, z = load(module, fx)(x["s"], x["z"], **KERNELS)
    return {"0": s, "1": z}


def run_outer_product_mean(fx: Fixture, x: dict[str, Any]) -> Any:
    c_z = fx["out"].shape[-1]
    return load(OuterProductMean(c_m=x["m"].shape[-1], c_z=c_z, c_hidden=8, key=KEY), fx)(x["m"])


def run_msa_pair_weighted_averaging(fx: Fixture, x: dict[str, Any]) -> Any:
    module = MSAPairWeightedAveraging(key=KEY, c_m=x["m"].shape[-1], c=8, c_z=x["z"].shape[-1])
    return load(module, fx)(x["m"], x["z"])


def run_msa_stack(fx: Fixture, x: dict[str, Any]) -> Any:
    return load(MSAStack(key=KEY, c_m=x["m"].shape[-1], c_z=x["z"].shape[-1]), fx)(x["m"], x["z"])


def _msa_block(fx: Fixture, x: dict[str, Any], *, last: bool) -> Any:
    c_m, c_z = x["m"].shape[-1], x["z"].shape[-1]
    module = MSABlock(key=KEY, c_m=c_m, c_z=c_z, c_hidden=8, is_last_block=last, hidden_scale_up=True, opm_first=True)
    m, z = load(module, fx)(x["m"], x["z"], **KERNELS)
    return {"1": z} if last else {"0": m, "1": z}


def run_msa_block(fx: Fixture, x: dict[str, Any]) -> Any:
    return _msa_block(fx, x, last=False)


def run_msa_block_last(fx: Fixture, x: dict[str, Any]) -> Any:
    return _msa_block(fx, x, last=True)


def run_msa_module(fx: Fixture, x: dict[str, Any]) -> Any:
    c_m = fx["w.linear_no_bias_m.weight"].shape[0]
    module = MSAModule(
        key=KEY,
        n_blocks=2,
        c_m=c_m,
        c_z=x["z"].shape[-1],
        c_s_inputs=x["s_inputs"].shape[-1],
        hidden_scale_up=True,
        opm_first=True,
    )
    module = load(module, fx)
    m = module.embed_msa(
        jax.nn.one_hot(x["msa"], 32),
        x["has_deletion"][..., None],
        x["deletion_value"][..., None],
        x["s_inputs"],
    )
    rows = jnp.zeros(x["msa"].shape[0], bool).at[x["rows"]].set(True)
    msa_mask = jnp.broadcast_to(rows[:, None], x["msa"].shape).astype(jnp.float32)
    return module(m, x["z"], msa_mask=msa_mask, **KERNELS)


def run_template_embedder(fx: Fixture, x: dict[str, Any]) -> Any:
    c = fx["w.linear_no_bias_z.weight"].shape[0]
    module = load(TemplateEmbedder(key=KEY, n_blocks=2, c=c, c_z=x["z"].shape[-1], hidden_scale_up=True), fx)
    valid = (x["asym_id"][:, None] == x["asym_id"][None, :]).astype(jnp.float32)
    features = jnp.stack(
        [
            template_pair_features(
                distogram=x["template_distogram"][i],
                pseudo_beta_mask=x["template_pseudo_beta_mask"][i],
                aatype=x["template_aatype"][i],
                unit_vector=x["template_unit_vector"][i],
                backbone_frame_mask=x["template_backbone_frame_mask"][i],
                valid=valid,
            )
            for i in range(x["template_aatype"].shape[0])
        ]
    )
    return module(features, x["z"], **KERNELS)


def run_relative_position_encoding(fx: Fixture, x: dict[str, Any]) -> Any:
    module = load(RelativePositionEncoding(key=KEY, c_z=fx["out"].shape[-1]), fx)
    batch = {k: x[k] for k in ("asym_id", "residue_index", "entity_id", "token_index", "sym_id")}
    np.testing.assert_array_equal(np.asarray(module.features(batch)), np.asarray(x["relp"]))
    return module(module.features(batch))


def run_fourier_embedding(fx: Fixture, x: dict[str, Any]) -> Any:
    return load(FourierEmbedding(fx["w.w"].shape[0], key=KEY), fx)(x["t"])


def run_input_feature_embedder(fx: Fixture, x: dict[str, Any]) -> Any:
    c_atom = fx["w.atom_attention_encoder.linear_no_bias_ref_pos.weight"].shape[0]
    c_atompair = fx["w.atom_attention_encoder.linear_no_bias_d.weight"].shape[0]
    c_token = fx["w.atom_attention_encoder.linear_no_bias_q.weight"].shape[0]
    module = InputFeatureEmbedder(key=KEY, c_atom=c_atom, c_atompair=c_atompair, c_token=c_token)
    batch = _atoms(x) | {k: x[k] for k in ("restype", "profile", "deletion_mean")}
    return load(module, fx)(batch, x["restype"].shape[0])


def _encoder(fx: Fixture, *, has_coords: bool, c_s: int = 384, c_z: int = 128, prefix: str = "") -> Any:
    head = f"w.{prefix}." if prefix else "w."
    return AtomAttentionEncoder(
        key=KEY,
        has_coords=has_coords,
        c_token=fx[f"{head}linear_no_bias_q.weight"].shape[0],
        c_atom=fx[f"{head}linear_no_bias_ref_pos.weight"].shape[0],
        c_atompair=fx[f"{head}linear_no_bias_d.weight"].shape[0],
        c_s=c_s,
        c_z=c_z,
        n_blocks=2,
        n_heads=4,
    )


def run_atom_attention_encoder(fx: Fixture, x: dict[str, Any]) -> Any:
    n_token = fx["out.0"].shape[-2]
    a, q, c, p = _encode(load(_encoder(fx, has_coords=False), fx), x, n_token=n_token)
    return {"0": a, "1": q, "2": c, "3": p}


def run_atom_attention_encoder_coords(fx: Fixture, x: dict[str, Any]) -> Any:
    module = load(_encoder(fx, has_coords=True, c_s=x["s"].shape[-1], c_z=x["z"].shape[-1]), fx)
    a, q, c, p = _encode(module, x, r_l=x["r_l"], s=x["s"][None], z=x["z"])
    return {"0": a, "1": q, "2": c, "3": p}


def run_atom_attention_decoder(fx: Fixture, x: dict[str, Any]) -> Any:
    module = AtomAttentionDecoder(
        key=KEY,
        c_token=x["a"].shape[-1],
        c_atom=x["q_skip"].shape[-1],
        c_atompair=x["p_skip"].shape[-1],
        n_blocks=2,
        n_heads=4,
    )
    p_skip = x["p_skip"] if x["p_skip"].ndim == 4 else x["p_skip"][0]
    return load(module, fx)(x["a"], x["q_skip"], x["c_skip"], p_skip, x["atom_to_token_idx"])


def run_diffusion_conditioning(fx: Fixture, x: dict[str, Any]) -> Any:
    module = DiffusionConditioning(
        key=KEY,
        c_z=x["z_trunk"].shape[-1],
        c_s=x["s_trunk"].shape[-1],
        c_s_inputs=x["s_inputs"].shape[-1],
        c_noise_embedding=fx["w.fourier_embedding.w"].shape[0],
    )
    module = load(module, fx)
    pair_z = module.prepare_pair(x["relp"], x["z_trunk"])
    return {"0": module(x["t"], x["s_inputs"], x["s_trunk"], pair_z), "1": pair_z}


def run_diffusion_module(fx: Fixture, x: dict[str, Any]) -> Any:
    module = DiffusionModule(
        key=KEY,
        c_atom=fx["w.atom_attention_encoder.linear_no_bias_ref_pos.weight"].shape[0],
        c_atompair=fx["w.atom_attention_encoder.linear_no_bias_d.weight"].shape[0],
        c_token=fx["w.atom_attention_encoder.linear_no_bias_q.weight"].shape[0],
        c_s=x["s_trunk"].shape[-1],
        c_z=x["z_trunk"].shape[-1],
        c_s_inputs=x["s_inputs"].shape[-1],
        atom_encoder={"n_blocks": 1, "n_heads": 4},
        transformer={"n_blocks": 2, "n_heads": 4},
        atom_decoder={"n_blocks": 1, "n_heads": 4},
    )
    module = load(module, fx)
    batch = _atoms(x)
    pair_z = module.diffusion_conditioning.prepare_pair(x["relp"], x["z_trunk"])
    cache = module.atom_attention_encoder.prepare_cache(
        batch["ref_pos"],
        batch["ref_charge"],
        batch["ref_mask"],
        batch["ref_element"],
        batch["ref_atom_name_chars"],
        batch["d_lm"],
        batch["v_lm"],
        batch["atom_to_token_idx"],
        z=pair_z,
    )
    return module(x["x_noisy"], x["t"], batch, x["s_inputs"], x["s_trunk"], pair_z, cache)


def run_distogram_head(fx: Fixture, x: dict[str, Any]) -> Any:
    module = DistogramHead(key=KEY, c_z=x["z"].shape[-1], no_bins=fx["out"].shape[-1])
    return load(module, fx)(x["z"])


def run_confidence_head(fx: Fixture, x: dict[str, Any]) -> Any:
    module = ConfidenceHead(
        key=KEY,
        n_blocks=1,
        c_s=x["s_trunk"].shape[-1],
        c_z=x["z_trunk"].shape[-1],
        c_s_inputs=x["s_inputs"].shape[-1],
        max_atoms_per_token=24,
        hidden_scale_up=True,
    )
    module = load(module, fx)
    s, z = module.condition(x["s_inputs"], x["s_trunk"], x["z_trunk"])
    rep = jnp.nonzero(x["distogram_rep_atom_mask"])[0]

    def score(coords: Any) -> Any:
        out = module.score(s, z, coords[rep], x["atom_to_token_idx"], x["atom_to_tokatom_idx"], **KERNELS)
        return out.plddt, out.pae, out.pde, out.resolved

    plddt, pae, pde, resolved = jax.lax.map(score, x["coords"])
    return {"plddt": plddt, "pae": pae, "pde": pde, "resolved": resolved}


def run_noise_schedule(fx: Fixture, x: dict[str, Any]) -> Any:
    return noise_schedule(int(x["n_step"]))


def run_sample_diffusion(fx: Fixture, x: dict[str, Any]) -> Any:
    draws = SamplerDraws(
        init_noise=jnp.asarray(fx["out.init"]),
        noise=jnp.asarray(fx["out.noise"]).swapaxes(0, 1),
        rotation=jnp.asarray(fx["out.rotation"]).swapaxes(-1, -2).swapaxes(0, 1),
        translation=jnp.asarray(fx["out.translation"]).swapaxes(0, 1),
    )

    def denoise(x_noisy: Any, t: Any) -> Any:
        return x_noisy @ x["weight"] / (1 + t[..., None, None])

    return sample_diffusion(
        denoise, KEY, draws.init_noise.shape, config=SamplerConfig(), schedule=x["schedule"], draws=draws
    )


RUNNERS: dict[str, Callable[[Fixture, dict[str, Any]], Any]] = {
    name.removeprefix("run_"): fn for name, fn in list(globals().items()) if name.startswith("run_")
}


@pytest.mark.parametrize("name", sorted(RUNNERS))
def test_module_parity(name: str) -> None:
    fx = load_fixture(AREA, name)
    expected = {"out": fx["out.x"]} if name == "sample_diffusion" else fx
    worst = compare(RUNNERS[name](fx, inputs(fx)), expected, **TOLERANCES.get(name, TOLERANCE))
    assert worst < 1e-4, f"{name}: worst relative deviation {worst:.2e}"
