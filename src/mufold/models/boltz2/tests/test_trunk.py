import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.models.boltz2.model.pairformer import PairformerLayer
from mufold.models.boltz2.model.trunk import RelativePositionEncoder, TemplateV2Module
from mufold.nn.precision import autocast
from mufold.tests._fixtures import highest_precision as highest_precision

KEY = jax.random.key(0)


def _randomize(module, seed: int):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0.0, 0.25, x.shape), x.dtype) if eqx.is_inexact_array(x) else x,
        module,
    )


def test_relpos_wraps_long_offsets_only_when_a_chain_is_cyclic() -> None:
    m = _randomize(RelativePositionEncoder(16, key=KEY), seed=0)
    w = np.asarray(m.linear_layer.weight)
    r = m.r_max
    n = 40
    # For period 40 and indices [0, 38], d = -38 wraps to +2 (bin r + 2) vs non-cyclic d = -38 clipped to 0.
    res_idx = jnp.array([0, 1, 2, 3, 4, 38], jnp.int32)
    with_cyclic = {
        "asym_id": jnp.zeros((6,), jnp.int32),
        "residue_index": res_idx,
        "entity_id": jnp.zeros((6,), jnp.int32),
        "token_index": jnp.arange(6, dtype=jnp.int32),
        "sym_id": jnp.zeros((6,), jnp.int32),
        "cyclic_period": jnp.full((6,), n, jnp.int32),
    }
    without = with_cyclic | {"cyclic_period": jnp.zeros((6,), jnp.int32)}
    # Same chain, different residue, same entity, sym_diff = 0:
    # token bin = 2*r + 1, same_entity = 1, sym bin = 2*s + 1 (wait: sym_id diff = 0 -> s)
    rest = w[:, 2 * (r + 1) + (2 * r + 1)] + w[:, 4 * (r + 1)] + w[:, 4 * (r + 1) + 1 + m.s_max]
    # With cyclic period 40: d = 0 - 38 = -38 -> wrapped = +2 -> bin = r + 2.
    # Without cyclic: d = -38 -> clipped to -r -> bin = 0.
    for feats, bin_ in ((with_cyclic, r + 2), (without, 0)):
        got = np.asarray(m(feats))[0, 5]
        np.testing.assert_allclose(got, w[:, bin_] + rest, atol=1e-6)


def test_pairformer_sequence_track_is_float32_under_bf16() -> None:
    m = _randomize(PairformerLayer(32, 16, 4, 8, 2, key=KEY), seed=1)

    def outputs(layer: PairformerLayer) -> list[jax.Array]:
        projections = (layer.tri_mul_out.p_out, layer.tri_mul_in.p_out, layer.tri_att_start.mha.linear_o)
        projections += (layer.tri_att_end.mha.linear_o, layer.transition_z.fc3)
        return [p.weight for p in projections]

    m = eqx.tree_at(outputs, m, [jnp.zeros_like(w) for w in outputs(m)])
    rng = np.random.default_rng(2)
    s = jnp.asarray(rng.normal(size=(6, 32)), jnp.float32)
    z = jnp.asarray(rng.normal(size=(6, 6, 16)), jnp.float32)
    mask = jnp.ones((6,), jnp.float32).at[-1].set(0.0)
    args = (s, z, mask, mask[:, None] * mask[None, :])
    s32, _ = m(*args, kernel="xla")
    with autocast(jnp.bfloat16):
        s16, z16 = m(*args, kernel="xla")
    assert s16.dtype == z16.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(z16), np.asarray(z))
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
    m = _randomize(TemplateV2Module(16, 16, 2, 8, 2, key=KEY), seed=3)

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
    rng = np.random.default_rng(4)
    t_cnt, n = 2, 5
    z = jnp.asarray(rng.normal(size=(n, n, 16)), jnp.float32)
    mask = jnp.ones((n,), jnp.float32).at[-1].set(0.0)
    feats = {
        "template_restype": jax.nn.one_hot(jnp.asarray(rng.integers(0, 33, size=(t_cnt, n))), 33),
        "template_frame_rot": jnp.broadcast_to(jnp.eye(3), (t_cnt, n, 3, 3)),
        "template_frame_t": jnp.asarray(rng.normal(size=(t_cnt, n, 3)), jnp.float32),
        "template_cb": jnp.asarray(rng.normal(size=(t_cnt, n, 3)), jnp.float32),
        "template_ca": jnp.asarray(rng.normal(size=(t_cnt, n, 3)), jnp.float32),
        "template_mask_cb": jnp.ones((t_cnt, n), jnp.float32),
        "template_mask_frame": jnp.ones((t_cnt, n), jnp.float32),
        "template_mask": jnp.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0]], jnp.float32),
        "visibility_ids": jnp.zeros((t_cnt, n), jnp.float32),
    }
    v = m.z_proj(m.z_norm(z))[None] + m.template_features(feats)
    t_mask = np.any(np.asarray(feats["template_mask"]) != 0, axis=1).astype(np.float32)
    u = jnp.einsum("tijd,t->ijd", m.v_norm(2 * v), t_mask) / t_mask.sum()
    want = m.u_proj(jax.nn.relu(u))
    got = m(z, feats, mask[:, None] * mask[None, :], kernel="xla")
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-6, rtol=1e-6)
