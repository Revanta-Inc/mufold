from collections.abc import Iterable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model import all_atom_multimer, geometry
from mufold.models.alphafold2.model.all_atom_multimer import make_backbone_affine
from mufold.models.alphafold2.nn import Initializer, LayerNorm, Linear

__all__ = [
    "FoldIteration",
    "InvariantPointAttention",
    "MultiRigidSidechain",
    "PointProjection",
    "QuatRigid",
    "StructureModule",
    "generate_monomer_rigids",
    "l2_normalize",
    "make_backbone_affine",
]


class QuatRigid(eqx.Module):
    rigid: Linear
    full_quat: bool = eqx.field(static=True)

    def __init__(
        self,
        num_channel: int,
        *,
        rigid_shape: int | Iterable[int] = (),
        full_quat: bool = False,
        init: Initializer = "zeros",
        key: PRNGKeyArray,
    ) -> None:
        rigid_shape = (rigid_shape,) if isinstance(rigid_shape, int) else tuple(rigid_shape)
        rigid_dim = 7 if full_quat else 6
        self.rigid = Linear(
            num_channel,
            (*rigid_shape, rigid_dim),
            initializer=init,
            precision=jax.lax.Precision.HIGHEST,
            key=key,
        )
        self.full_quat = full_quat

    def __call__(self, activations: Float[Array, "... c"]) -> geometry.Rigid3Array:
        rigid_flat = geometry.unstack(self.rigid(activations))
        if self.full_quat:
            qw, qx, qy, qz = rigid_flat[:4]
            translation = rigid_flat[4:]
        else:
            qx, qy, qz = rigid_flat[:3]
            qw = jnp.ones_like(qx)
            translation = rigid_flat[3:]
        rotation = geometry.Rot3Array.from_quaternion(qw, qx, qy, qz, normalize=True)
        return geometry.Rigid3Array(rotation, geometry.Vec3Array(*translation))


class PointProjection(eqx.Module):
    point_projection: Linear
    num_points: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, num_points: int | Iterable[int], num_channel: int, *, key: PRNGKeyArray) -> None:
        self.num_points = (num_points,) if isinstance(num_points, int) else tuple(num_points)
        output_shape = (*self.num_points[:-1], 3 * self.num_points[-1])
        self.point_projection = Linear(num_channel, output_shape, precision=jax.lax.Precision.HIGHEST, key=key)

    def project(
        self, activations: Float[Array, "n c"], rigids: geometry.Rigid3Array
    ) -> tuple[geometry.Vec3Array, geometry.Vec3Array]:
        """``(points_global, points_local)``, each ``[n, *num_points]``."""
        n_output_dims = len(self.num_points)
        points_local = self.point_projection(activations)
        points_local = geometry.Vec3Array(*jnp.split(points_local, 3, axis=-1))
        rigids = rigids[(..., *(None,) * n_output_dims)]
        return rigids.apply_to_point(points_local), points_local

    def __call__(self, activations: Float[Array, "n c"], rigids: geometry.Rigid3Array) -> geometry.Vec3Array:
        return self.project(activations, rigids)[0]


class InvariantPointAttention(eqx.Module):
    trainable_point_weights: Float[Array, " h"]
    q_point_projection: PointProjection
    k_point_projection: PointProjection
    q_scalar_projection: Linear
    k_scalar_projection: Linear
    attention_2d: Linear
    v_scalar_projection: Linear
    v_point_projection: PointProjection
    output_projection: Linear
    num_head: int = eqx.field(static=True)
    num_point_qk: int = eqx.field(static=True)
    num_scalar_qk: int = eqx.field(static=True)
    dist_epsilon: float = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        pair_channel: int,
        *,
        zero_init: bool = True,
        dist_epsilon: float = 1e-8,
        key: PRNGKeyArray,
    ) -> None:
        c = config.num_channel
        h = config.num_head
        keys = iter(jax.random.split(key, 8))
        # softplus^{-1}(1)
        self.trainable_point_weights = jnp.full((h,), np.log(np.exp(1.0) - 1.0), jnp.float32)
        self.q_point_projection = PointProjection((h, config.num_point_qk), c, key=next(keys))
        self.k_point_projection = PointProjection((h, config.num_point_qk), c, key=next(keys))
        self.q_scalar_projection = Linear(c, (h, config.num_scalar_qk), use_bias=False, key=next(keys))
        self.k_scalar_projection = Linear(c, (h, config.num_scalar_qk), use_bias=False, key=next(keys))
        self.attention_2d = Linear(pair_channel, h, key=next(keys))
        self.v_scalar_projection = Linear(c, (h, config.num_scalar_v), use_bias=False, key=next(keys))
        self.v_point_projection = PointProjection((h, config.num_point_v), c, key=next(keys))
        num_final = h * (config.num_scalar_v + 4 * config.num_point_v + pair_channel)
        self.output_projection = Linear(num_final, c, initializer="zeros" if zero_init else "linear", key=next(keys))
        self.num_head = h
        self.num_point_qk = config.num_point_qk
        self.num_scalar_qk = config.num_scalar_qk
        self.dist_epsilon = dist_epsilon

    def __call__(
        self,
        inputs_1d: Float[Array, "n c"],
        inputs_2d: Float[Array, "n n c_z"],
        mask: Float[Array, "n 1"],
        rigid: geometry.Rigid3Array,
    ) -> Float[Array, "n c"]:
        attn_logits = 0.0

        # Each point pair (q, k) contributes Var [0.5 ||q||^2 - <q, k>] = 9 / 2.
        point_variance = max(self.num_point_qk, 1) * 9.0 / 2
        point_weights = np.sqrt(1.0 / point_variance)
        trainable_point_weights = jnp.logaddexp(
            self.trainable_point_weights, jnp.zeros_like(self.trainable_point_weights)
        )
        point_weights = point_weights * trainable_point_weights

        q_point = self.q_point_projection(inputs_1d, rigid)  # [n, h, p]
        k_point = self.k_point_projection(inputs_1d, rigid)
        num_res, num_head, num_p = q_point.x.shape

        def point_logits_slab(q_slab: geometry.Vec3Array) -> Array:
            d2 = geometry.square_euclidean_distance(q_slab[:, None, :, :], k_point[None, :, :, :], epsilon=0.0)
            return -0.5 * jnp.sum(point_weights[:, None] * d2, axis=-1)

        per_q = num_res * num_head * num_p * 3 * 4
        raw_q = max(1, (64 << 20) // max(1, per_q))
        q_chunk = min(num_res, 1 << (raw_q.bit_length() - 1))
        if num_res <= q_chunk:
            attn_qk_point = point_logits_slab(q_point)
        else:
            full_q = (num_res // q_chunk) * q_chunk
            starts_q = jnp.arange(0, full_q, q_chunk, dtype=jnp.int32)
            body_q = jax.checkpoint(
                lambda i0: point_logits_slab(
                    jax.tree.map(lambda a: jax.lax.dynamic_slice_in_dim(a, i0, q_chunk, axis=0), q_point)
                ),
                prevent_cse=False,
            )
            attn_qk_point = jax.lax.map(body_q, starts_q).reshape(full_q, num_res, num_head)
            if full_q != num_res:
                tail_q = point_logits_slab(jax.tree.map(lambda a: a[full_q:], q_point))
                attn_qk_point = jnp.concatenate((attn_qk_point, tail_q), axis=0)
        attn_logits += attn_qk_point

        # Each scalar pair (q, k) contributes Var q*k = 1.
        scalar_variance = max(self.num_scalar_qk, 1) * 1.0
        scalar_weights = np.sqrt(1.0 / scalar_variance)
        q_scalar = self.q_scalar_projection(inputs_1d)
        k_scalar = self.k_scalar_projection(inputs_1d)
        q_scalar *= scalar_weights
        attn_logits += jnp.einsum("qhc,khc->qkh", q_scalar, k_scalar)

        attn_logits += self.attention_2d(inputs_2d)

        mask_2d = mask * jnp.swapaxes(mask, -1, -2)
        attn_logits -= 1e5 * (1.0 - mask_2d[..., None])

        attn_logits *= np.sqrt(1.0 / 3)  # three logit terms
        attn = jax.nn.softmax(attn_logits, axis=-2)  # over keys

        v_scalar = self.v_scalar_projection(inputs_1d)
        result_scalar = jnp.einsum("qkh,khc->qhc", attn, v_scalar)

        v_point = self.v_point_projection(inputs_1d, rigid)

        def point_val_slab(attn_slab: Array) -> geometry.Vec3Array:
            return jax.tree.map(lambda x: jnp.sum(attn_slab[..., None] * x, axis=-3), v_point[None])

        num_pv = v_point.x.shape[-1]
        per_qv = num_res * num_head * num_pv * 3 * 4
        raw_qv = max(1, (64 << 20) // max(1, per_qv))
        qv_chunk = min(num_res, 1 << (raw_qv.bit_length() - 1))
        if num_res <= qv_chunk:
            result_point_global = point_val_slab(attn)
        else:
            full_qv = (num_res // qv_chunk) * qv_chunk
            starts_qv = jnp.arange(0, full_qv, qv_chunk, dtype=jnp.int32)
            body_qv = jax.checkpoint(
                lambda i0: point_val_slab(jax.lax.dynamic_slice_in_dim(attn, i0, qv_chunk, axis=0)),
                prevent_cse=False,
            )
            mapped_qv = jax.lax.map(body_qv, starts_qv)
            result_point_global = jax.tree.map(lambda a: a.reshape(full_qv, num_head, num_pv), mapped_qv)
            if full_qv != num_res:
                tail_qv = point_val_slab(attn[full_qv:])
                result_point_global = jax.tree.map(
                    lambda r, t: jnp.concatenate((r, t), axis=0), result_point_global, tail_qv
                )

        num_query_residues, _ = inputs_1d.shape
        flat_shape = [num_query_residues, -1]
        output_features = [jnp.reshape(result_scalar, flat_shape)]

        result_point_global = jax.tree.map(lambda r: jnp.reshape(r, flat_shape), result_point_global)
        result_point_local = rigid[..., None].apply_inverse_to_point(result_point_global)
        output_features.extend([result_point_local.x, result_point_local.y, result_point_local.z])
        output_features.append(result_point_local.norm(self.dist_epsilon))

        result_attention_over_2d = jnp.einsum("ijh,ijc->ihc", attn, inputs_2d)
        output_features.append(jnp.reshape(result_attention_over_2d, flat_shape))

        return self.output_projection(jnp.concatenate(output_features, axis=-1))


def l2_normalize(x: Array, axis: int = -1, epsilon: float = 1e-12) -> Array:
    return x / jnp.sqrt(jnp.maximum(jnp.sum(x**2, axis=axis, keepdims=True), epsilon))


class MultiRigidSidechain(eqx.Module):
    """Torsion angles from activations, then frames and atom14 positions (Suppl. Alg. 20, 24)."""

    input_projection: Linear
    input_projection_1: Linear
    resblock1: Linear
    resblock2: Linear
    resblock1_1: Linear
    resblock2_1: Linear
    unnormalized_angles: Linear

    def __init__(
        self,
        config: Config,
        repr_channels: tuple[int, int],
        *,
        zero_init: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        assert config.num_residual_block == 2, "resblock fields are written out for 2 blocks"
        c = config.num_channel
        final_init = "zeros" if zero_init else "linear"
        keys = iter(jax.random.split(key, 7))
        self.input_projection = Linear(repr_channels[0], c, key=next(keys))
        self.input_projection_1 = Linear(repr_channels[1], c, key=next(keys))
        self.resblock1 = Linear(c, c, initializer="relu", key=next(keys))
        self.resblock2 = Linear(c, c, initializer=final_init, key=next(keys))
        self.resblock1_1 = Linear(c, c, initializer="relu", key=next(keys))
        self.resblock2_1 = Linear(c, c, initializer=final_init, key=next(keys))
        self.unnormalized_angles = Linear(c, 14, key=next(keys))

    def __call__(
        self,
        rigid: geometry.Rigid3Array,
        representations_list: list[Float[Array, "n c"]],
        aatype: Int[Array, " n"],
    ) -> dict[str, Any]:
        projections = (self.input_projection, self.input_projection_1)
        act = [proj(jax.nn.relu(x)) for proj, x in zip(projections, representations_list, strict=True)]
        act = sum(act)

        for resblock1, resblock2 in (
            (self.resblock1, self.resblock2),
            (self.resblock1_1, self.resblock2_1),
        ):
            old_act = act
            act = resblock1(jax.nn.relu(act))
            act = resblock2(jax.nn.relu(act))
            act += old_act

        num_res = act.shape[0]
        unnormalized_angles = self.unnormalized_angles(jax.nn.relu(act))
        unnormalized_angles = jnp.reshape(unnormalized_angles, [num_res, 7, 2])
        angles = l2_normalize(unnormalized_angles, axis=-1)

        all_frames_to_global = all_atom_multimer.torsion_angles_to_frames(aatype, rigid, angles)
        pred_positions = all_atom_multimer.frames_and_literature_positions_to_atom14_pos(aatype, all_frames_to_global)
        return {
            "angles_sin_cos": angles,
            "unnormalized_angles_sin_cos": unnormalized_angles,
            "atom_pos": pred_positions,
            "frames": all_frames_to_global,
        }


class FoldIteration(eqx.Module):
    invariant_point_attention: InvariantPointAttention
    attention_layer_norm: LayerNorm
    transition: Linear
    transition_1: Linear
    transition_2: Linear
    transition_layer_norm: LayerNorm
    quat_rigid: QuatRigid
    rigid_sidechain: MultiRigidSidechain
    position_scale: float = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        seq_channel: int,
        pair_channel: int,
        *,
        zero_init: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        assert config.num_layer_in_transition == 3, "transition fields are written out for 3"
        c = config.num_channel
        final_init = "zeros" if zero_init else "linear"
        k_ipa, k_t0, k_t1, k_t2, k_rigid, k_sc = jax.random.split(key, 6)
        self.invariant_point_attention = InvariantPointAttention(config, pair_channel, zero_init=zero_init, key=k_ipa)
        self.attention_layer_norm = LayerNorm(c)
        self.transition = Linear(c, c, initializer="relu", key=k_t0)
        self.transition_1 = Linear(c, c, initializer="relu", key=k_t1)
        self.transition_2 = Linear(c, c, initializer=final_init, key=k_t2)
        self.transition_layer_norm = LayerNorm(c)
        self.quat_rigid = QuatRigid(c, init=final_init, key=k_rigid)
        self.rigid_sidechain = MultiRigidSidechain(config.sidechain, (c, seq_channel), zero_init=zero_init, key=k_sc)
        self.position_scale = config.position_scale

    def __call__(
        self,
        activations: Mapping[str, Any],
        aatype: Int[Array, " n"],
        sequence_mask: Float[Array, "n 1"],
        update_rigid: bool,
        initial_act: Float[Array, "n c_s"],
        static_feat_2d: Float[Array, "n n c_z"],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        rigid = activations["rigid"]
        act = activations["act"]
        act += self.invariant_point_attention(inputs_1d=act, inputs_2d=static_feat_2d, mask=sequence_mask, rigid=rigid)
        act = self.attention_layer_norm(act)

        input_act = act
        act = jax.nn.relu(self.transition(act))
        act = jax.nn.relu(self.transition_1(act))
        act = self.transition_2(act)
        act += input_act
        act = self.transition_layer_norm(act)

        if update_rigid:
            rigid = rigid @ self.quat_rigid(act)

        sc = self.rigid_sidechain(rigid.scale_translation(self.position_scale), [act, initial_act], aatype)
        outputs = {"rigid": rigid, "sc": sc}

        rotation = jax.tree.map(jax.lax.stop_gradient, rigid.rotation)
        rigid = geometry.Rigid3Array(rotation, rigid.translation)
        return {"act": act, "rigid": rigid}, outputs


def generate_monomer_rigids(
    module: "StructureModule",
    representations: Mapping[str, Array],
    batch: Mapping[str, Array],
    *,
    unroll: bool = False,
) -> dict[str, Any]:
    sequence_mask = batch["seq_mask"][:, None]
    act = module.single_layer_norm(representations["single"])
    initial_act = act
    act = module.initial_projection(act)

    rigid = geometry.Rigid3Array.identity(sequence_mask.shape[:-1])
    assert len(batch["seq_mask"].shape) == 1

    act_2d = module.pair_layer_norm(representations["pair"])

    def step(
        carry: tuple[Array, geometry.Rigid3Array], _: None
    ) -> tuple[tuple[Array, geometry.Rigid3Array], dict[str, Any]]:
        act, rigid = carry
        activations, output = module.fold_iteration(
            {"act": act, "rigid": rigid},
            initial_act=initial_act,
            static_feat_2d=act_2d,
            aatype=batch["aatype"],
            sequence_mask=sequence_mask,
            update_rigid=True,
        )
        return (activations["act"], activations["rigid"]), output

    if unroll:
        outputs = []
        carry = (act, rigid)
        for _ in range(module.num_layer):
            carry, out = step(carry, None)
            outputs.append(out)
        output = jax.tree.map(lambda *x: jnp.stack(x), *outputs)
        act = carry[0]
    else:
        (act, _), output = jax.lax.scan(step, (act, rigid), None, length=module.num_layer)
    output["act"] = act
    return output


class StructureModule(eqx.Module):
    single_layer_norm: LayerNorm
    initial_projection: Linear
    fold_iteration: FoldIteration
    pair_layer_norm: LayerNorm
    num_layer: int = eqx.field(static=True)
    position_scale: float = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        seq_channel: int,
        pair_channel: int,
        *,
        zero_init: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        k_proj, k_fold = jax.random.split(key)
        self.single_layer_norm = LayerNorm(seq_channel)
        self.initial_projection = Linear(seq_channel, config.num_channel, key=k_proj)
        self.fold_iteration = FoldIteration(config, seq_channel, pair_channel, zero_init=zero_init, key=k_fold)
        self.pair_layer_norm = LayerNorm(pair_channel)
        self.num_layer = config.num_layer
        self.position_scale = config.position_scale

    def __call__(
        self,
        representations: Mapping[str, Array],
        batch: Mapping[str, Array],
        *,
        unroll: bool = False,
    ) -> dict[str, Any]:
        output = generate_monomer_rigids(self, representations, batch, unroll=unroll)

        ret: dict[str, Any] = {}
        ret["traj"] = output["rigid"].scale_translation(self.position_scale).to_array()
        sc = output["sc"]
        ret["sidechains"] = {
            "angles_sin_cos": sc["angles_sin_cos"],
            "unnormalized_angles_sin_cos": sc["unnormalized_angles_sin_cos"],
            "atom_pos": sc["atom_pos"].to_array(),
            "frames": sc["frames"].to_array(),
        }

        aatype = batch["aatype"]
        seq_mask = batch["seq_mask"]

        atom14_pred_mask = all_atom_multimer.get_atom14_mask(aatype) * seq_mask[:, None]
        atom14_pred_positions = ret["sidechains"]["atom_pos"][-1]
        ret["final_atom14_positions"] = atom14_pred_positions
        ret["final_atom14_mask"] = atom14_pred_mask

        atom37_mask = all_atom_multimer.get_atom37_mask(aatype) * seq_mask[:, None]
        atom37_pred_positions = all_atom_multimer.atom14_to_atom37(atom14_pred_positions, aatype)
        atom37_pred_positions *= atom37_mask[:, :, None]
        ret["final_atom_positions"] = atom37_pred_positions
        ret["final_atom_mask"] = atom37_mask
        ret["final_rigids"] = ret["traj"][-1]

        ret["act"] = output["act"]
        return ret
