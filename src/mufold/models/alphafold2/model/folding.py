from collections.abc import Mapping, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from mufold.models.alphafold2.config import Config
from mufold.models.alphafold2.model import all_atom, r3
from mufold.models.alphafold2.model.quat_affine import QuatAffine
from mufold.models.alphafold2.nn import LayerNorm, Linear

__all__ = [
    "FoldIteration",
    "InvariantPointAttention",
    "MultiRigidSidechain",
    "StructureModule",
    "generate_new_affine",
    "l2_normalize",
]


def _squared_difference(x: Array, y: Array) -> Array:
    return jnp.square(x - y)


class InvariantPointAttention(eqx.Module):
    q_scalar: Linear
    kv_scalar: Linear
    q_point_local: Linear
    kv_point_local: Linear
    trainable_point_weights: Float[Array, " h"]
    attention_2d: Linear
    output_projection: Linear
    num_head: int = eqx.field(static=True)
    num_scalar_qk: int = eqx.field(static=True)
    num_scalar_v: int = eqx.field(static=True)
    num_point_qk: int = eqx.field(static=True)
    num_point_v: int = eqx.field(static=True)
    dist_epsilon: float = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        single_channel: int,
        pair_channel: int,
        *,
        key: PRNGKeyArray,
        zero_init: bool = True,
        dist_epsilon: float = 1e-8,
    ) -> None:
        h = config.num_head
        sqk, sv = config.num_scalar_qk, config.num_scalar_v
        pqk, pv = config.num_point_qk, config.num_point_v
        assert sqk > 0
        assert pqk > 0
        assert pv > 0
        keys = jax.random.split(key, 6)
        self.q_scalar = Linear(single_channel, h * sqk, key=keys[0])
        self.kv_scalar = Linear(single_channel, h * (sv + sqk), key=keys[1])
        self.q_point_local = Linear(single_channel, h * 3 * pqk, key=keys[2])
        self.kv_point_local = Linear(single_channel, h * 3 * (pqk + pv), key=keys[3])
        # softplus^{-1}(1)
        self.trainable_point_weights = jnp.full((h,), np.log(np.exp(1.0) - 1.0), jnp.float32)
        self.attention_2d = Linear(pair_channel, h, key=keys[4])
        num_final = h * (sv + 4 * pv + pair_channel)
        final_init = "zeros" if zero_init else "linear"
        self.output_projection = Linear(num_final, config.num_channel, key=keys[5], initializer=final_init)
        self.num_head, self.num_scalar_qk, self.num_scalar_v = h, sqk, sv
        self.num_point_qk, self.num_point_v = pqk, pv
        self.dist_epsilon = dist_epsilon

    def __call__(
        self,
        inputs_1d: Float[Array, "n c"],
        inputs_2d: Float[Array, "n n c_z"],
        mask: Float[Array, "n 1"],
        affine: QuatAffine,
    ) -> Float[Array, "n c_out"]:
        num_residues, _ = inputs_1d.shape
        num_head = self.num_head
        num_scalar_qk, num_scalar_v = self.num_scalar_qk, self.num_scalar_v
        num_point_qk, num_point_v = self.num_point_qk, self.num_point_v

        # Scalar queries, keys and values, [n, h, c].
        q_scalar = jnp.reshape(self.q_scalar(inputs_1d), [num_residues, num_head, num_scalar_qk])
        kv_scalar = jnp.reshape(self.kv_scalar(inputs_1d), [num_residues, num_head, num_scalar_v + num_scalar_qk])
        k_scalar, v_scalar = jnp.split(kv_scalar, [num_scalar_qk], axis=-1)

        # Query points: local frame -> global frame, [n, h, p] per component.
        q_point_local = jnp.split(self.q_point_local(inputs_1d), 3, axis=-1)
        q_point_global = affine.apply_to_point(q_point_local, extra_dims=1)
        q_point = [jnp.reshape(x, [num_residues, num_head, num_point_qk]) for x in q_point_global]

        # Key and value points, likewise.
        kv_point_local = jnp.split(self.kv_point_local(inputs_1d), 3, axis=-1)
        kv_point_global = affine.apply_to_point(kv_point_local, extra_dims=1)
        kv_point_global = [
            jnp.reshape(x, [num_residues, num_head, num_point_qk + num_point_v]) for x in kv_point_global
        ]
        k_point, v_point = list(zip(*[jnp.split(x, [num_point_qk], axis=-1) for x in kv_point_global], strict=True))

        # Weights that give the scalar, point and pair terms equal variance,
        # assuming unit-variance queries and keys: a scalar pair contributes
        # variance 1, a point pair 9/2.
        scalar_variance = max(num_scalar_qk, 1) * 1.0
        point_variance = max(num_point_qk, 1) * 9.0 / 2
        num_logit_terms = 3
        scalar_weights = np.sqrt(1.0 / (num_logit_terms * scalar_variance))
        point_weights = np.sqrt(1.0 / (num_logit_terms * point_variance))
        attention_2d_weights = np.sqrt(1.0 / num_logit_terms)

        # Trainable per-head weights for the points.
        trainable_point_weights = jax.nn.softplus(self.trainable_point_weights)
        point_weights *= jnp.expand_dims(trainable_point_weights, axis=1)

        v_point = [jnp.swapaxes(x, -2, -3) for x in v_point]
        q_point = [jnp.swapaxes(x, -2, -3) for x in q_point]
        k_point = [jnp.swapaxes(x, -2, -3) for x in k_point]

        def point_logits_slab(q_slabs: list[Array]) -> Array:
            d2 = [
                _squared_difference(qx[:, :, None, :], kx[:, None, :, :])
                for qx, kx in zip(q_slabs, k_point, strict=True)
            ]
            return -0.5 * jnp.sum(point_weights[:, None, None, :] * (d2[0] + d2[1] + d2[2]), axis=-1)

        per_q = num_head * num_residues * num_point_qk * 3 * 4
        raw_q = max(1, (64 << 20) // max(1, per_q))
        q_chunk = min(num_residues, 1 << (raw_q.bit_length() - 1))
        if num_residues <= q_chunk:
            attn_qk_point = point_logits_slab(q_point)
        else:
            full_q = (num_residues // q_chunk) * q_chunk
            starts_q = jnp.arange(0, full_q, q_chunk, dtype=jnp.int32)
            body_q = jax.checkpoint(
                lambda i0: point_logits_slab([jax.lax.dynamic_slice_in_dim(qx, i0, q_chunk, axis=1) for qx in q_point]),
                prevent_cse=False,
            )
            attn_qk_point = jnp.moveaxis(jax.lax.map(body_q, starts_q), 0, 1).reshape(num_head, full_q, num_residues)
            if full_q != num_residues:
                tail_q = point_logits_slab([qx[:, full_q:, :] for qx in q_point])
                attn_qk_point = jnp.concatenate((attn_qk_point, tail_q), axis=1)

        v = jnp.swapaxes(v_scalar, -2, -3)
        q = jnp.swapaxes(scalar_weights * q_scalar, -2, -3)
        k = jnp.swapaxes(k_scalar, -2, -3)
        attn_qk_scalar = jnp.matmul(q, jnp.swapaxes(k, -2, -1))
        attn_logits = attn_qk_scalar + attn_qk_point

        attention_2d = jnp.transpose(self.attention_2d(inputs_2d), [2, 0, 1])
        attention_2d = attention_2d_weights * attention_2d
        attn_logits += attention_2d

        mask_2d = mask * jnp.swapaxes(mask, -1, -2)
        attn_logits -= 1e5 * (1.0 - mask_2d)

        # [h, n_query, n_target]
        attn = jax.nn.softmax(attn_logits)

        # [h, n_query, v]
        result_scalar = jnp.matmul(attn, v)

        # Point value average: exact multiply-and-sum, row-chunked along q when [h, n, n, p] > 64 MiB.
        def point_val_slab(attn_slab: Array) -> list[Array]:
            return [jnp.sum(attn_slab[:, :, :, None] * vx[:, None, :, :], axis=-2) for vx in v_point]

        per_qv = num_head * num_residues * num_point_v * 3 * 4
        raw_qv = max(1, (64 << 20) // max(1, per_qv))
        qv_chunk = min(num_residues, 1 << (raw_qv.bit_length() - 1))
        if num_residues <= qv_chunk:
            result_point_global = point_val_slab(attn)
        else:
            full_qv = (num_residues // qv_chunk) * qv_chunk
            starts_qv = jnp.arange(0, full_qv, qv_chunk, dtype=jnp.int32)
            body_qv = jax.checkpoint(
                lambda i0: point_val_slab(jax.lax.dynamic_slice_in_dim(attn, i0, qv_chunk, axis=1)),
                prevent_cse=False,
            )
            slabs_qv = jax.lax.map(body_qv, starts_qv)
            result_point_global = [jnp.moveaxis(s, 0, 1).reshape(num_head, full_qv, num_point_v) for s in slabs_qv]
            if full_qv != num_residues:
                tail_qv = point_val_slab(attn[:, full_qv:, :])
                result_point_global = [
                    jnp.concatenate((r, t), axis=1) for r, t in zip(result_point_global, tail_qv, strict=True)
                ]

        # [n_query, h, v]
        result_scalar = jnp.swapaxes(result_scalar, -2, -3)
        result_point_global = [jnp.swapaxes(x, -2, -3) for x in result_point_global]

        output_features = [jnp.reshape(result_scalar, [num_residues, num_head * num_scalar_v])]

        result_point_global = [jnp.reshape(r, [num_residues, num_head * num_point_v]) for r in result_point_global]
        result_point_local = affine.invert_point(result_point_global, extra_dims=1)
        output_features.extend(result_point_local)
        output_features.append(
            jnp.sqrt(
                self.dist_epsilon
                + jnp.square(result_point_local[0])
                + jnp.square(result_point_local[1])
                + jnp.square(result_point_local[2])
            )
        )

        # The pair representation averaged under each head's attention.
        result_attention_over_2d = jnp.einsum("hij, ijc->ihc", attn, inputs_2d)
        num_out = num_head * result_attention_over_2d.shape[-1]
        output_features.append(jnp.reshape(result_attention_over_2d, [num_residues, num_out]))

        final_act = jnp.concatenate(output_features, axis=-1)
        return self.output_projection(final_act)


def l2_normalize(x: Array, axis: int = -1, epsilon: float = 1e-12) -> Array:
    return x / jnp.sqrt(jnp.maximum(jnp.sum(x**2, axis=axis, keepdims=True), epsilon))


class MultiRigidSidechain(eqx.Module):
    input_projection: Linear
    input_projection_1: Linear
    resblock1: Linear
    resblock2: Linear
    resblock1_1: Linear
    resblock2_1: Linear
    unnormalized_angles: Linear

    def __init__(self, config: Config, in_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        assert config.num_residual_block == 2, "the checkpoint layout has two residual blocks"
        c = config.num_channel
        final_init = "zeros" if zero_init else "linear"
        keys = jax.random.split(key, 7)
        self.input_projection = Linear(in_channel, c, key=keys[0])
        self.input_projection_1 = Linear(in_channel, c, key=keys[1])
        self.resblock1 = Linear(c, c, key=keys[2], initializer="relu")
        self.resblock2 = Linear(c, c, key=keys[3], initializer=final_init)
        self.resblock1_1 = Linear(c, c, key=keys[4], initializer="relu")
        self.resblock2_1 = Linear(c, c, key=keys[5], initializer=final_init)
        self.unnormalized_angles = Linear(c, 14, key=keys[6])

    def __call__(
        self,
        affine: QuatAffine,
        representations_list: Sequence[Float[Array, "n c"]],
        aatype: Int[Array, " n"],
    ) -> dict[str, Any]:
        first, second = representations_list
        # Sum of the projections: a Linear of the concatenation.
        act = self.input_projection(jax.nn.relu(first)) + self.input_projection_1(jax.nn.relu(second))

        for resblock1, resblock2 in (
            (self.resblock1, self.resblock2),
            (self.resblock1_1, self.resblock2_1),
        ):
            old_act = act
            act = resblock1(jax.nn.relu(act))
            act = resblock2(jax.nn.relu(act))
            act += old_act

        # Torsion angles, [n, 7, 2].
        num_res = act.shape[0]
        unnormalized_angles = self.unnormalized_angles(jax.nn.relu(act))
        unnormalized_angles = jnp.reshape(unnormalized_angles, [num_res, 7, 2])
        angles = l2_normalize(unnormalized_angles, axis=-1)

        # Suppl. Alg. 24 "computeAllAtomCoordinates".
        backb_to_global = r3.rigids_from_quataffine(affine)
        all_frames_to_global = all_atom.torsion_angles_to_frames(aatype, backb_to_global, angles)
        pred_positions = all_atom.frames_and_literature_positions_to_atom14_pos(aatype, all_frames_to_global)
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
    affine_update: Linear
    rigid_sidechain: MultiRigidSidechain
    position_scale: float = eqx.field(static=True)

    def __init__(self, config: Config, pair_channel: int, *, key: PRNGKeyArray, zero_init: bool = True) -> None:
        assert config.num_layer_in_transition == 3, "the checkpoint layout has three layers"
        c = config.num_channel
        final_init = "zeros" if zero_init else "linear"
        keys = jax.random.split(key, 6)
        self.invariant_point_attention = InvariantPointAttention(
            config, c, pair_channel, key=keys[0], zero_init=zero_init
        )
        self.attention_layer_norm = LayerNorm(c)
        self.transition = Linear(c, c, key=keys[1], initializer="relu")
        self.transition_1 = Linear(c, c, key=keys[2], initializer="relu")
        self.transition_2 = Linear(c, c, key=keys[3], initializer=final_init)
        self.transition_layer_norm = LayerNorm(c)
        self.affine_update = Linear(c, 6, key=keys[4], initializer=final_init)
        self.rigid_sidechain = MultiRigidSidechain(config.sidechain, c, key=keys[5], zero_init=zero_init)
        self.position_scale = config.position_scale

    def __call__(
        self,
        activations: Mapping[str, Array],
        sequence_mask: Float[Array, "n 1"],
        initial_act: Float[Array, "n c"],
        static_feat_2d: Float[Array, "n n c_z"],
        aatype: Int[Array, " n"],
    ) -> tuple[dict[str, Array], dict[str, Any]]:
        affine = QuatAffine.from_tensor(activations["affine"])

        act = activations["act"]
        act += self.invariant_point_attention(
            inputs_1d=act, inputs_2d=static_feat_2d, mask=sequence_mask, affine=affine
        )
        act = self.attention_layer_norm(act)

        # Transition.
        input_act = act
        act = jax.nn.relu(self.transition(act))
        act = jax.nn.relu(self.transition_1(act))
        act = self.transition_2(act)
        act += input_act
        act = self.transition_layer_norm(act)

        # Backbone update (Suppl. Alg. 23).
        affine = affine.pre_compose(self.affine_update(act))

        sc = self.rigid_sidechain(affine.scale_translation(self.position_scale), [act, initial_act], aatype)
        outputs = {"affine": affine.to_tensor(), "sc": sc}

        affine = affine.apply_rotation_tensor_fn(jax.lax.stop_gradient)
        return {"act": act, "affine": affine.to_tensor()}, outputs


def generate_new_affine(sequence_mask: Float[Array, "n 1"]) -> QuatAffine:
    """Identity frames at the origin, one per residue."""
    num_residues, _ = sequence_mask.shape
    quaternion = jnp.tile(jnp.reshape(jnp.asarray([1.0, 0.0, 0.0, 0.0]), [1, 4]), [num_residues, 1])
    translation = jnp.zeros([num_residues, 3])
    return QuatAffine(quaternion, translation, unstack_inputs=True)


class StructureModule(eqx.Module):
    single_layer_norm: LayerNorm
    initial_projection: Linear
    pair_layer_norm: LayerNorm
    fold_iteration: FoldIteration
    num_layer: int = eqx.field(static=True)
    position_scale: float = eqx.field(static=True)

    def __init__(
        self,
        config: Config,
        single_channel: int,
        pair_channel: int,
        *,
        key: PRNGKeyArray,
        zero_init: bool = True,
    ) -> None:
        k_proj, k_fold = jax.random.split(key)
        self.single_layer_norm = LayerNorm(single_channel)
        self.initial_projection = Linear(single_channel, config.num_channel, key=k_proj)
        self.pair_layer_norm = LayerNorm(pair_channel)
        self.fold_iteration = FoldIteration(config, pair_channel, key=k_fold, zero_init=zero_init)
        self.num_layer = config.num_layer
        self.position_scale = config.position_scale

    def __call__(self, representations: Mapping[str, Array], batch: Mapping[str, Array]) -> dict[str, Any]:
        assert len(batch["seq_mask"].shape) == 1
        sequence_mask = batch["seq_mask"][:, None]
        aatype = batch["aatype"]

        act = self.single_layer_norm(representations["single"])
        initial_act = act
        act = self.initial_projection(act)
        affine = generate_new_affine(sequence_mask)
        act_2d = self.pair_layer_norm(representations["pair"])

        def fold(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], dict[str, Any]]:
            activations, output = self.fold_iteration(
                {"act": carry[0], "affine": carry[1]},
                sequence_mask=sequence_mask,
                initial_act=initial_act,
                static_feat_2d=act_2d,
                aatype=aatype,
            )
            return (activations["act"], activations["affine"]), output

        (act, _), output = jax.lax.scan(fold, (act, affine.to_tensor()), None, length=self.num_layer)

        traj = output["affine"] * jnp.array([1.0] * 4 + [self.position_scale] * 3)
        atom14_pred_positions = r3.vecs_to_tensor(output["sc"]["atom_pos"])[-1]
        atom37_pred_positions = all_atom.atom14_to_atom37(atom14_pred_positions, batch)
        atom37_pred_positions *= batch["atom37_atom_exists"][:, :, None]
        return {
            "representations": {"structure_module": act},
            "traj": traj,
            "sidechains": output["sc"],
            "final_atom14_positions": atom14_pred_positions,
            "final_atom14_mask": batch["atom14_atom_exists"],
            "final_atom_positions": atom37_pred_positions,
            "final_atom_mask": batch["atom37_atom_exists"],
            "final_affines": traj[-1],
        }
