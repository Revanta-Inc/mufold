import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.genie3.config import Genie3Config
from mufold.models.genie3.frames import T, frenet_frames, masked_pair, rot_to_quat
from mufold.models.genie3.nn import RelposEmbedder, linear, sinusoidal_encoding
from mufold.nn.linear import Linear

__all__ = [
    "V1PairFeatureNet",
    "V1SingleFeatureNet",
    "conditional_structure_frames",
    "noisy_structure_frames",
]

type Feats = dict[str, Array]


def noisy_structure_frames(feats: Feats, xl: Float[Array, "n 3"]) -> T:
    return frenet_frames(
        token_mask=feats["token_mask"],
        trans_mask=feats["token_mask"],
        rot_mask=feats["token_mask"],
        trans_atom_positions=xl,
        rot_catom_positions=xl[feats["token_frame_cindex_adj"]],
        rot_latom_positions=xl[feats["token_frame_lindex_adj"]],
        rot_ratom_positions=xl[feats["token_frame_rindex_adj"]],
    )


def conditional_structure_frames(feats: Feats) -> T:
    cond_xl = feats["gt_atom_positions"] * feats["cond_struct_mask"][..., None]
    return frenet_frames(
        token_mask=feats["token_mask"],
        trans_mask=feats["cond_struct_mask"],
        rot_mask=feats["cond_struct_frame_mask"],
        trans_atom_positions=cond_xl,
        rot_catom_positions=cond_xl,
        rot_latom_positions=cond_xl[feats["token_frame_lindex"]],
        rot_ratom_positions=cond_xl[feats["token_frame_rindex"]],
    )


class V1SingleFeatureNet(eqx.Module):
    """Sinusoidal indices, timestep, restype and nine masks -> one projection."""

    linear: Linear
    n_timestep: int = eqx.field(static=True)
    c_pos_emb: int = eqx.field(static=True)
    c_chain_emb: int = eqx.field(static=True)
    c_timestep_emb: int = eqx.field(static=True)
    max_n_res: int = eqx.field(static=True)
    max_n_chain: int = eqx.field(static=True)

    def __init__(self, cfg: Genie3Config, *, key: PRNGKeyArray) -> None:
        self.linear = linear(cfg.c_s_input, cfg.c_s, key, bias=False)
        self.n_timestep = cfg.n_timestep
        self.c_pos_emb = cfg.c_pos_emb
        self.c_chain_emb = cfg.c_chain_emb
        self.c_timestep_emb = cfg.c_timestep_emb
        self.max_n_res = cfg.max_n_res
        self.max_n_chain = cfg.max_n_chain

    def __call__(self, feats: Feats, t: Float[Array, ""]) -> Float[Array, "n c_s"]:
        n = feats["token_mask"].shape[0]
        # Floor the broadcast timestep before encoding.
        timestep = (jnp.full((n,), t) * self.n_timestep).astype(jnp.int32)
        restype = feats["gt_restype"] * feats["cond_seq_mask"][..., None]
        parts = [
            sinusoidal_encoding(feats["token_index"], self.max_n_res, self.c_pos_emb),
            sinusoidal_encoding(feats["residue_index"], self.max_n_res, self.c_pos_emb),
            sinusoidal_encoding(feats["asym_id"], self.max_n_chain, self.c_chain_emb),
            sinusoidal_encoding(timestep, self.n_timestep, self.c_timestep_emb),
            restype,
            feats["atom_type"],
            feats["atom_symbol"],
            feats["is_atomized"][..., None],
            feats["token_mask"][..., None],
            feats["token_struct_mask"][..., None],
            feats["token_struct_frame_mask"][..., None],
            (feats["cond_group"] > 0).astype(jnp.float32)[..., None],
            feats["cond_seq_mask"][..., None],
            feats["cond_struct_mask"][..., None],
            feats["cond_struct_frame_mask"][..., None],
            feats["cond_interface_mask"][..., None],
        ]
        x = jnp.concatenate([p.astype(jnp.float32) for p in parts], axis=-1)
        return self.linear(x) * feats["token_mask"][..., None]


class V1PairFeatureNet(eqx.Module):
    linear_zi: Linear
    linear_zj: Linear
    relpos_embedder: RelposEmbedder
    linear_template: Linear
    linear_cond_template: Linear
    # Keep fixed distance bins out of the parameter tree.
    template_bin_spec: tuple[float, float, int] = eqx.field(static=True)
    cond_template_bin_spec: tuple[float, float, int] = eqx.field(static=True)

    def __init__(self, cfg: Genie3Config, *, key: PRNGKeyArray) -> None:
        keys = jax.random.split(key, 4)
        self.linear_zi = linear(cfg.c_s, cfg.c_z, keys[0], bias=False)
        self.linear_zj = linear(cfg.c_s, cfg.c_z, keys[1], bias=False)
        self.relpos_embedder = RelposEmbedder(cfg.c_z, cfg.max_relative_index, cfg.max_relative_chain, key=keys[2])
        # 8 = 4 quaternion + 4 pair masks; the conditional variant has 6.
        self.linear_template = linear(cfg.template_dist_no_bins + 8, cfg.c_z, keys[3], bias=False)
        self.linear_cond_template = linear(
            cfg.cond_template_dist_no_bins + 6, cfg.c_z, jax.random.fold_in(keys[3], 1), bias=False
        )
        self.template_bin_spec = (
            cfg.template_dist_bin_min,
            cfg.template_dist_bin_max,
            cfg.template_dist_no_bins,
        )
        self.cond_template_bin_spec = (
            cfg.cond_template_dist_bin_min,
            cfg.cond_template_dist_bin_max,
            cfg.cond_template_dist_no_bins,
        )

    @staticmethod
    def _encode_positions(coords: Float[Array, "n 3"], spec: tuple[float, float, int]) -> Float[Array, "n n b"]:
        bins = jnp.linspace(*spec)
        d = jnp.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        return jax.nn.one_hot(jnp.argmin(jnp.abs(d[..., None] - bins), axis=-1), spec[2])

    @staticmethod
    def _encode_orientations(rots: Float[Array, "n 3 3"]) -> Float[Array, "n n 4"]:
        """`rot_to_quat(R_j^T R_i)` at `[i, j]` -- note the order."""
        return rot_to_quat(jnp.einsum("jab,iac->ijbc", rots, rots))

    @staticmethod
    def _cond_group_pair_mask(feats: Feats) -> Float[Array, "n n"]:
        member = feats["cond_struct_mask"]
        same = feats["cond_group"][:, None] == feats["cond_group"][None, :]
        return same * member[:, None] * member[None, :]

    def __call__(self, feats: Feats, fi: T, si: Float[Array, "n c_s"]) -> Float[Array, "n n c_z"]:
        zij = self.linear_zi(si)[:, None, :] + self.linear_zj(si)[None, :, :]
        zij = zij + self.relpos_embedder(
            feats["asym_id"],
            feats["sym_id"],
            feats["entity_id"],
            feats["token_index"],
            feats["residue_index"],
        )

        def pair(name: str) -> Float[Array, "n n"]:
            return masked_pair(feats[name])

        token_pair_mask = pair("token_mask")
        struct_pair_mask = pair("token_struct_mask")
        struct_frame_pair_mask = pair("token_struct_frame_mask")
        cond_group_pair_mask = self._cond_group_pair_mask(feats)
        cond_group_frame_pair_mask = pair("cond_struct_frame_mask") * cond_group_pair_mask

        template = jnp.concatenate(
            [
                self._encode_positions(fi.trans, self.template_bin_spec),
                self._encode_orientations(fi.rots) * struct_frame_pair_mask[..., None],
                struct_pair_mask[..., None],
                struct_frame_pair_mask[..., None],
                cond_group_pair_mask[..., None],
                cond_group_frame_pair_mask[..., None],
            ],
            axis=-1,
        )
        zij = zij + self.linear_template(template) * struct_pair_mask[..., None]

        cond_fi = conditional_structure_frames(feats)
        cond_template = jnp.concatenate(
            [
                self._encode_positions(cond_fi.trans, self.cond_template_bin_spec),
                self._encode_orientations(cond_fi.rots) * cond_group_frame_pair_mask[..., None],
                cond_group_pair_mask[..., None],
                cond_group_frame_pair_mask[..., None],
            ],
            axis=-1,
        )
        zij = zij + self.linear_cond_template(cond_template) * cond_group_pair_mask[..., None]
        return zij * token_pair_mask[..., None]
