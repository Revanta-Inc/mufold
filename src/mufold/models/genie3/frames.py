import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

__all__ = [
    "T",
    "frenet_frames",
    "frenet_rotations",
    "masked_pair",
    "quat_to_rot",
    "rot_to_quat",
]


class T(eqx.Module):
    rots: Float[Array, "... 3 3"]
    trans: Float[Array, "... 3"]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.rots.shape[:-2]

    def __getitem__(self, index: object) -> "T":
        """Index the batch axes, leaving the 3x3 / 3 axes alone."""
        if not isinstance(index, tuple):
            index = (index,)
        return T(
            rots=self.rots[(*index, slice(None), slice(None))],
            trans=self.trans[(*index, slice(None))],
        )

    def compose(self, other: "T") -> "T":
        return T(
            rots=self.rots @ other.rots,
            trans=jnp.einsum("...ij,...j->...i", self.rots, other.trans) + self.trans,
        )

    def apply(self, pts: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
        return jnp.einsum("...ij,...j->...i", self.rots, pts) + self.trans

    def invert_apply(self, pts: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
        return jnp.einsum("...ji,...j->...i", self.rots, pts - self.trans)

    def invert(self) -> "T":
        inv = jnp.swapaxes(self.rots, -1, -2)
        return T(rots=inv, trans=-jnp.einsum("...ij,...j->...i", inv, self.trans))

    def scale_translation(self, factor: float) -> "T":
        return T(rots=self.rots, trans=self.trans * factor)


def _normalize(v: Float[Array, "... 3"], eps: float = 1e-12) -> Float[Array, "... 3"]:
    return v / jnp.clip(jnp.linalg.norm(v, axis=-1, keepdims=True), min=eps)


def frenet_rotations(
    catom: Float[Array, "... 3"],
    latom: Float[Array, "... 3"],
    ratom: Float[Array, "... 3"],
) -> Float[Array, "... 3 3"]:
    """Frames from a center atom and its two neighbors, as columns `[T, B, N]`."""
    cl = catom - latom
    cr = catom - ratom
    tangent = _normalize(cl)
    binormal = _normalize(jnp.cross(cl, cr))
    normal = _normalize(jnp.cross(tangent, binormal))
    return jnp.stack([tangent, binormal, normal], axis=-1)


def frenet_frames(
    token_mask: Float[Array, " n"],
    trans_mask: Float[Array, " n"],
    rot_mask: Float[Array, " n"],
    trans_atom_positions: Float[Array, "n 3"],
    rot_catom_positions: Float[Array, "n 3"],
    rot_latom_positions: Float[Array, "n 3"],
    rot_ratom_positions: Float[Array, "n 3"],
) -> T:
    del token_mask
    rots = frenet_rotations(rot_catom_positions, rot_latom_positions, rot_ratom_positions)
    return T(
        rots=rots * rot_mask[..., None, None],
        trans=trans_atom_positions * trans_mask[..., None],
    )


def _qtr_mat() -> Float[Array, "4 4 3 3"]:
    keys = [
        "aa",
        "ab",
        "ac",
        "ad",
        "ba",
        "bb",
        "bc",
        "bd",
        "ca",
        "cb",
        "cc",
        "cd",
        "da",
        "db",
        "dc",
        "dd",
    ]
    index = {k: i for i, k in enumerate(keys)}
    entries = {
        (0, 0): [("aa", 1), ("bb", 1), ("cc", -1), ("dd", -1)],
        (0, 1): [("bc", 2), ("ad", -2)],
        (0, 2): [("bd", 2), ("ac", 2)],
        (1, 0): [("bc", 2), ("ad", 2)],
        (1, 1): [("aa", 1), ("bb", -1), ("cc", 1), ("dd", -1)],
        (1, 2): [("cd", 2), ("ab", -2)],
        (2, 0): [("bd", 2), ("ac", -2)],
        (2, 1): [("cd", 2), ("ab", 2)],
        (2, 2): [("aa", 1), ("bb", -1), ("cc", -1), ("dd", 1)],
    }
    # numpy, not jnp: this runs at import, and a jnp scatter per entry would
    # initialize the backend and compile ~36 kernels before any model exists.
    mat = np.zeros((4, 4, 3, 3))
    for (i, j), pairs in entries.items():
        for key, value in pairs:
            ind = index[key]
            mat[ind // 4, ind % 4, i, j] = value
    return jnp.asarray(mat)


_QTR_MAT = _qtr_mat()


def quat_to_rot(quat: Float[Array, "... 4"]) -> Float[Array, "... 3 3"]:
    outer = quat[..., :, None] * quat[..., None, :]
    return jnp.einsum("...ij,ijkl->...kl", outer, _QTR_MAT.astype(quat.dtype))


def rot_to_quat(rot: Float[Array, "... 3 3"]) -> Float[Array, "... 4"]:
    """The quaternion component with the largest absolute value is nonnegative."""
    r00, r01, r02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    r10, r11, r12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    r20, r21, r22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]

    # Each candidate is the true quaternion scaled by 4x its own leading
    # component, so all four are parallel to it and differ only in conditioning.
    candidates = jnp.stack(
        [
            jnp.stack([1 + r00 + r11 + r22, r21 - r12, r02 - r20, r10 - r01], axis=-1),
            jnp.stack([r21 - r12, 1 + r00 - r11 - r22, r01 + r10, r02 + r20], axis=-1),
            jnp.stack([r02 - r20, r01 + r10, 1 - r00 + r11 - r22, r12 + r21], axis=-1),
            jnp.stack([r10 - r01, r02 + r20, r12 + r21, 1 - r00 - r11 + r22], axis=-1),
        ],
        axis=-2,
    )
    leading = jnp.stack(
        [
            1 + r00 + r11 + r22,
            1 + r00 - r11 - r22,
            1 - r00 + r11 - r22,
            1 - r00 - r11 + r22,
        ],
        axis=-1,
    )
    best = jnp.argmax(leading, axis=-1)[..., None, None]
    quat = jnp.take_along_axis(candidates, best, axis=-2)[..., 0, :]
    quat = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
    return canonical_sign(quat)


def canonical_sign(quat: Float[Array, "... 4"]) -> Float[Array, "... 4"]:
    idx = jnp.argmax(jnp.abs(quat), axis=-1, keepdims=True)
    lead = jnp.take_along_axis(quat, idx, axis=-1)
    return quat * jnp.where(lead < 0, -1.0, 1.0)


def masked_pair(mask: Float[Array, "... n"]) -> Float[Array, "... n n"]:
    return mask[..., :, None] * mask[..., None, :]


def is_rotation(rots: Float[Array, "... 3 3"], atol: float = 1e-5) -> Bool[Array, "..."]:
    eye = jnp.eye(3, dtype=rots.dtype)
    orth = jnp.all(jnp.abs(jnp.swapaxes(rots, -1, -2) @ rots - eye) < atol, axis=(-1, -2))
    return orth & (jnp.abs(jnp.linalg.det(rots) - 1.0) < atol)
