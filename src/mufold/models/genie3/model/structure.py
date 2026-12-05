import equinox as eqx
import jax
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.models.genie3.frames import T
from mufold.models.genie3.loops import run_blocks
from mufold.models.genie3.nn import BackboneUpdate, InvariantPointAttention, StructureTransition
from mufold.nn.norm import LayerNorm

__all__ = ["StructureLayer", "StructureNet"]


class StructureLayer(eqx.Module):
    """IPA -> norm -> transition -> compose a rigid update onto the frames."""

    ipa: InvariantPointAttention
    ipa_layer_norm: LayerNorm
    transition: StructureTransition
    bb_update: BackboneUpdate

    def __init__(
        self,
        c_s: int,
        c_z: int,
        c_hidden: int,
        n_head: int,
        n_qk_point: int,
        n_v_point: int,
        n_structure_transition_layer: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.ipa = InvariantPointAttention(c_s, c_z, c_hidden, n_head, n_qk_point, n_v_point, key=k1)
        self.ipa_layer_norm = LayerNorm(c_s)
        self.transition = StructureTransition(c_s, n_structure_transition_layer, key=k2)
        self.bb_update = BackboneUpdate(c_s, key=k3)

    def __call__(
        self,
        si: Float[Array, "n c_s"],
        zij: Float[Array, "n n c_z"],
        fi: T,
        mask: Float[Array, " n"],
    ) -> tuple[Float[Array, "n c_s"], T]:
        si = si + self.ipa(si, zij, fi, mask)
        si = self.ipa_layer_norm(si)
        si = self.transition(si)
        # Frame updates retain gradients across every layer.
        return si, fi.compose(self.bb_update(si))


class StructureNet(eqx.Module):
    net: list[StructureLayer]
    n_structure_block: int = eqx.field(static=True)

    def __init__(
        self,
        c_s: int,
        c_z: int,
        n_structure_layer: int,
        n_structure_block: int,
        c_hidden_ipa: int,
        n_head_ipa: int,
        n_qk_point: int,
        n_v_point: int,
        n_structure_transition_layer: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, max(n_structure_layer, 1))
        self.net = [
            StructureLayer(
                c_s,
                c_z,
                c_hidden_ipa,
                n_head_ipa,
                n_qk_point,
                n_v_point,
                n_structure_transition_layer,
                key=k,
            )
            for k in keys[:n_structure_layer]
        ]
        self.n_structure_block = n_structure_block

    def __call__(
        self,
        mask: Float[Array, " n"],
        fi: T,
        si: Float[Array, "n c_s"],
        zij: Float[Array, "n n c_z"],
    ) -> Float[Array, "n 3"]:
        def apply(layer: StructureLayer, carry: tuple) -> tuple:
            si, fi = carry
            return layer(si, zij, fi, mask)

        for _ in range(self.n_structure_block):
            si, fi = run_blocks(self.net, (si, fi), apply, what="StructureNet")
        return fi.trans
