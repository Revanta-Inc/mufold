import copy

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.nn._init import InitName
from mufold.nn.kernels import TriangleKernel, resolve_trimul_kernel
from mufold.nn.linear import Linear
from mufold.nn.norm import LayerNorm
from mufold.nn.triangle import triangle_multiplicative_update

__all__ = ["TriangleMultiplicativeUpdate"]


class TriangleMultiplicativeUpdate(eqx.Module):
    linear_a_p: Linear
    linear_a_g: Linear
    linear_b_p: Linear
    linear_b_g: Linear
    linear_g: Linear
    linear_z: Linear
    layer_norm_in: LayerNorm
    layer_norm_out: LayerNorm
    outgoing: bool = eqx.field(static=True)
    use_bias: bool = eqx.field(static=True)
    # The fused kernels' ``p_in`` and ``g_in``, concatenated ahead (:meth:`with_stacked_weights`).
    stacked_p_in: Array | None = None
    stacked_g_in: Array | None = None

    def __init__(
        self,
        c_z: int,
        c_hidden: int,
        *,
        outgoing: bool,
        use_bias: bool = False,
        norm_bias: bool = True,
        key: PRNGKeyArray,
    ) -> None:
        keys = jax.random.split(key, 6)

        def lin(c_in: int, c_out: int, k: PRNGKeyArray, init: InitName) -> Linear:
            return Linear(c_in, c_out, key=k, use_bias=use_bias, initializer=init)

        self.linear_a_p = lin(c_z, c_hidden, keys[0], "default")
        self.linear_a_g = lin(c_z, c_hidden, keys[1], "gating")
        self.linear_b_p = lin(c_z, c_hidden, keys[2], "default")
        self.linear_b_g = lin(c_z, c_hidden, keys[3], "gating")
        self.linear_g = lin(c_z, c_z, keys[4], "gating")
        self.linear_z = lin(c_hidden, c_z, keys[5], "final")
        self.layer_norm_in = LayerNorm(c_z, create_offset=norm_bias)
        self.layer_norm_out = LayerNorm(c_hidden, create_offset=norm_bias)
        self.outgoing = outgoing
        self.use_bias = use_bias

    def with_stacked_weights(self) -> "TriangleMultiplicativeUpdate":
        """This update with ``p_in``/``g_in`` concatenated once (also on a stack of updates)."""
        new = copy.copy(self)  # not eqx.tree_at: None fields cannot be told apart from a partition's other Nones
        pairs = {"stacked_p_in": (self.linear_a_p, self.linear_b_p), "stacked_g_in": (self.linear_a_g, self.linear_b_g)}
        for name, (a, b) in pairs.items():
            object.__setattr__(new, name, jnp.concatenate([a.weight, b.weight], axis=-2))
        return new

    @property
    def c_z(self) -> int:
        return self.linear_a_p.in_features

    @property
    def c_hidden(self) -> int:
        return self.linear_a_p.out_features

    def __call__(
        self,
        z: Float[Array, "... n n c_z"],
        mask: Float[Array, "... n n"] | None = None,
        *,
        kernel: TriangleKernel = "auto",
    ) -> Float[Array, "... n n c_z"]:
        # The fused kernel folds both projections into one GEMM, which requires
        # the hidden and pair widths to agree.
        has_ln = self.layer_norm_in.weight is not None and self.layer_norm_out.weight is not None
        no_prec = all(
            lin.precision is None
            for lin in (
                self.linear_a_p,
                self.linear_a_g,
                self.linear_b_p,
                self.linear_b_g,
                self.linear_z,
                self.linear_g,
            )
        )
        which = resolve_trimul_kernel(
            kernel, z, c_hidden=self.c_hidden, has_bias=self.use_bias, supported=has_ln and no_prec
        )
        if which == "highpairformer":
            return self._fused(z, mask, which)

        z_norm = self.layer_norm_in(z)
        gate = mask[..., None] if mask is not None else 1.0
        a = gate * jax.nn.sigmoid(self.linear_a_g(z_norm)) * self.linear_a_p(z_norm)
        b = gate * jax.nn.sigmoid(self.linear_b_g(z_norm)) * self.linear_b_p(z_norm)

        # Outgoing contracts over each pair's shared *target*; incoming over its
        # shared *source*.
        spec = "...ikc,...jkc->...ijc" if self.outgoing else "...kic,...kjc->...ijc"
        x = jnp.einsum(spec, a, b)

        x = self.linear_z(self.layer_norm_out(x))
        return x * jax.nn.sigmoid(self.linear_g(z_norm))

    def _fused(
        self,
        z: Float[Array, "... n n c_z"],
        mask: Float[Array, "... n n"] | None,
        which: TriangleKernel,
    ) -> Float[Array, "... n n c_z"]:
        # The shared kernel takes cuequivariance's fused layout, in which the `a`
        # and `b` projections are concatenated -- stacked from this port's
        # checkpoint-named halves.
        assert self.layer_norm_in.weight is not None
        assert self.layer_norm_out.weight is not None
        return triangle_multiplicative_update(
            z,
            mask,
            outgoing=self.outgoing,
            norm_in_weight=self.layer_norm_in.weight,
            norm_in_bias=_norm_bias(self.layer_norm_in),
            p_in_weight=(
                jnp.concatenate([self.linear_a_p.weight, self.linear_b_p.weight], axis=0)
                if self.stacked_p_in is None
                else self.stacked_p_in
            ),
            g_in_weight=(
                jnp.concatenate([self.linear_a_g.weight, self.linear_b_g.weight], axis=0)
                if self.stacked_g_in is None
                else self.stacked_g_in
            ),
            p_in_bias=_stacked_bias(self.linear_a_p, self.linear_b_p),
            g_in_bias=_stacked_bias(self.linear_a_g, self.linear_b_g),
            p_out_bias=self.linear_z.bias,
            g_out_bias=self.linear_g.bias,
            norm_out_weight=self.layer_norm_out.weight,
            norm_out_bias=_norm_bias(self.layer_norm_out),
            p_out_weight=self.linear_z.weight,
            g_out_weight=self.linear_g.weight,
            eps=self.layer_norm_in.eps,
            kernel=which,
        )


def _norm_bias(norm: LayerNorm) -> Array:
    assert norm.weight is not None
    return jnp.zeros_like(norm.weight) if norm.bias is None else norm.bias


def _stacked_bias(a: Linear, b: Linear) -> Array | None:
    """The ``a`` and ``b`` halves' biases in the fused layout, or None for unbiased layers."""
    if a.bias is None:
        return None
    assert b.bias is not None
    return jnp.concatenate([a.bias, b.bias])
