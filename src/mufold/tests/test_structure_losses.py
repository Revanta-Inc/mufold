from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import (
    BinderTargetContact,
    ESMFoldInterContact,
    WithinBinderContact,
)
from mufold.design.structure import largest
from mufold.tests._design import output_for


def test_composed_contacts_preserve_values_under_reordering_and_padding():
    z = jax.random.normal(jax.random.key(0), (18, 18, 64))
    output = output_for(z, 12)
    objective = 2 * BinderTargetContact() + WithinBinderContact()
    seq, key = output.full_sequence[:12], jax.random.key(1)
    value, _ = objective(seq, output, key=key)
    expected = 2 * BinderTargetContact()(seq, output, key=key)[0] + WithinBinderContact()(seq, output, key=key)[0]
    np.testing.assert_allclose(value, expected)
    indices = jax.random.permutation(key, 21)[:18]
    padded = jnp.zeros((21, 21, 64)).at[indices[:, None], indices[None, :]].set(z)
    reordered = replace(
        output_for(padded, 12),
        binder_rows=indices[:12],
        target_rows=indices[12:],
        token_mask=jnp.zeros(21, bool).at[indices].set(True),
    )
    np.testing.assert_allclose(objective(seq, reordered, key=key)[0], value)


def top_k_mask(scores, k):
    values = np.asarray(scores)
    mask = np.zeros(values.shape, bool)
    for row in range(values.shape[0]):
        mask[row, np.argsort(-values[row], kind="stable")[: min(k, values.shape[1])]] = True
    return jnp.asarray(mask)


@pytest.mark.parametrize(
    ("rows", "columns", "k"), [(1, 32, 3), (3, 32, 3), (4, 100, 3), (5, 40, 25), (2, 2, 3), (6, 7, 4)]
)
def test_largest_has_the_values_and_the_gradient_of_the_top_k_entries(rows, columns, k):
    x = jax.random.normal(jax.random.key(rows * 1000 + columns), (rows, columns))
    width = min(k, columns)
    np.testing.assert_array_equal(largest(x, k), jnp.sort(x, descending=True, axis=-1)[:, :width])
    got = jax.grad(lambda v: largest(v, k).mean(-1).sum())(x)
    mask = top_k_mask(x, k)
    want = jax.grad(lambda v: (jnp.where(mask, v, 0).sum(-1) / mask.sum(-1)).sum())(x)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)
    assert int((np.asarray(got) != 0).sum()) == rows * width


def partners_with_gradient(loss, z, length, *, binder_rows, target_rows, rows, columns):
    output = replace(output_for(z, length), binder_rows=binder_rows, target_rows=target_rows)

    def value(logits):
        out = replace(output, distogram_logits=logits)
        return loss(out.full_sequence[binder_rows], out, key=jax.random.key(0))[0]

    grad = jax.grad(value)(z)
    return (np.asarray(jnp.abs(grad[rows[:, None], columns[None, :]]).sum(-1)) > 0).sum(-1)


def test_contact_losses_send_gradient_to_every_selected_partner():
    n, length = 40, 8
    z = jax.random.normal(jax.random.key(3), (n, n, 64))
    binder, target = jnp.arange(length), jnp.arange(length, n)
    seen = partners_with_gradient(
        BinderTargetContact(), z, length, binder_rows=binder, target_rows=target, rows=binder, columns=target
    )
    np.testing.assert_array_equal(seen, 3)
    seen = partners_with_gradient(
        BinderTargetContact(), z, length, binder_rows=binder[:1], target_rows=target, rows=binder[:1], columns=target
    )
    np.testing.assert_array_equal(seen, 3)
    within = WithinBinderContact(min_sequence_separation=1, num_contacts_per_residue=3)
    seen = partners_with_gradient(
        within, z, length, binder_rows=binder, target_rows=target, rows=binder, columns=binder
    )
    np.testing.assert_array_equal(seen, 3)
    inter = ESMFoldInterContact(num_contacts=2)
    seen = partners_with_gradient(inter, z, length, binder_rows=binder, target_rows=target, rows=target, columns=binder)
    np.testing.assert_array_equal(seen, 2)
