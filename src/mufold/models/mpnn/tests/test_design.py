from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.models.mpnn.design as design
from mufold.alphabet import AMINO_ACIDS
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.structure import LigandContext, StructureOutput
from mufold.models.mpnn.model import MPNN


def output_for_recovery():
    return StructureOutput(
        distogram_logits=None,
        distogram_bins=None,
        full_sequence=jax.nn.one_hot(jnp.array([8, 0, 8, 0, 0]), 20),
        residue_idx=jnp.arange(5),
        asym_id=jnp.array([0, 1, 0, 1, 0]),
        token_mask=jnp.array([1, 1, 1, 1, 0], bool),
        binder_rows=jnp.array([3, 1]),
        target_rows=jnp.array([2, 0]),
        backbone_coordinates=jnp.zeros((5, 4, 3)).at[3, 1, 0].set(2.0),
        backbone_mask=jnp.ones((5, 4), bool),
    )


@pytest.fixture
def uniform_mpnn(monkeypatch):
    monkeypatch.setattr(design, "_encode", lambda *args: ())
    monkeypatch.setattr(design, "decode_parallel", lambda params, encoded, sequence, *args: jnp.zeros_like(sequence))
    return MPNN("protein_mpnn", {})


class GeometryBias(eqx.Module):
    def __call__(self, output):
        strength = output.backbone_coordinates[output.binder_rows, 1, 0]
        return jnp.zeros((output.binder_rows.size, 20)).at[:, AMINO_ACIDS.index("D")].set(strength)


def test_structure_bias_adds_to_fixed_bias_and_tracks_each_output(uniform_mpnn):
    output = output_for_recovery()
    alanine = jnp.zeros((2, 20)).at[:, AMINO_ACIDS.index("A")].set(1.0)
    recovery = design.InverseFoldingSequenceRecovery(
        uniform_mpnn, bias=alanine, structure_bias=GeometryBias(), temp=0, num_samples=2, jacobi_iterations=2
    )
    recover = eqx.filter_jit(lambda loss, output: loss.recovery_target(output, key=jax.random.key(0)))
    first = recover(recovery, output)
    np.testing.assert_array_equal(first.argmax(-1), [AMINO_ACIDS.index("D"), AMINO_ACIDS.index("A")])
    moved = replace(output, backbone_coordinates=jnp.zeros((5, 4, 3)).at[1, 1, 0].set(2.0))
    second = recover(recovery, moved)
    np.testing.assert_array_equal(second.argmax(-1), [AMINO_ACIDS.index("A"), AMINO_ACIDS.index("D")])
    np.testing.assert_array_equal(recovery.bias, alanine)


def test_decoding_order_is_independent_of_the_sampling_noise(monkeypatch):
    def decode(params, encoded, sequence, mask, priority):
        return jnp.zeros_like(sequence).at[1, jnp.where(priority[0] > 0.5, 1, 0)].set(100)

    monkeypatch.setattr(design, "_encode", lambda *args: ())
    monkeypatch.setattr(design, "decode_parallel", decode)
    recovery = design.InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}), temp=1, num_samples=2000, jacobi_iterations=1
    )
    drawn, late = np.asarray(recovery.recovery_sequences(output_for_recovery(), key=jax.random.key(0))).T
    assert abs((drawn[late == 1] == 0).mean() - (drawn[late == 0] == 0).mean()) < 0.04


def test_biased_recovery_reuses_sequence_gradient_and_stops_geometry(uniform_mpnn):
    output = output_for_recovery()
    recovery = design.InverseFoldingSequenceRecovery(
        uniform_mpnn, structure_bias=GeometryBias(), temp=0, num_samples=2, jacobi_iterations=2
    )
    key = jax.random.key(2)
    sequence = jnp.full((2, 20), 0.05)
    target = recovery.recovery_target(output, key=key)

    def evaluate(p, coords):
        current = replace(
            output, backbone_coordinates=coords, full_sequence=output.full_sequence.at[output.binder_rows].set(p)
        )
        return recovery(p, current, key=key)

    (value, aux), (sequence_grad, geometry_grad) = jax.value_and_grad(evaluate, argnums=(0, 1), has_aux=True)(
        sequence, output.backbone_coordinates
    )
    np.testing.assert_allclose(value, -(target * sequence).sum(-1).mean())
    np.testing.assert_allclose(aux["sequence_recovery"], -value)
    np.testing.assert_array_equal(sequence_grad, -target / sequence.shape[0])
    np.testing.assert_array_equal(geometry_grad, 0)


@pytest.mark.parametrize("shape", [(20,), (5, 20), (2, 21)])
def test_structure_bias_shape_is_checked(uniform_mpnn, shape):
    recovery = design.InverseFoldingSequenceRecovery(uniform_mpnn, structure_bias=lambda output: jnp.zeros(shape))
    with pytest.raises(ValueError, match="structure_bias must return"):
        recovery.recovery_target(output_for_recovery(), key=jax.random.key(0))


@pytest.mark.parametrize("invalid", [jnp.nan, jnp.inf, -jnp.inf])
def test_nonfinite_structure_bias_fails_recovery_instead_of_proposing_alanine(uniform_mpnn, invalid):
    recovery = design.InverseFoldingSequenceRecovery(
        uniform_mpnn, structure_bias=lambda output: jnp.full((2, 20), invalid), num_samples=1, jacobi_iterations=1
    )
    output = output_for_recovery()
    key = jax.random.key(0)
    sequences = eqx.filter_jit(lambda loss, o: loss.recovery_sequences(o, key=key))(recovery, output)
    np.testing.assert_array_equal(sequences, -1)
    value, _ = eqx.filter_jit(recovery)(jnp.full((2, 20), 0.05), output, key=key)
    assert np.isnan(value)


def test_negative_infinity_can_exclude_amino_acids_without_invalidating_recovery(uniform_mpnn):
    bias = jnp.full((2, 20), -jnp.inf).at[:, AMINO_ACIDS.index("D")].set(0)
    recovery = design.InverseFoldingSequenceRecovery(uniform_mpnn, bias=bias, num_samples=1, jacobi_iterations=1)
    target = eqx.filter_jit(lambda loss, o: loss.recovery_target(o, key=jax.random.key(0)))(
        recovery, output_for_recovery()
    )
    np.testing.assert_array_equal(target.argmax(-1), [AMINO_ACIDS.index("D")] * 2)
    np.testing.assert_array_equal(target.sum(-1), 1)


def test_ligand_recovery_tracks_coordinates_elements_masks_and_stops_gradients(monkeypatch):
    calls = []

    def encode(params, xyz, atom_mask, mask, residue_idx, asym_id, kind, ligand_xyz, ligand_type, ligand_mask):
        calls.append(kind)
        strength = jnp.sum(ligand_xyz[:, 0] * ligand_type * ligand_mask)
        return (strength,)

    def decode(params, encoded, sequence, mask, priority):
        return jnp.zeros_like(sequence).at[:, AMINO_ACIDS.index("D")].set(encoded[0])

    monkeypatch.setattr(design, "_encode", encode)
    monkeypatch.setattr(design, "decode_parallel", decode)
    context = LigandContext(jnp.array([[2.0, 0, 0], [jnp.nan, 0, 0]]), jnp.array([8, 999]), jnp.array([1, 0]))
    output = replace(output_for_recovery(), ligand_context=context)
    recovery = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}),
        bias=jnp.zeros((2, 20)).at[:, AMINO_ACIDS.index("A")].set(14),
        temp=0,
        num_samples=3,
        jacobi_iterations=2,
    )
    assert recovery.requirements == OutputRequirements(backbone=True, ligand_context=True)
    validate_output(output, recovery.requirements, check_values=True)
    key = jax.random.key(3)
    recover = eqx.filter_jit(lambda loss, output: loss.recovery_target(output, key=key))
    np.testing.assert_array_equal(recover(recovery, output).argmax(-1), [AMINO_ACIDS.index("D")] * 2)
    assert calls == ["ligand_mpnn"]
    for changed in (
        replace(context, coordinates=context.coordinates.at[0, 0].set(1)),
        replace(context, atomic_numbers=context.atomic_numbers.at[0].set(6)),
        replace(context, mask=jnp.zeros(2, bool)),
    ):
        np.testing.assert_array_equal(
            recover(recovery, replace(output, ligand_context=changed)).argmax(-1), [AMINO_ACIDS.index("A")] * 2
        )
    ablated = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}), bias=recovery.bias, temp=0, num_samples=3, jacobi_iterations=2, use_atom_context=False
    )
    np.testing.assert_array_equal(recover(ablated, output).argmax(-1), [AMINO_ACIDS.index("A")] * 2)

    sequence = jnp.full((2, 20), 0.05)

    def evaluate(sequence, coordinates):
        current = replace(output, ligand_context=replace(context, coordinates=coordinates))
        return recovery(sequence, current, key=key)[0]

    sequence_grad, ligand_grad = eqx.filter_jit(jax.grad(evaluate, argnums=(0, 1)))(sequence, context.coordinates)
    np.testing.assert_array_equal(sequence_grad, -recover(recovery, output) / 2)
    np.testing.assert_array_equal(ligand_grad, 0)


def test_ligand_recovery_requires_explicit_context_and_supports_empty_and_ablation(uniform_mpnn):
    recovery = design.InverseFoldingSequenceRecovery(MPNN("ligand_mpnn", {}), num_samples=1, jacobi_iterations=1)
    output, key = output_for_recovery(), jax.random.key(0)
    with pytest.raises(ValueError, match="requires ligand_context"):
        recovery.recovery_target(output, key=key)
    with pytest.raises(ValueError, match="ligand_context is required"):
        validate_output(output, recovery.requirements)
    empty = replace(output, ligand_context=LigandContext.empty())
    validate_output(empty, recovery.requirements, check_values=True)
    assert recovery.recovery_target(empty, key=key).shape == (2, 20)
    ablated = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}), use_atom_context=False, num_samples=1, jacobi_iterations=1
    )
    assert ablated.requirements == OutputRequirements(backbone=True)
    assert ablated.recovery_target(output, key=key).shape == (2, 20)
    with pytest.raises(ValueError, match="full-backbone"):
        design.InverseFoldingSequenceRecovery(MPNN("ca_protein_mpnn", {}))


@pytest.mark.parametrize(
    ("coordinates", "numbers", "mask", "message"),
    [
        (jnp.zeros((2, 4)), jnp.array([6, 8]), None, "coordinates"),
        (jnp.zeros((2, 3)), jnp.array([6.0, 8.0]), None, "integer vector"),
        (jnp.zeros((2, 3)), jnp.array([6]), None, "integer vector"),
        (jnp.zeros((2, 3)), jnp.array([6, 8]), jnp.ones(3), "mask"),
    ],
)
def test_ligand_context_shape_and_dtype_validation(coordinates, numbers, mask, message):
    with pytest.raises(ValueError, match=message):
        LigandContext(coordinates, numbers, mask)


@pytest.mark.parametrize(
    ("coordinates", "numbers", "mask", "message"),
    [
        (jnp.zeros((1, 3)), jnp.array([0]), jnp.ones(1), "1..118"),
        (jnp.zeros((1, 3)), jnp.array([119]), jnp.ones(1), "1..118"),
        (jnp.full((1, 3), jnp.nan), jnp.array([8]), jnp.ones(1), "nonfinite"),
        (jnp.zeros((1, 3)), jnp.array([8]), jnp.full((1,), 2), "binary"),
    ],
)
def test_ligand_context_real_atom_validation(coordinates, numbers, mask, message):
    with pytest.raises(ValueError, match=message):
        LigandContext(coordinates, numbers, mask).validate(check_values=True)
