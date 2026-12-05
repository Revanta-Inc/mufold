from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.models.mpnn.design as design
import mufold.models.mpnn.ligand as ligand
from mufold.alphabet import AMINO_ACIDS
from mufold.design import LigandContext, OutputRequirements, SidechainContext, StructureOutput, validate_output
from mufold.models.mpnn.model import MPNN


def example():
    xyz = jnp.asarray(
        [[[-1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 2, 0]], [[4, 0, 0], [5, 0, 0], [5, 1, 0], [5, 2, 0]]], jnp.float32
    )
    context = SidechainContext(
        jnp.asarray([[1.0, 0, 0], [2.0, 0, 0], [6.0, 0, 0]]), jnp.asarray([7, 7, 7]), jnp.asarray([0, 1, 1])
    )
    return StructureOutput(
        None,
        None,
        jax.nn.one_hot(jnp.asarray([0, AMINO_ACIDS.index("H")]), 20),
        jnp.arange(2),
        jnp.arange(2),
        jnp.ones(2, bool),
        jnp.asarray([0]),
        jnp.asarray([1]),
        backbone_coordinates=xyz,
        backbone_mask=jnp.ones((2, 4), bool),
        ligand_context=LigandContext.empty(),
        sidechain_context=context,
    )


def test_atom_feature_context_excludes_backbone_cb_and_hydrogens():
    names = ["N", "CA", "C", "O", "CB", "OXT", "ND1", "NE2", "CG", "HD1", "C1"]
    codes = jnp.asarray([[ord(c) - 32 for c in name.ljust(4)] for name in names])
    elements = jnp.asarray([7, 6, 6, 8, 6, 8, 7, 7, 6, 1, 6])
    expected = [False, False, False, False, False, True, True, True, True, False, False]
    for atom_names, numbers in ((codes, elements), (jax.nn.one_hot(codes, 64), jax.nn.one_hot(elements, 119))):
        context = SidechainContext.from_atom_features(
            jnp.zeros((len(names), 3)), numbers, jnp.ones(len(names), jnp.int32), atom_names, jnp.ones(len(names), bool)
        )
        np.testing.assert_array_equal(context.mask, expected)
    output = replace(example(), sidechain_context=context)
    validate_output(output, OutputRequirements(sidechain_context=True), check_values=True)
    wrong = replace(context, residue_rows=jnp.full((len(names),), 99))
    with pytest.raises(ValueError, match="owners"):
        validate_output(
            replace(output, sidechain_context=wrong), OutputRequirements(sidechain_context=True), check_values=True
        )


def test_ring_proximity_bias_tracks_sample_and_stops_geometry():
    output = example()
    bias = design.SidechainProximityBias(1, beta=2, midpoint=8, width=2)
    before = bias(output)
    moved = replace(
        output,
        sidechain_context=replace(
            output.sidechain_context, coordinates=output.sidechain_context.coordinates + jnp.asarray([100, 0, 0])
        ),
    )
    assert before[0, AMINO_ACIDS.index("D")] > bias(moved)[0, AMINO_ACIDS.index("D")]
    absent = replace(output, sidechain_context=replace(output.sidechain_context, mask=jnp.zeros(3, bool)))
    np.testing.assert_array_equal(bias(absent), 0)
    np.testing.assert_array_equal(before[:, AMINO_ACIDS.index("D")], before[:, AMINO_ACIDS.index("E")])
    geometry_grad = jax.grad(lambda x: bias(replace(output, backbone_coordinates=x)).sum())(output.backbone_coordinates)
    np.testing.assert_array_equal(geometry_grad, 0)


def test_context_requirement_survives_encoder_ablation_when_bias_reads_it():
    bias = design.SidechainProximityBias(1, 2.0)
    recovery = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}), structure_bias=bias, use_sidechain_context=True, use_atom_context=False
    )
    assert recovery.requirements.sidechain_context
    assert not recovery.requirements.ligand_context
    with pytest.raises(ValueError, match="LigandMPNN"):
        design.InverseFoldingSequenceRecovery(MPNN("protein_mpnn", {}), use_sidechain_context=True)


def _patch_encoder(monkeypatch):
    captured = {}

    def encode(params, *args):
        captured["ligand"] = tuple(np.asarray(arg) for arg in args[6:])
        return ()

    monkeypatch.setattr(design, "_encode", encode)
    monkeypatch.setattr(design, "decode_parallel", lambda params, encoded, sequence, *args: jnp.zeros_like(sequence))
    return captured


def test_recovery_masks_designed_sidechains_and_preserves_existing_gradient(monkeypatch):
    captured = _patch_encoder(monkeypatch)
    recovery = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}),
        use_sidechain_context=True,
        temp=0,
        num_samples=2,
        jacobi_iterations=2,
        structure_bias=design.SidechainProximityBias(1, 2.0),
    )
    output = example()
    target = recovery.recovery_target(output, key=jax.random.key(1))
    np.testing.assert_array_equal(captured["ligand"][2], [False, True, True])
    np.testing.assert_array_equal(captured["ligand"][3], [0, 1, 1])
    sequence = jnp.full((1, 20), 0.05)
    gradient = jax.grad(lambda x: recovery(x, output, key=jax.random.key(1))[0])(sequence)
    np.testing.assert_array_equal(gradient, -target)
    hard = recovery.recovery_sequences(output, key=jax.random.key(1))
    np.testing.assert_array_equal(jax.nn.one_hot(hard, 20).mean(0), target)
    no_context = replace(output, sidechain_context=None)
    with pytest.raises(ValueError, match="sidechain_context"):
        recovery.recovery_target(no_context, key=jax.random.key(1))


def test_sidechain_context_is_independent_of_sugar_context(monkeypatch):
    captured = _patch_encoder(monkeypatch)
    ligand = LigandContext(jnp.asarray([[9.0, 0, 0]]), jnp.asarray([8]))
    side = SidechainContext(
        jnp.asarray([[1.0, 0, 0], [2.0, 0, 0], [jnp.nan, 0, 0], [3.0, 0, 0], [4.0, 0, 0], [5.0, 0, 0]]),
        jnp.asarray([7, 8, 7, 1, 119, 6]),
        jnp.asarray([0, 1, 1, 1, 1, 99]),
    )
    output = replace(example(), ligand_context=ligand, sidechain_context=side)
    sugars_off = [False, False, True, False, False, False, False]
    sugars_on = [True, False, True, False, False, False, False]
    cases = (
        (False, False, [False], False),
        (False, True, [True], False),
        (True, False, sugars_off, True),
        (True, True, sugars_on, True),
    )
    for use_sidechain_context, use_atom_context, expected, expect_owners in cases:
        recovery = design.InverseFoldingSequenceRecovery(
            MPNN("ligand_mpnn", {}),
            use_sidechain_context=use_sidechain_context,
            use_atom_context=use_atom_context,
            structure_bias=None,
            temp=0,
            num_samples=1,
            jacobi_iterations=1,
        )
        assert recovery.requirements.sidechain_context is use_sidechain_context
        assert recovery.requirements.ligand_context is use_atom_context
        recovery.recovery_target(output, key=jax.random.key(1))
        np.testing.assert_array_equal(captured["ligand"][2], expected)
        if expect_owners:
            np.testing.assert_array_equal(captured["ligand"][3], [-1, 0, 1, 1, 1, 1, 99])
        else:
            assert len(captured["ligand"]) == 3
    bare = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}),
        use_sidechain_context=True,
        use_atom_context=False,
        structure_bias=None,
        num_samples=1,
        jacobi_iterations=1,
    )
    with pytest.raises(ValueError, match="sidechain_context"):
        bare.recovery_target(replace(output, sidechain_context=None), key=jax.random.key(1))


def test_owned_atoms_only_enter_nearest_sixteen_protein_neighbors(monkeypatch):
    monkeypatch.setattr(ligand, "linear", lambda x, p, name: jnp.zeros((*x.shape[:-1], 128)))
    monkeypatch.setattr(ligand, "norm", lambda x, p, name: x)
    xyz = jnp.asarray([[[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [1.0, 2, 0]]] * 17)
    y = jnp.asarray([[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]])
    neighbors = jnp.tile(jnp.arange(16), (17, 1))
    selected = ligand.ligand_features(
        xyz,
        jnp.ones((17, 4), bool),
        jnp.ones(17, bool),
        y,
        jnp.asarray([7, 8, 6]),
        jnp.ones(3, bool),
        {},
        ligand_owner=jnp.asarray([16, 0, -1]),
        protein_neighbors=neighbors,
    )[-1]
    assert np.asarray(selected).sum() == 34


def test_anchor_selection_reserves_slots_without_unmasking_atoms():
    xyz = jnp.zeros((2, 4, 3))
    atom_mask = jnp.ones((2, 4), bool).at[1, 0].set(False)
    coords = np.zeros((29, 3), np.float32)
    coords[:, 0] = np.r_[np.linspace(1, 3, 26), 7.0, 6.0, 9.0]
    coords = jnp.asarray(coords)
    mask = jnp.ones(29, bool).at[27].set(False)
    owner = jnp.concatenate((jnp.zeros(26, jnp.int32), jnp.full(3, 99, jnp.int32)))
    anchors = jnp.zeros((2, 29), bool).at[:, 26:].set(True)
    neighbors = jnp.zeros((2, 16), jnp.int32)

    def select(anchor_mask):
        return ligand.select_context_atoms(
            xyz,
            atom_mask,
            jnp.ones(2, bool),
            coords,
            mask,
            ligand_owner=owner,
            protein_neighbors=neighbors,
            ligand_anchor_mask=anchor_mask,
            anchor_distance=8.0,
        )

    baseline, baseline_mask = select(None)
    selected, selected_mask = jax.jit(select)(anchors)
    assert selected.shape == (2, 25)
    np.testing.assert_array_equal(baseline[0], np.arange(25))
    np.testing.assert_array_equal(selected[0], np.r_[26, np.arange(24)])
    assert np.asarray(selected_mask[0]).all()
    np.testing.assert_array_equal(selected[1], baseline[1])
    np.testing.assert_array_equal(selected_mask[1], baseline_mask[1])


def test_anchor_overflow_keeps_nearest_25_and_empty_context_stays_empty():
    xyz = jnp.zeros((1, 4, 3))
    coords = np.zeros((30, 3), np.float32)
    coords[:, 0] = np.linspace(7, 1, 30)
    coords = jnp.asarray(coords)
    selected, mask = ligand.select_context_atoms(
        xyz,
        jnp.ones((1, 4), bool),
        jnp.ones(1, bool),
        coords,
        jnp.ones(30, bool),
        ligand_anchor_mask=jnp.ones((1, 30), bool),
    )
    np.testing.assert_array_equal(selected[0], np.arange(29, 4, -1))
    assert np.asarray(mask).all()
    selected, mask = ligand.select_context_atoms(
        xyz,
        jnp.ones((1, 4), bool),
        jnp.ones(1, bool),
        jnp.zeros((0, 3)),
        jnp.zeros(0, bool),
        ligand_anchor_mask=jnp.zeros((1, 0), bool),
    )
    assert selected.shape == mask.shape == (1, 0)


def test_recovery_anchors_only_fixed_target_atoms_at_designed_queries(monkeypatch):
    captured = _patch_encoder(monkeypatch)
    recovery = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}),
        use_sidechain_context=True,
        use_atom_context=False,
        sidechain_anchor_atoms=((0, 7), (1, 7)),
        sidechain_anchor_distance=7.0,
        temp=0,
        num_samples=1,
        jacobi_iterations=1,
    )
    output = example()
    recovery.recovery_target(output, key=jax.random.key(1))
    np.testing.assert_array_equal(captured["ligand"][4], [[False, True, True], [False, False, False]])
    assert captured["ligand"][5] == 7.0
    absent = replace(output, sidechain_context=replace(output.sidechain_context, mask=jnp.zeros(3, bool)))
    recovery.recovery_target(absent, key=jax.random.key(1))
    assert not captured["ligand"][4].any()
    sequence = jnp.full((1, 20), 0.05)
    grad = jax.grad(lambda x: recovery(x, output, key=jax.random.key(1))[0])(sequence)
    np.testing.assert_array_equal(grad, -recovery.recovery_target(output, key=jax.random.key(1)))
    bad = design.InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}),
        use_sidechain_context=True,
        use_atom_context=False,
        sidechain_anchor_atoms=((99, 7),),
    )
    with pytest.raises(ValueError, match="outside"):
        bad.recovery_target(output, key=jax.random.key(1))


def test_anchor_configuration_rejects_unsupported_or_invalid_selectors():
    model = MPNN("ligand_mpnn", {})
    with pytest.raises(ValueError, match="use_sidechain_context"):
        design.InverseFoldingSequenceRecovery(model, sidechain_anchor_atoms=((1, 7),))
    for selectors in [((1, 1),), ((-1, 7),), ((1, 119),), ((1, 7), (1, 7)), ((True, 7),)]:
        with pytest.raises(ValueError, match="anchor"):
            design.InverseFoldingSequenceRecovery(model, use_sidechain_context=True, sidechain_anchor_atoms=selectors)
    for radius in [0.0, -1.0, float("nan")]:
        with pytest.raises(ValueError, match="positive and finite"):
            design.InverseFoldingSequenceRecovery(model, use_sidechain_context=True, sidechain_anchor_distance=radius)
