from types import SimpleNamespace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mufold.models.boltz2.design as design
from mufold.design import (
    BinderTargetContact,
    GradientPolicy,
    OutputLoss,
    OutputRequirements,
    PooledDistogramLoss,
    WithinBinderContact,
    batch_value_and_grad,
    validate_output,
)
from mufold.design.validation import check_batch_independence
from mufold.models.boltz2.model.boltz2 import TrunkOutput
from mufold.models.boltz2.model.trunk import trunk_forward
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery
from mufold.models.mpnn.model import MPNN
from mufold.nn.precision import cast, compute_dtype


class TinyModel(eqx.Module):
    weights: jax.Array
    structure_module: None = None

    def trunk(self, feats, **kwargs):
        s = feats["res_type"] @ self.weights
        z = s[:, None, :] + s[None, :, :]
        return TrunkOutput(s, s, z, z, z[:, :, None, :])

    def distogram_module(self, z):
        return z[:, :, None, :]

    def score_context(self, feats, trunk):
        return trunk.s.mean()

    def confidence(self, feats, trunk, coords, **kwargs):
        n = trunk.s.shape[0]
        assert "conf_chain_ids" in feats
        return {
            "plddt": jax.nn.sigmoid(trunk.s.mean(-1))[None],
            "pae": jnp.ones((1, n, n)),
            "pae_logits": jnp.zeros((1, n, n, 64)),
        }


class BackboneProbe(OutputLoss):
    @property
    def requires_structure(self):
        return True

    def __call__(self, sequence, output, *, key):
        assert output.backbone_coordinates is not None
        assert output.structure_coordinates is not None
        assert output.plddt is None
        return sequence[:, 0].mean() + output.backbone_coordinates.mean(), {"backbone": output.backbone_coordinates}


class ConfidenceProbe(OutputLoss):
    @property
    def requires_confidence(self):
        return True

    def __call__(self, sequence, output, *, key):
        assert output.pae_logits is not None
        assert output.pae_bins is not None
        assert output.pae is not None
        return -output.plddt[output.binder_rows].mean(), {"pae_bins": output.pae_bins}


def prepared():
    n = 6
    ids = jnp.array([[2, 3, 4, 5, 6, 0]])
    perm = np.random.default_rng(3).permutation(n * 4)
    feats = {
        "res_type": jax.nn.one_hot(ids[0], 33),
        "msa": ids,
        "profile": jax.nn.one_hot(ids[0], 33),
        "token_pad_mask": np.array([1, 1, 1, 1, 1, 0]),
        "template_mask": np.zeros((1, n)),
        "residue_index": np.arange(n),
        "asym_id": np.array([0, 1, 0, 1, 1, 0]),
        "mol_type": np.zeros(n, np.int32),
        "atom_to_token": np.eye(n)[np.repeat(np.arange(n), 4)[perm]],
        "atom_backbone_feat": np.eye(5)[np.tile(np.arange(1, 5), n)[perm]],
        "atom_pad_mask": (np.repeat(np.arange(n), 4)[perm] < 5).astype(int),
    }
    model = TinyModel(jax.random.normal(jax.random.key(8), (33, 64)))
    return model, feats


def test_trunk_precision_is_scoped_and_part_of_jit_cache(monkeypatch):
    class PrecisionModel(TinyModel):
        def trunk(self, feats, **kwargs):
            x, w = cast(feats["res_type"], self.weights)
            s = x @ w
            z = s[:, None, :] + s[None, :, :]
            return TrunkOutput(s, s, z, z, z[:, :, None, :])

        def distogram_module(self, z):
            assert compute_dtype() is None
            assert z.dtype == jnp.float32
            return z[:, :, None, :] * 1.001

    model, feats = prepared()
    model = PrecisionModel(model.weights)
    args: tuple[Any, ...] = (model, feats, np.array([2, 0]))
    losses = [
        design.BoltzDesignLoss(*args, output_loss=BinderTargetContact(), trunk_precision=p) for p in ("fp32", "bf16")
    ]
    seq = jax.nn.softmax(jax.random.normal(jax.random.key(4), (2, 20)), axis=-1)

    @eqx.filter_jit
    def evaluate(loss, p):
        def scalar(q):
            f, t = loss.trunk(q, key=jax.random.key(0))
            assert f["res_type"].dtype == jnp.float32
            assert all(a.dtype == jnp.float32 for a in t)
            assert compute_dtype() is None
            return jnp.square(t.pdistogram).mean(), t.z

        return jax.value_and_grad(scalar, has_aux=True)(p)

    fp32 = evaluate(losses[0], seq)
    bf16 = evaluate(losses[1], seq)
    repeated = evaluate(losses[0], seq)
    for a, b in zip(jax.tree.leaves(fp32), jax.tree.leaves(repeated), strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(fp32[0][1], bf16[0][1])
    assert jnp.isfinite(bf16[1]).all()
    assert jnp.linalg.norm(bf16[1]) > 0
    assert all(a.dtype == jnp.float32 for a in jax.tree.leaves(losses[1].model))
    with pytest.raises(ValueError, match="unknown precision"):
        design.BoltzDesignLoss(*args, output_loss=BinderTargetContact(), trunk_precision="invalid")  # ty: ignore[invalid-argument-type]
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    for backend, expected in (("gpu", "bf16"), ("mps", "bf16"), ("cpu", "fp32")):
        monkeypatch.setattr(jax, "default_backend", lambda b=backend: b)
        assert design.BoltzDesignLoss(*args, output_loss=BinderTargetContact()).trunk_precision == expected


def test_unsupported_atom_specific_confidence_rejected_before_sampling():
    class CALoss(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(plddt_ca=True)

    model, feats = prepared()
    with pytest.raises(ValueError, match="plddt_ca"):
        design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=CALoss())


def test_contacts_skip_sampling_and_batches_are_independent(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("contact-only objective must not sample")

    monkeypatch.setattr(design, "sample", forbidden)
    monkeypatch.setattr(TinyModel, "confidence", forbidden)
    model, feats = prepared()
    seq = jax.nn.softmax(jax.random.normal(jax.random.key(0), (2, 2, 20)), axis=-1)
    keys = jax.random.split(jax.random.key(1), 2)
    losses = [
        design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BinderTargetContact(), batch_size=b)
        for b in (1, None)
    ]
    check_batch_independence(losses[0], seq, keys, alternative=losses[1], atol=1e-6)
    with pytest.raises(ValueError, match="padding"):
        design.BoltzDesignLoss(model, feats, np.array([5]), output_loss=BinderTargetContact())


def test_unbound_binder_has_empty_target_for_shared_output_losses():
    model, feats = prepared()
    empty = np.array([], dtype=int)
    loss = design.BoltzDesignLoss(
        model, feats, np.array([2, 0]), output_loss=WithinBinderContact(), target_rows=empty
    )
    assert loss.target_rows.shape == (0,)
    seq = jax.nn.softmax(jax.random.normal(jax.random.key(0), (2, 2, 20)), axis=-1)
    (values, _), gradient = batch_value_and_grad(loss, seq, jax.random.split(jax.random.key(1), 2))
    assert np.isfinite(values).all()
    assert np.isfinite(gradient).all()
    with pytest.raises(ValueError, match="nonempty"):
        design.BoltzDesignLoss(model, feats, empty, output_loss=WithinBinderContact())


def test_backbone_mapping_and_default_stopped_sampling(monkeypatch):
    model, feats = prepared()
    coords = jnp.arange(24 * 3, dtype=jnp.float32).reshape(24, 3)
    monkeypatch.setattr(design, "sample", lambda model, ctx, cfg, **kwargs: (coords + ctx)[None])
    seq = jnp.full((1, 2, 20), 0.05)
    keys = jax.random.split(jax.random.key(1), 1)
    loss = design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BackboneProbe())
    (_, aux), gradient = batch_value_and_grad(loss, seq, keys)
    expected = jnp.zeros_like(gradient).at[:, :, 0].set(0.5)
    np.testing.assert_allclose(gradient, expected, atol=1e-7)
    injected = design.sequence_features(loss.features, seq[0], loss.binder_rows)
    context = model.score_context(injected, model.trunk(injected))
    np.testing.assert_allclose(
        aux["backbone"][0], (coords + context)[loss.backbone_indices] * loss.backbone_mask[..., None], rtol=1e-5
    )


def test_stopped_recycling_preserves_forward_but_changes_gradient():
    model = SimpleNamespace(
        template_module=None,
        s_norm=lambda x: x,
        z_norm=lambda x: x,
        s_recycle=lambda x: 2 * x,
        z_recycle=lambda x: x,
        msa_module=lambda z, *args, **kwargs: jnp.zeros_like(z),
        pairformer_module=lambda s, z, *args, **kwargs: (s, z),
    )
    feats = {"token_pad_mask": jnp.ones(2), "msa_mask": jnp.ones((1, 2))}

    def run(x, stopped):
        s, _ = trunk_forward(
            model,
            x,
            x,
            jnp.zeros((2, 2, 1)),
            feats,
            recycling_steps=2,
            templates=False,
            stop_recycling_gradient=stopped,
        )
        return s.sum()

    x = jnp.ones((2, 1))
    full, full_grad = jax.value_and_grad(run)(x, False)
    stopped, stopped_grad = jax.value_and_grad(run)(x, True)
    np.testing.assert_allclose(full, stopped)
    np.testing.assert_array_equal(full_grad, 7)
    np.testing.assert_array_equal(stopped_grad, 1)


def test_confidence_request_samples_but_retains_direct_trunk_gradient(monkeypatch):
    model, feats = prepared()
    monkeypatch.setattr(design, "sample", lambda model, ctx, cfg, **kwargs: jnp.zeros((1, 24, 3)))
    rows = np.array([2, 0])
    loss = design.BoltzDesignLoss(model, feats, rows, output_loss=ConfidenceProbe())
    seq = jnp.full((1, 2, 20), 0.05)
    keys = jax.random.split(jax.random.key(1), 1)
    (_, aux), gradient = batch_value_and_grad(loss, seq, keys)

    def direct(p):
        trunk = model.trunk(design.sequence_features(loss.features, p, jnp.asarray(rows)))
        return -jax.nn.sigmoid(trunk.s.mean(-1))[rows].mean()

    expected = jax.grad(direct)(seq[0])
    np.testing.assert_allclose(gradient[0], expected, atol=1e-7)
    assert float(jnp.linalg.norm(gradient)) > 0
    np.testing.assert_array_equal(aux["pae_bins"][0], jnp.arange(0.25, 32, 0.5))


def test_pool_uses_prepared_contact_members_for_backbone_and_confidence_terms(monkeypatch):
    class BackboneMetric(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(backbone=True)

        def __call__(self, sequence, output, *, key):
            value = output.backbone_coordinates.mean()
            return value, {"backbone_mean": value}

    model, feats = prepared()
    calls = []

    def samples(model, ctx, cfg, **kwargs):
        calls.append(1)
        return jnp.zeros((1, 24, 3)) + ctx

    monkeypatch.setattr(design, "sample", samples)
    policies = (GradientPolicy(), GradientPolicy(stop_recycling_gradient=False))
    members = [
        design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BinderTargetContact(), gradients=policy)
        for policy in policies
    ]
    loss = PooledDistogramLoss(
        members, names=("a", "b"), output_loss=BinderTargetContact() + BackboneMetric() + ConfidenceProbe()
    )
    for original, ready, policy in zip(members, loss.members, policies, strict=True):
        assert ready is original
        assert ready.backbone_indices.shape == (6, 4)
        np.testing.assert_array_equal(ready.backbone_mask, np.repeat((np.arange(6) < 5)[:, None], 4, axis=1))
        assert ready.ligand_indices.shape == ready.ligand_atomic_numbers.shape == (0,)
        assert {"conf_chain_ids", "conf_frame_key", "conf_frame_atom", "conf_frame_index"} <= ready.features.keys()
        assert isinstance(ready.terms, BinderTargetContact)
        assert ready.gradients == policy
    assert "conf_chain_ids" not in feats
    x, key = jnp.full((2, 20), 0.05), jax.random.key(4)
    (value, aux), gradient = jax.value_and_grad(lambda p: loss.evaluate_one(p, key=key), has_aux=True)(x)
    assert calls == [1, 1]
    assert np.isfinite(value)
    assert np.isfinite(gradient).all()
    assert float(jnp.linalg.norm(gradient)) > 0
    assert set(aux["structure"]) == {"1", "2"}


def test_multiple_structures_are_averaged_inside_each_independent_design(monkeypatch):
    model, feats = prepared()
    calls = []

    def samples(model, ctx, cfg, *, num_samples, **kwargs):
        calls.append(num_samples)
        return jnp.broadcast_to(jnp.arange(num_samples)[:, None, None] + ctx, (num_samples, 24, 3))

    monkeypatch.setattr(design, "sample", samples)
    loss = design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BackboneProbe(), num_samples=3)
    seq = jnp.full((2, 2, 20), 0.05)
    keys = jax.random.split(jax.random.key(0), 2)
    (values, aux), grad = batch_value_and_grad(loss, seq, keys)
    assert calls == [3]
    assert aux["samples"]["backbone"].shape == (2, 3, 6, 4, 3)
    expected = seq[..., 0].mean(-1) + aux["samples"]["backbone"].mean((1, 2, 3, 4))
    np.testing.assert_allclose(values, expected, atol=1e-6)
    np.testing.assert_allclose(grad, jnp.zeros_like(seq).at[:, :, 0].set(0.5), atol=1e-7)


def test_ligand_recovery_and_other_losses_share_sampled_sugar_atoms(monkeypatch):
    import mufold.models.mpnn.design as mpnn_design

    class SugarProbe(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(ligand_context=True)

        def __call__(self, sequence, output, *, key):
            context = output.ligand_context
            return jnp.array(0.0), {"sugar_coordinates": context.coordinates, "elements": context.atomic_numbers}

    model, feats = prepared()
    owner = feats["atom_to_token"].argmax(-1)
    feats["mol_type"] = np.array([0, 0, 0, 3, 3, 0])
    sugar_atoms = np.array([np.flatnonzero(owner == token)[0] for token in (3, 4)])
    ligand_rows = np.isin(owner, (3, 4))
    feats["atom_pad_mask"][ligand_rows] = 0
    feats["atom_pad_mask"][sugar_atoms] = 1
    feats["atom_backbone_feat"][ligand_rows] = np.eye(5)[0]
    numbers = np.full(24, 6)
    numbers[sugar_atoms] = (6, 8)
    feats["ref_element"] = np.eye(119)[numbers]
    ligand_indices = np.sort(sugar_atoms)
    coords = jnp.zeros((2, 24, 3)).at[1, ligand_indices, 0].set(2.0)
    monkeypatch.setattr(design, "sample", lambda *args, **kwargs: coords)

    def encode(params, xyz, atom_mask, mask, residue_idx, asym_id, kind, ligand_xyz, ligand_type, ligand_mask):
        return (jnp.sum(ligand_xyz[:, 0] * (ligand_type == 8) * ligand_mask),)

    monkeypatch.setattr(mpnn_design, "_encode", encode)
    monkeypatch.setattr(
        mpnn_design,
        "decode_parallel",
        lambda params, encoded, sequence, *args: jnp.zeros_like(sequence).at[:, 3].set(encoded[0]),
    )
    recovery = InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}), bias=jnp.zeros((2, 20)).at[:, 0].set(1), temp=0, num_samples=2, jacobi_iterations=2
    )
    loss = design.BoltzDesignLoss(
        model, feats, np.array([2, 0]), output_loss=recovery + SugarProbe(), num_samples=2
    )
    p = jax.nn.one_hot(jnp.zeros((1, 2), jnp.int32), 20)
    (values, aux), grad = batch_value_and_grad(loss, p, jax.random.split(jax.random.key(0), 1))
    np.testing.assert_allclose(values, [-0.5])
    np.testing.assert_array_equal(aux["samples"]["1"]["sugar_coordinates"][0], coords[:, ligand_indices])
    np.testing.assert_array_equal(aux["samples"]["1"]["elements"][0], np.tile(numbers[ligand_indices], (2, 1)))
    np.testing.assert_allclose(grad, jnp.zeros_like(p).at[:, :, jnp.array([0, 3])].set(-0.25))
    f, trunk = loss.trunk(p[0], key=jax.random.key(0))
    output = loss.model_output(f, trunk, coordinates=coords[0])
    validate_output(output, loss.terms.requirements, check_values=True)
    assert output.backbone_mask is not None
    assert not output.backbone_mask[3:].any()
    assert output.backbone_mask[:3].all()


def test_mixed_complex_still_requires_complete_protein_backbones():
    model, feats = prepared()
    feats["mol_type"] = np.array([0, 0, 0, 3, 3, 0])
    owner = feats["atom_to_token"].argmax(-1)
    feats["atom_pad_mask"][np.flatnonzero(owner == 1)[0]] = 0
    with pytest.raises(ValueError, match="N, CA, C, O"):
        design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BackboneProbe())


def recovery_setup(monkeypatch, *, midpoint=8.0, width=1.0, amino_acids="DE"):
    import mufold.models.mpnn.design as mpnn_design

    model, feats = prepared()
    rows = np.array([2, 0])
    alanine = jnp.zeros((2, 20)).at[:, design.AMINO_ACIDS.index("A")].set(1.0)
    geometry = design.ResidueProximityBias(
        target_row=1, beta=4.0, midpoint=midpoint, width=width, amino_acids=amino_acids
    )
    recovery = InverseFoldingSequenceRecovery(
        MPNN("protein_mpnn", {}), bias=alanine, structure_bias=geometry, temp=0, num_samples=2, jacobi_iterations=2
    )
    loss = design.BoltzDesignLoss(model, feats, rows, output_loss=recovery, num_samples=2)
    coords = jnp.zeros((2, 24, 3))
    coords = coords.at[0, loss.backbone_indices[rows, 1], 0].set(jnp.array([2.0, 30.0]))
    coords = coords.at[1, loss.backbone_indices[rows, 1], 0].set(jnp.array([30.0, 2.0]))
    monkeypatch.setattr(design, "sample", lambda *args, **kwargs: coords)
    monkeypatch.setattr(mpnn_design, "_encode", lambda *args: ())
    monkeypatch.setattr(
        mpnn_design, "decode_parallel", lambda params, encoded, sequence, *args: jnp.zeros_like(sequence)
    )
    return loss, coords, geometry


@pytest.mark.parametrize("amino_acids", ["DE", "KR", "W"])
def test_proximity_recovery_changes_with_each_sample_and_reuses_recovery_gradient(monkeypatch, amino_acids):
    loss, _, _ = recovery_setup(monkeypatch, amino_acids=amino_acids)
    preferred = min(design.AMINO_ACIDS.index(a) for a in amino_acids)
    sequence = jax.nn.one_hot(jnp.array([preferred, design.AMINO_ACIDS.index("A")]), 20)[None]
    (values, aux), grad = batch_value_and_grad(loss, sequence, jax.random.split(jax.random.key(0), 1))
    np.testing.assert_array_equal(aux["samples"]["sequence_recovery"], [[1.0, 0.0]])
    np.testing.assert_allclose(values, [-0.5])
    expected = jnp.zeros_like(sequence).at[:, :, preferred].set(-0.25)
    expected = expected.at[:, :, design.AMINO_ACIDS.index("A")].set(-0.25)
    np.testing.assert_array_equal(grad, expected)


def test_proximity_bias_is_smooth_equal_for_de_and_invariant_to_rigid_motion(monkeypatch):
    loss, coords, geometry = recovery_setup(monkeypatch, midpoint=2.0, width=2.0)
    state = loss.trunk(jnp.full((2, 20), 0.05), key=jax.random.key(0))
    output = loss.output(state, coords[0], requirements=loss.terms.requirements)
    bias = eqx.filter_jit(geometry)(output)
    d, e = (design.AMINO_ACIDS.index(a) for a in "DE")
    np.testing.assert_array_equal(bias[:, d], bias[:, e])
    np.testing.assert_allclose(bias[0, d], geometry.beta / 2)
    assert 0 < bias[1, d] < bias[0, d]
    np.testing.assert_array_equal(jnp.delete(bias, jnp.array([d, e]), axis=1), 0)
    rotation = jnp.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], jnp.float32)
    moved = loss.output(state, coords[0] @ rotation + 100.0, requirements=loss.terms.requirements)
    np.testing.assert_allclose(geometry(moved), bias, rtol=1e-5)
    shifted = coords[0].at[loss.backbone_indices[loss.binder_rows[0], 1], 0].add(0.01)
    shifted_bias = geometry(loss.output(state, shifted, requirements=loss.terms.requirements))
    assert 0 < float(bias[0, d] - shifted_bias[0, d]) < 0.01


def test_proximity_bias_ignores_missing_ca_and_masked_anchor(monkeypatch):
    loss, coords, geometry = recovery_setup(monkeypatch)
    state = loss.trunk(jnp.full((2, 20), 0.05), key=jax.random.key(0))
    output = loss.output(state, coords[0], requirements=loss.terms.requirements)
    missing = eqx.tree_at(lambda o: o.backbone_mask, output, output.backbone_mask.at[2, 1].set(False))
    np.testing.assert_array_equal(geometry(missing)[0], 0)
    masked = eqx.tree_at(lambda o: o.token_mask, output, output.token_mask.at[1].set(0))
    np.testing.assert_array_equal(geometry(masked), 0)


def test_proximity_bias_supports_negative_beta_and_any_target_row(monkeypatch):
    loss, coords, _ = recovery_setup(monkeypatch)
    state = loss.trunk(jnp.full((2, 20), 0.05), key=jax.random.key(0))
    output = loss.output(state, coords[0], requirements=loss.terms.requirements)
    geometry = design.ResidueProximityBias(target_row=3, beta=-4.0, amino_acids="WY")
    bias = eqx.filter_jit(geometry)(output)
    columns = jnp.asarray([design.AMINO_ACIDS.index(a) for a in "WY"])
    assert jnp.all(bias[:, columns] < 0)
    np.testing.assert_array_equal(bias[:, columns[0]], bias[:, columns[1]])
    assert abs(bias[0, columns[0]]) > abs(bias[1, columns[0]])
    np.testing.assert_array_equal(jnp.delete(bias, columns, axis=1), 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"midpoint": -1},
        {"beta": np.nan},
        {"target_row": -1},
        {"target_row": True},
        {"amino_acids": ""},
        {"amino_acids": "DD"},
        {"amino_acids": "X"},
        {"amino_acids": "de"},
    ],
)
def test_proximity_bias_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError, match=r"require|must be"):
        design.ResidueProximityBias(**({"target_row": 1, "beta": 1} | kwargs))


def test_sidechain_context_preserves_shuffled_owners_and_excludes_ligands():
    class SidechainProbe(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(sidechain_context=True)

    model, feats = prepared()
    owner = feats["atom_to_token"].argmax(-1)
    backbone_kind = feats["atom_backbone_feat"].argmax(-1)
    names = np.asarray([("N", "CA", "C", "O")[int(k) - 1] for k in backbone_kind], dtype="U4")
    anchor = np.flatnonzero(owner == 1)[0]
    sugar = np.flatnonzero(owner == 3)[0]
    names[[anchor, sugar]] = "ND1"
    feats["mol_type"] = np.array([0, 0, 0, 3, 3, 0])
    feats["ref_element"] = np.eye(119)[np.full(24, 7)]
    feats["ref_atom_name_chars"] = np.eye(64)[
        np.asarray([[ord(c) - 32 for c in name.ljust(4)] for name in names], dtype=int)
    ]
    loss = design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=SidechainProbe())
    f, trunk = loss.trunk(jnp.full((2, 20), 0.05), key=jax.random.key(0))
    coords = jnp.arange(72, dtype=jnp.float32).reshape(24, 3)
    output = loss.model_output(f, trunk, coordinates=coords)
    validate_output(output, loss.terms.requirements, check_values=True)
    assert output.sidechain_context is not None
    np.testing.assert_array_equal(output.sidechain_context.residue_rows, owner)
    np.testing.assert_array_equal(output.sidechain_context.coordinates, coords)
    expected = np.zeros(24, bool)
    expected[anchor] = True
    np.testing.assert_array_equal(output.sidechain_context.mask, expected)
