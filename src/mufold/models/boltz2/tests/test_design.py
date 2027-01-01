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
    batch_value_and_grad,
    validate_output,
)
from mufold.models.boltz2.design import sequence_features
from mufold.models.boltz2.model.boltz2 import TrunkOutput
from mufold.models.boltz2.model.pairformer import PairformerModule
from mufold.models.boltz2.model.trunk import MSAModule, trunk_forward
from mufold.models.mpnn.design import InverseFoldingSequenceRecovery
from mufold.models.mpnn.model import MPNN
from mufold.nn.precision import cast, compute_dtype


class TinyModel(eqx.Module):
    weights: jax.Array
    structure_module: None = None

    def trunk(self, feats, **kw):
        s = feats["res_type"] @ self.weights
        z = s[:, None, :] + s[None, :, :]
        return TrunkOutput(s, s, z, z, z)

    def distogram_module(self, z):
        return z[:, :, None, :]

    def score_context(self, feats, trunk):
        return trunk.s.mean()

    def confidence(self, feats, trunk, coords, **kw):
        n = trunk.s.shape[0]
        assert "conf_chain_ids" in feats
        return {
            "plddt": jax.nn.sigmoid(trunk.s.mean(-1))[None],
            "pae": jnp.ones((1, n, n)),
            "pae_logits": jnp.zeros((1, n, n, 64)),
            "pde": jax.nn.softplus(trunk.z.mean(-1))[None],
        }


def prepared_synthetic():
    n, ids = 6, jnp.array([[2, 3, 4, 5, 6, 0]])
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
    return TinyModel(jax.random.normal(jax.random.key(8), (33, 64))), feats


def test_sequence_features_soft_msa_and_pairformer_remat():
    ids = jnp.array([[2, 3, 4, 5, 6, 7], [1, 1, 1, 8, 9, 10]])
    f = {
        "msa": ids,
        "res_type": jax.nn.one_hot(ids[0], 33),
        "profile": jax.nn.one_hot(ids, 33).mean(0),
        "has_deletion": jnp.zeros_like(ids),
        "deletion_value": jnp.zeros_like(ids),
        "msa_paired": jnp.ones_like(ids),
    }
    p = jnp.full((3, 20), 0.05)
    out = sequence_features(f, p, jnp.arange(3))
    np.testing.assert_allclose(out["profile"], out["msa_probabilities"].mean(0), atol=1e-7)
    np.testing.assert_array_equal(out["res_type"][3:], f["res_type"][3:])
    np.testing.assert_array_equal(out["msa_probabilities"][1], jax.nn.one_hot(f["msa"][1], 33))
    np.testing.assert_allclose(out["res_type"].sum(-1), 1, atol=2e-7)

    msa_mod, emb = MSAModule(8, 8, 8, 1, 4, 2, key=jax.random.key(1)), jnp.zeros((6, 8))
    hard = msa_mod.embed(emb, f)
    np.testing.assert_allclose(hard, msa_mod.embed(emb, f | {"msa_probabilities": jax.nn.one_hot(ids, 33)}), atol=1e-6)
    probe = jax.random.normal(jax.random.key(2), hard.shape)
    scalar = lambda q: (msa_mod.embed(emb, sequence_features(f, q, jnp.arange(3))) * probe).sum()  # noqa: E731
    grad = jax.grad(scalar)(p)
    d = jax.random.normal(jax.random.key(3), p.shape)
    d -= d.mean(-1, keepdims=True)
    np.testing.assert_allclose(
        (grad * d).sum(), (scalar(p + 1e-3 * d) - scalar(p - 1e-3 * d)) / 2e-3, rtol=2e-3, atol=2e-4
    )
    assert float(jnp.linalg.norm(grad)) > 1e-3

    pf = PairformerModule(8, 8, 2, 2, 4, 2, key=jax.random.key(4))
    s, z = jax.random.normal(jax.random.key(5), (5, 8)), jax.random.normal(jax.random.key(6), (5, 5, 8))

    def pf_fn(s_, z_, remat):
        a, b = pf(s_, z_, jnp.ones(5), jnp.ones((5, 5)), kernel="xla", remat=remat)
        return (a * a).sum() + (b * b).sum()

    run = eqx.filter_jit(jax.value_and_grad(pf_fn, argnums=(0, 1)))
    for a, b in zip(jax.tree.leaves(run(s, z, False)), jax.tree.leaves(run(s, z, True)), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


def test_trunk_precision_scoping_and_stopped_recycling(monkeypatch):
    class PrecModel(TinyModel):
        def trunk(self, feats, **kw):
            x, w = cast(feats["res_type"], self.weights)
            s = x @ w
            z = s[:, None, :] + s[None, :, :]
            return TrunkOutput(s, s, z, z, z)

        def distogram_module(self, z):
            assert compute_dtype() is None
            assert z.dtype == jnp.float32
            return z[:, :, None, :] * 1.001

    model, feats = prepared_synthetic()
    args: tuple[Any, ...] = (PrecModel(model.weights), feats, np.array([2, 0]))
    l_fp, l_bf = (
        design.BoltzDesignLoss(*args, output_loss=BinderTargetContact(), trunk_precision=p) for p in ("fp32", "bf16")
    )
    seq = jax.nn.softmax(jax.random.normal(jax.random.key(4), (2, 20)), axis=-1)

    @eqx.filter_jit
    def ev(loss, p):
        def sc(q):
            f, t = loss.trunk(q, key=jax.random.key(0))
            assert f["res_type"].dtype == jnp.float32
            assert t.s_inputs.dtype == t.s.dtype == t.relpos.dtype == t.pdistogram.dtype == jnp.float32
            expected_z = jnp.bfloat16 if (loss.trunk_precision == "bf16" and loss.remat) else jnp.float32
            assert t.z.dtype == expected_z
            assert compute_dtype() is None
            return jnp.square(t.pdistogram).mean(), t.z

        return jax.value_and_grad(sc, has_aux=True)(p)

    fp, bf, rep = ev(l_fp, seq), ev(l_bf, seq), ev(l_fp, seq)
    for a, b in zip(jax.tree.leaves(fp), jax.tree.leaves(rep), strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(fp[0][1], bf[0][1])
    assert jnp.isfinite(bf[1]).all()
    assert jnp.linalg.norm(bf[1]) > 0
    l_bf_noremat = design.BoltzDesignLoss(*args, output_loss=BinderTargetContact(), trunk_precision="bf16", remat=False)
    ev(l_bf_noremat, seq)
    assert all(a.dtype == jnp.float32 for a in jax.tree.leaves(l_bf.model))
    with pytest.raises(ValueError, match="unknown precision"):
        design.BoltzDesignLoss(*args, output_loss=BinderTargetContact(), trunk_precision="invalid")  # ty: ignore[invalid-argument-type]
    monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    for backend, expected in (("gpu", "bf16"), ("mps", "bf16"), ("cpu", "fp32")):
        monkeypatch.setattr(jax, "default_backend", lambda b=backend: b)
        assert design.BoltzDesignLoss(*args, output_loss=BinderTargetContact()).trunk_precision == expected

    rec_m = SimpleNamespace(
        template_module=None,
        s_norm=lambda x: x,
        z_norm=lambda x: x,
        s_recycle=lambda x: 2 * x,
        z_recycle=lambda x: x,
        msa_module=lambda z, *a, **kw: jnp.zeros_like(z),
        pairformer_module=lambda s, z, *a, **kw: (s, z),
    )
    rf = {"token_pad_mask": jnp.ones(2), "msa_mask": jnp.ones((1, 2))}

    def rec(x, stop):
        return trunk_forward(
            rec_m, x, x, jnp.zeros((2, 2, 1)), rf, recycling_steps=2, templates=False, stop_recycling_gradient=stop
        )[0].sum()

    (v_f, g_f), (v_s, g_s) = (
        jax.value_and_grad(rec)(jnp.ones((2, 1)), False),
        jax.value_and_grad(rec)(jnp.ones((2, 1)), True),
    )
    np.testing.assert_allclose(v_f, v_s)
    np.testing.assert_array_equal(g_f, 7)
    np.testing.assert_array_equal(g_s, 1)


def test_boltz_design_compacts_features():
    model, feats = prepared_synthetic()
    n = feats["token_pad_mask"].shape[0]
    n_atom = feats["atom_pad_mask"].shape[0]
    feats = feats | {
        "atom_to_token": feats["atom_to_token"] * feats["atom_pad_mask"][:, None],
        "r_set_to_rep_atom": np.zeros((n, n_atom), np.float32),
        "token_to_center_atom": np.zeros((n, n_atom), np.float32),
        "token_to_rep_atom": np.eye(n_atom, dtype=np.float32)[:n] * feats["token_pad_mask"][:, None],
    }
    loss = design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BinderTargetContact())
    assert "r_set_to_rep_atom" not in loss.features
    assert "token_to_center_atom" not in loss.features
    assert loss.features["atom_to_token"].ndim == 1
    assert loss.features["atom_to_token"].dtype == jnp.int32
    assert loss.features["token_to_rep_atom"].ndim == 1
    assert loss.features["token_to_rep_atom"].dtype == jnp.int32
    assert "token_atom_index" in loss.features
    assert "token_atom_mask" in loss.features
    assert loss.features["msa"].dtype == jnp.int8


def test_pool_uses_prepared_contact_members_for_backbone_and_confidence(monkeypatch):
    class BBMetric(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(backbone=True)

        def __call__(self, seq, out, *, key):
            v = out.backbone_coordinates.mean()
            return v, {"backbone_mean": v}

    class ConfProbe(OutputLoss):
        @property
        def requires_confidence(self):
            return True

        def __call__(self, seq, out, *, key):
            return -out.plddt_token[out.binder_rows].mean(), {"pae_bins": out.pae_bins}

    model, feats = prepared_synthetic()
    calls = []
    monkeypatch.setattr(design, "sample", lambda m, ctx, cfg, **kw: (calls.append(1), jnp.zeros((1, 24, 3)) + ctx)[1])
    policies = (GradientPolicy(), GradientPolicy(stop_recycling_gradient=False))
    members = [
        design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=BinderTargetContact(), gradients=p)
        for p in policies
    ]
    loss = PooledDistogramLoss(members, names=("a", "b"), output_loss=BinderTargetContact() + BBMetric() + ConfProbe())
    for orig, ready, pol in zip(members, loss.members, policies, strict=True):
        assert ready is orig
        assert ready.gradients == pol
        assert {"conf_chain_ids", "conf_frame_key", "conf_frame_atom", "conf_frame_index"} <= ready.features.keys()
    assert "conf_chain_ids" not in feats
    (val, aux), grad = jax.value_and_grad(lambda p: loss.evaluate_one(p, key=jax.random.key(4)), has_aux=True)(
        jnp.full((2, 20), 0.05)
    )
    assert calls == [1, 1]
    assert np.isfinite(val)
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0
    assert set(aux["structure"]) == {"1", "2"}


def test_ligand_recovery_and_sidechain_context_with_shuffled_owners(monkeypatch):
    import mufold.models.mpnn.design as mpnn_design

    class SugarProbe(OutputLoss):
        @property
        def requirements(self):
            return OutputRequirements(ligand_context=True, sidechain_context=True)

        def __call__(self, seq, out, *, key):
            return jnp.array(0.0), {
                "sugar_coordinates": out.ligand_context.coordinates,
                "elements": out.ligand_context.atomic_numbers,
            }

    model, feats = prepared_synthetic()
    owner = feats["atom_to_token"].argmax(-1)
    names = np.asarray([("N", "CA", "C", "O")[int(k) - 1] for k in feats["atom_backbone_feat"].argmax(-1)], dtype="U4")
    anchor = np.flatnonzero(owner == 1)[0]
    feats["mol_type"] = np.array([0, 0, 0, 3, 3, 0])
    sugars = np.array([np.flatnonzero(owner == t)[0] for t in (3, 4)])
    names[[anchor, sugars[0]]] = "ND1"
    lig_rows = np.isin(owner, (3, 4))
    feats["atom_pad_mask"][lig_rows] = 0
    feats["atom_pad_mask"][sugars] = 1
    feats["atom_backbone_feat"][lig_rows] = np.eye(5)[0]
    nums = np.full(24, 7)
    nums[sugars] = (6, 8)
    feats["ref_element"] = np.eye(119)[nums]
    feats["ref_atom_name_chars"] = np.eye(64)[np.asarray([[ord(c) - 32 for c in nm.ljust(4)] for nm in names], int)]
    lidx = np.sort(sugars)
    coords = jnp.zeros((2, 24, 3)).at[1, lidx, 0].set(2.0)
    monkeypatch.setattr(design, "sample", lambda *a, **kw: coords)
    monkeypatch.setattr(
        mpnn_design, "_encode", lambda p, x, am, m, ri, ai, k, lx, lt, lm: (jnp.sum(lx[:, 0] * (lt == 8) * lm),)
    )
    monkeypatch.setattr(
        mpnn_design, "decode_parallel", lambda p, enc, seq, *a: jnp.zeros_like(seq).at[:, 3].set(enc[0])
    )
    rec = InverseFoldingSequenceRecovery(
        MPNN("ligand_mpnn", {}), bias=jnp.zeros((2, 20)).at[:, 0].set(1), temp=0, num_samples=2, jacobi_iterations=2
    )
    loss = design.BoltzDesignLoss(model, feats, np.array([2, 0]), output_loss=rec + SugarProbe(), num_samples=2)
    p = jax.nn.one_hot(jnp.zeros((1, 2), jnp.int32), 20)
    (vals, aux), grad = batch_value_and_grad(loss, p, jax.random.split(jax.random.key(0), 1))
    np.testing.assert_allclose(vals, [-0.5])
    np.testing.assert_array_equal(aux["samples"]["1"]["sugar_coordinates"][0], coords[:, lidx])
    np.testing.assert_array_equal(aux["samples"]["1"]["elements"][0], np.tile(nums[lidx], (2, 1)))
    np.testing.assert_allclose(grad, jnp.zeros_like(p).at[:, :, jnp.array([0, 3])].set(-0.25))
    out = loss.model_output(*loss.trunk(p[0], key=jax.random.key(0)), coordinates=coords[0])
    validate_output(out, loss.terms.requirements, check_values=True)
    assert out.backbone_mask is not None
    assert not out.backbone_mask[3:].any()
    assert out.backbone_mask[:3].all()
    assert out.sidechain_context is not None
    np.testing.assert_array_equal(out.sidechain_context.residue_rows, owner)
    exp_sc = np.zeros(24, bool)
    exp_sc[anchor] = True
    np.testing.assert_array_equal(out.sidechain_context.mask, exp_sc)

    bad = prepared_synthetic()[1]
    bad["mol_type"] = np.array([0, 0, 0, 3, 3, 0])
    bad["atom_pad_mask"][np.flatnonzero(bad["atom_to_token"].argmax(-1) == 1)[0]] = 0
    with pytest.raises(ValueError, match="N, CA, C, O"):
        design.BoltzDesignLoss(model, bad, np.array([2, 0]), output_loss=SugarProbe())
