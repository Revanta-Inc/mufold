import functools
import re
from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Modification, Protein
from mufold.design import (
    BinderTargetContact,
    BinderTargetPAE,
    ESMFoldInterContact,
    HelixLoss,
    IPTMLoss,
    LigandContext,
    PLDDTLoss,
    WithinBinderContact,
    batch_value_and_grad,
    batched_simplex_APGM,
)
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.validation import check_native_parity
from mufold.models.esmc.model import EsmcModel
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.design import (
    CachedFixedLm,
    ESMFold2DesignLoss,
    distogram_bin_centers,
    distogram_boundaries,
    pae_bin_centers,
)
from mufold.models.esmfold2.design_features import (
    ESM_IDS,
    ESMFold2DesignFeatures,
    binder_rows_of_chain,
    build_atom_templates,
)
from mufold.models.esmfold2.model.heads import intra_token_index
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, random_lm_states, tiny_model
from mufold.nn.recycling import RecyclingState
from mufold.tests._fixtures import highest_precision as highest_precision
from mufold.tests._helpers import (
    one_hot_sequence,
    randomize_tree,
    record_token_shapes,
    relative_deviation,
    soft_probabilities,
)

pytestmark = fx_.needs_ccd_store
K0 = jax.random.key(0)


@functools.cache
def design_model(kind: str, **changes):
    return randomize_tree(tiny_model(kind, esmc=True, **changes), jax.random.key(3), scale=0.1, only_zeros=True)


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates(CCD_STORE)


def _oh(seq: str) -> jax.Array:
    return jnp.asarray(one_hot_sequence(seq), dtype=jnp.float32)


def _job(binder="WARCK", target="DCEN", *, ligand: str | None = "EDO", bf=False, **opts):
    pair = [Protein(binder, ids="B", **opts), Protein(target, ids="T")]
    pair = pair if bf else pair[::-1]
    return features_for_job(Assembly((*pair, *((Ligand(ligand, ids="L"),) if ligand else ()))), ccd=CCD_STORE)


def _df(templates, binder="WARCK", **opts):
    base = _job("G" * len(binder), **opts)
    return ESMFold2DesignFeatures(base, binder_rows_of_chain(base, "B"), templates=templates)


@pytest.fixture(scope="module")
def features(templates):
    return _df(templates)


def test_binder_rows_static_atoms_and_esmc_soft_inputs(templates, features):
    prep = _job("WARCK", bf=True)
    np.testing.assert_array_equal(binder_rows_of_chain(prep, "B"), np.arange(5))
    np.testing.assert_array_equal(binder_rows_of_chain(prep, "T"), np.arange(5, 9))
    with pytest.raises(KeyError, match="no chain"):
        binder_rows_of_chain(prep, "Z")

    protein = np.asarray(_job("G" * 5).features["mol_type"]) == 0
    np.testing.assert_array_equal(np.asarray(features.backbone_mask).all(-1), protein)
    np.testing.assert_array_equal(features.ligand_atomic_numbers, [6, 8, 6, 8])
    assert len(features.ligand_atoms) == int((~protein).sum())

    for bf in (False, True):
        df, exp = _df(templates, "WARCK", bf=bf), lm_inputs(_job("WARCK", bf=bf).features)
        np.testing.assert_array_equal(df.lm_tokens(_oh("WARCK"), soft=False), exp.lm_input_ids)
        toks = np.asarray(df.lm_tokens(_oh("WARCK")))
        np.testing.assert_array_equal(toks.argmax(-1), exp.lm_input_ids)
        np.testing.assert_array_equal(toks.sum(-1), 1)
        p = soft_probabilities("WARCK")
        soft = np.asarray(df.lm_tokens(p))
        np.testing.assert_allclose(soft[np.asarray(df.lm_binder_positions)][:, list(ESM_IDS)], p)
        assert soft[0].argmax() == 0
        assert soft[-1].argmax() == 2


@pytest.mark.parametrize(("kind", "bf"), [("experimental", False), ("release", True)])
def test_native_sampler_and_score_match_models_own_path(templates, kind, bf):
    model, df, nat = design_model(kind), _df(templates, "WARCK", bf=bf), _job("WARCK", bf=bf)
    terms = PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    loss = ESMFold2DesignLoss(
        model, df, output_loss=terms, recycling_steps=1, sampling_steps=2, lm_dropout=0.3, kernel="xla"
    )
    fkey, skey, _ = loss.evaluation.keys(jax.random.key(11))
    f, inp, z = eqx.filter_jit(lambda m, p: m.trunk(p, key=fkey))(loss, _oh("WARCK"))
    real, nf = np.asarray(f["atom_attention_mask"]), {k: jnp.asarray(v) for k, v in nat.features.items()}
    layout = np.flatnonzero(real)
    sched = model.structure_head.schedule(loss.sampling_steps)
    draws = draw_sampler_noise(skey, sched.num_steps, df.atom_capacity, loss.num_samples)

    def to_nat(a, axis):
        pad = [(0, 0)] * a.ndim
        pad[axis] = (0, nat.n_allocated_atom - nat.n_atom)
        return jnp.pad(jnp.take(a, layout, axis=axis), pad)

    ndraws = draws._replace(init_noise=to_nat(draws.init_noise, 1), noise=to_nat(draws.noise, 2))
    ours, theirs = eqx.filter_jit(
        lambda m: (m.sample((f, inp, z), key=skey), m.model.sample_structures(nf, inp, z, sched, ndraws))
    )(loss)
    np.testing.assert_array_equal(np.asarray(ours)[:, ~real], 0)
    assert relative_deviation(ours[:, layout], theirs[:, : nat.n_atom]) < 5e-5

    coords = jnp.where(real[:, None], jnp.zeros((df.atom_capacity, 3)).at[layout].set(theirs[0, : nat.n_atom]), 1000.0)
    reqs = terms.requirements | OutputRequirements(backbone=True, plddt_ca=True, plddt_contact_rep=True)
    intra = jnp.asarray(intra_token_index(np.asarray(nat.features["atom_to_token"])))
    out, exp = eqx.filter_jit(
        lambda m: (
            m.output((f, inp, z), coords, requirements=reqs),
            m.model.score(nf, inp, z, theirs[:1], intra, kernel="xla"),
        )
    )(loss)
    validate_output(out, reqs, check_values=True)
    check_native_parity(
        out.plddt_contact_rep,
        np.asarray(exp["plddt_per_atom"][0])[np.asarray(nat.features["distogram_atom_idx"])],
        rtol=1e-4,
        atol=5e-5,
    )
    check_native_parity((out.pae, out.pae_logits), (exp["pae"][0], exp["pae_logits"][0]), rtol=1e-4, atol=5e-5)


def test_distogram_bins_cutoffs_and_fast_variant(features):
    exp, rel = design_model("experimental"), design_model("release")
    loss = ESMFold2DesignLoss(exp, features, output_loss=BinderTargetContact())
    st = loss.trunk(soft_probabilities("WARCK"), key=K0)
    out = loss.output(st, None, requirements=OutputRequirements(distogram=True))
    np.testing.assert_array_equal(out.distogram_logits, exp.distogram(st[2]))
    np.testing.assert_array_equal(out.distogram_bins, distogram_bin_centers("experimental", 12))
    edges = np.concatenate([[1.0], np.linspace(2.0, 52.0, 127), [57.0]])
    np.testing.assert_allclose(distogram_bin_centers("experimental", 128), (edges[:-1] + edges[1:]) / 2, rtol=1e-6)
    np.testing.assert_allclose(pae_bin_centers(64), np.arange(0.25, 32.0, 0.5))

    last = float(distogram_boundaries("release", 12)[-1])
    for bad in (
        ESMFoldInterContact(),
        BinderTargetContact(contact_distance=last + 0.1),
        BinderTargetContact() + 0.5 * HelixLoss(max_distance=25.0),
    ):
        with pytest.raises(ValueError, match=re.escape(f"{last:g}")):
            ESMFold2DesignLoss(rel, features, output_loss=bad)
    ESMFold2DesignLoss(rel, features, output_loss=ESMFoldInterContact(contact_distance=20.0))
    ESMFold2DesignLoss(exp, features, output_loss=ESMFoldInterContact())
    with pytest.raises(ValueError, match="52"):
        ESMFold2DesignLoss(exp, features, output_loss=BinderTargetContact(contact_distance=53.0))

    fast = design_model(
        "experimental", disable_msa_features=True, msa_encoder=replace(exp.config.msa_encoder, enabled=False)
    )
    floss = ESMFold2DesignLoss(
        fast, features, output_loss=BinderTargetContact() + 0.2 * WithinBinderContact(), kernel="xla"
    )
    assert not floss.soft_msa
    p = soft_probabilities("WARCK")
    _, inp, _ = floss.trunk(p, key=K0)
    assert not np.asarray(inp.s_inputs)[:, -34:].any()
    assert np.asarray(inp.s_inputs)[:, -67:-34].any()
    grad = batch_value_and_grad(floss, p[None], jax.random.split(K0, 1))[1]
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0


def test_esmc_soft_hard_bfloat16_lm_dropout_and_detached_carry(features, on_cpu):
    exp, rel = design_model("experimental"), design_model("release")
    kw: dict[str, Any] = {
        "output_loss": BinderTargetContact() + WithinBinderContact(),
        "lm_dropout": 0.3,
        "kernel": "xla",
    }
    soft, hard = (
        ESMFold2DesignLoss(exp, features, lm_input="soft", **kw),
        ESMFold2DesignLoss(exp, features, lm_input="hard", **kw),
    )
    p, key = _oh("WARCK"), jax.random.key(2)
    fwd = eqx.filter_jit(lambda m, q: m.trunk(q, key=key)[2])
    np.testing.assert_allclose(fwd(soft, p), fwd(hard, p), rtol=1e-6, atol=1e-6)

    class Detached(ESMFold2DesignLoss):
        __init__ = ESMFold2DesignLoss.__init__

        def language_model_states(self, sequence):
            return jax.lax.stop_gradient(super().language_model_states(sequence))

    keys = jax.random.split(key, 1)
    g_soft, g_hard = batch_value_and_grad(soft, p[None], keys)[1], batch_value_and_grad(hard, p[None], keys)[1]
    np.testing.assert_allclose(
        g_hard,
        batch_value_and_grad(Detached(exp, features, lm_input="soft", **kw), p[None], keys)[1],
        rtol=1e-5,
        atol=1e-7,
    )
    assert float(jnp.linalg.norm(g_soft - g_hard)) > 0.1 * float(jnp.linalg.norm(g_soft))

    bf = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, exp.esmc)
    args = (bf, features.lm_input_ids, features.lm_sequence_id, features.token_lm_index)
    s_bf, h_bf = (
        lm_hidden_states(*args, soft_tokens=features.lm_tokens(p)),
        lm_hidden_states(bf, features.lm_tokens(p, soft=False), *args[2:]),
    )
    assert s_bf.dtype == h_bf.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(s_bf, np.float32), np.asarray(h_bf, np.float32))

    run_k = eqx.filter_jit(lambda m, k: m.trunk(soft_probabilities("WARCK"), key=k)[2])
    drop = ESMFold2DesignLoss(exp, features, output_loss=PLDDTLoss(), lm_dropout=0.5, kernel="xla")
    np.testing.assert_array_equal(run_k(drop, K0), run_k(drop, K0))
    assert not np.allclose(run_k(drop, K0), run_k(drop, jax.random.key(1)))
    np.testing.assert_array_equal(
        run_k(ESMFold2DesignLoss(exp, features, output_loss=PLDDTLoss(), lm_dropout=None, kernel="xla"), K0),
        run_k(ESMFold2DesignLoss(exp, features, output_loss=PLDDTLoss(), lm_dropout=0.3, kernel="xla"), K0),
    )

    manual = eqx.tree_at(lambda m: m.pair_loop_proj, exp, [eqx.nn.Lambda(jax.lax.stop_gradient), *exp.pair_loop_proj])
    rkw: dict[str, Any] = {
        "output_loss": BinderTargetContact() + 0.2 * WithinBinderContact(),
        "recycling_steps": 2,
        "lm_dropout": 0.3,
        "kernel": "xla",
        "remat": False,
    }
    x, k0s = soft_probabilities("WARCK")[None], jax.random.split(K0, 1)
    (v1, _), g1 = batch_value_and_grad(ESMFold2DesignLoss(exp, features, stop_recycling_gradient=True, **rkw), x, k0s)
    (v2, _), g2 = batch_value_and_grad(
        ESMFold2DesignLoss(manual, features, stop_recycling_gradient=False, **rkw), x, k0s
    )
    np.testing.assert_allclose(v1, v2, rtol=1e-6)
    np.testing.assert_allclose(g1, g2, rtol=1e-5, atol=1e-7)

    coords = 5.0 * jax.random.normal(jax.random.key(42), (1, features.atom_capacity, 3))
    rgrad = eqx.filter_jit(
        lambda m, q: jax.value_and_grad(lambda u: m.evaluate_one(u, key=K0, coordinates=coords)[0])(q)
    )
    (vs, gs), (vf, gf) = (
        rgrad(
            ESMFold2DesignLoss(
                rel,
                features,
                output_loss=PLDDTLoss() + BinderTargetPAE(),
                recycling_steps=2,
                stop_recycling_gradient=s,
                lm_dropout=0.3,
                kernel="xla",
            ),
            x[0],
        )
        for s in (True, False)
    )
    np.testing.assert_allclose(vs, vf, rtol=1e-6)
    assert float(jnp.linalg.norm(gs)) > 0
    assert not np.allclose(gs, gf, rtol=1e-3, atol=1e-7)


def test_invalid_options_binders_and_modified_target_support(templates, features):
    exp = design_model("experimental")
    for kw, msg in (
        ({"plddt_token_atom": "token"}, "plddt_token_atom"),
        ({"lm_input": "argmax"}, "lm_input"),
        ({"lm_dropout": 1.0}, "lm_dropout"),
        ({"lm_grad_scale": -0.1}, "lm_grad_scale"),
        ({"lm_grad_scale": float("nan")}, "lm_grad_scale"),
        ({"lm_grad_scale": True}, "lm_grad_scale"),
        ({"target_rows": np.arange(3, 8)}, "disjoint"),
    ):
        with pytest.raises(ValueError, match=msg):
            ESMFold2DesignLoss(exp, features, output_loss=PLDDTLoss(), **kw)
    with pytest.raises(ValueError, match="ESM-C"):
        ESMFold2DesignLoss(
            eqx.tree_at(lambda m: m.esmc, exp, None, is_leaf=lambda x: x is None), features, output_loss=PLDDTLoss()
        )

    prep, unk, mod = _job("GGGGG"), _job("GXGGG"), _job("GGGGG", modifications=[Modification(3, "SEP")])
    rows = binder_rows_of_chain(prep, "B")
    deep = replace(prep, features={**prep.features, "msa": np.tile(np.asarray(prep.features["res_type"]), (3, 1))})
    same = features_for_job(Assembly((Protein("DCEN", ids="B"), Protein("DCEN", ids="T"))), ccd=CCD_STORE)
    for bj, br, msg in (
        (prep, rows[:3], "complete chain"),
        (unk, binder_rows_of_chain(unk, "B"), "standard amino acids"),
        (mod, binder_rows_of_chain(mod, "B"), r"standard amino acids|one token per residue"),
        (same, np.arange(4), "entity"),
        (deep, rows, "depth-one"),
    ):
        with pytest.raises(ValueError, match=msg):
            ESMFold2DesignFeatures(bj, br, templates=templates)
    with pytest.raises(ValueError, match="L_design"):
        features(jnp.ones((4, 20)) / 20)

    bare = _df(templates, ligand=None)
    bloss = ESMFold2DesignLoss(exp, bare, output_loss=PLDDTLoss(), kernel="xla")
    bout = bloss.output(
        bloss.trunk(soft_probabilities("WARCK"), key=K0),
        jnp.zeros((bare.atom_capacity, 3)),
        requirements=OutputRequirements(ligand_context=True),
    )
    assert isinstance(bout.ligand_context, LigandContext)
    assert bout.ligand_context.coordinates.shape == (0, 3)

    mt = features_for_job(
        Assembly((Protein("GGGGG", ids="B"), Protein("DSEN", ids="T", modifications=[Modification(2, "SEP")]))),
        ccd=CCD_STORE,
    )
    mdf = ESMFold2DesignFeatures(mt, np.arange(5), templates=templates)
    assert np.asarray(mdf.backbone_mask).all(-1).sum() == 8
    assert len(mdf.ligand_atoms) > 0
    mloss = ESMFold2DesignLoss(exp, mdf, output_loss=PLDDTLoss(), kernel="xla")
    reqs = OutputRequirements(backbone=True, ligand_context=True, plddt_token=True)
    validate_output(
        mloss.output(
            mloss.trunk(soft_probabilities("WARCK"), key=K0), jnp.zeros((mdf.atom_capacity, 3)), requirements=reqs
        ),
        reqs,
        check_values=True,
    )


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_trunk_with_state_continuation_parcae_init_and_bf16(kind):
    prep = _job("WARCK", unpaired_msa=">q\nWARCK\n>a\nWARAK\n>b\nWGRCK\n")
    f, model, n = {k: jnp.asarray(v) for k, v in prep.features.items()}, design_model(kind), prep.n_token
    hidden, inp = random_lm_states(n), model.embed_inputs(f)
    draws = model.draw_trunk(jax.random.key(4), n, msa_depth=f["msa"].shape[0], num_loops=3, lm_dropout=0.3)

    def slice_d(d, a, b):
        return d._replace(
            parcae_init=d.parcae_init if a == 0 else None,
            lm_dropout_keys=None if d.lm_dropout_keys is None else d.lm_dropout_keys[a:b],
            msa_row_indices=None if d.msa_row_indices is None else d.msa_row_indices[a:b],
        )

    run = eqx.filter_jit(
        lambda m, d, loops, init=None, prec="fp32": m.trunk_with_state(
            f, inp, hidden, d, num_loops=loops, lm_dropout=0.3, kernel="xla", initial_state=init, precision=prec
        )
    )
    z_full, full = run(model, draws, 3)
    z_rest, rest = run(model, slice_d(draws, 2, 4), 1, run(model, slice_d(draws, 0, 2), 1)[1])
    assert full.s is None
    assert full.z.dtype == z_full.dtype == jnp.float32
    assert relative_deviation(z_rest, z_full) < 1e-4
    assert relative_deviation(rest.z, full.z) < 1e-4
    if kind == "release":
        assert float(jnp.abs(full.z - z_full).max()) > 1e-2
        d1 = model.draw_trunk(jax.random.key(9), n, msa_depth=3, num_loops=1)
        own = model.trunk(f, inp, hidden, d1, num_loops=1, lm_dropout=0.3, kernel="xla")
        given = model.trunk(
            f,
            inp,
            hidden,
            d1._replace(parcae_init=None),
            num_loops=1,
            lm_dropout=0.3,
            kernel="xla",
            initial_state=RecyclingState(None, d1.parcae_init),
        )
        assert relative_deviation(given, own) < 1e-4
        with pytest.raises(ValueError, match="parcae_init"):
            model.trunk(f, inp, hidden, d1._replace(parcae_init=None), num_loops=1, lm_dropout=0.3, kernel="xla")
    else:
        np.testing.assert_array_equal(full.z, z_full)
        d1 = model.draw_trunk(jax.random.key(4), n, msa_depth=3, num_loops=1, lm_dropout=0.3)
        assert (
            relative_deviation(
                model.trunk(
                    f,
                    inp,
                    hidden,
                    d1,
                    num_loops=1,
                    lm_dropout=0.3,
                    kernel="xla",
                    initial_state=RecyclingState(None, jnp.zeros_like(inp.z_init)),
                ),
                model.trunk(f, inp, hidden, d1, num_loops=1, lm_dropout=0.3, kernel="xla"),
            )
            < 1e-4
        )

    _, full_bf = run(model, draws, 3, prec="bf16")
    _, first_bf = run(model, slice_d(draws, 0, 2), 1, prec="bf16")
    z_bf, rest_bf = run(model, slice_d(draws, 2, 4), 1, first_bf, prec="bf16")
    assert full_bf.z.dtype == first_bf.z.dtype == z_bf.dtype == jnp.float32
    assert relative_deviation(rest_bf.z, full_bf.z) < 1e-2

    z0, d0 = jnp.zeros_like(inp.z_init), model.draw_trunk(jax.random.key(4), n, msa_depth=3, num_loops=0)
    for bad, msg in (
        (RecyclingState(jnp.zeros((n, 32)), z0), "single representation"),
        (RecyclingState(None, z0[:-1]), "initial_state has shape"),
    ):
        with pytest.raises(ValueError, match=msg):
            model.trunk(f, inp, hidden, d0, num_loops=0, initial_state=bad)


@pytest.mark.slow
def test_released_experimental_checkpoint_gives_a_gradient_and_apgm_descends(weights_root):
    loss = ESMFold2DesignLoss(
        fx_.released_model(weights_root),
        fx_.released_binder(weights_root, 8, "MKTAYIAKQRQI"),
        output_loss=2 * BinderTargetContact() + WithinBinderContact(),
    )
    x = jax.nn.softmax(0.5 * jax.random.gumbel(K0, (1, 8, 20)), axis=-1)
    (value, _), grad = batch_value_and_grad(loss, x, jax.random.split(K0, 1))
    assert np.isfinite(value).all()
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0
    _, best, losses = batched_simplex_APGM(
        loss_function=loss, x=x, n_steps=4, stepsize=0.1, key=K0, trajectory_fn=lambda m, _: float(m["loss"][0])
    )
    assert np.isfinite(losses).all()
    assert min(losses[1:]) < losses[0]
    assert losses[-1] < losses[0]
    assert best.shape == x.shape


def test_esmc_straight_through_grad_scale_fp32_compute_and_default_dropout(features, on_cpu):
    exp = design_model("experimental")
    assert ESMFold2DesignLoss(exp, features, output_loss=PLDDTLoss(), kernel="xla").lm_dropout is None

    kw: dict[str, Any] = {
        "output_loss": BinderTargetContact() + WithinBinderContact(),
        "lm_dropout": 0.0,
        "kernel": "xla",
    }
    p_soft = soft_probabilities("WARCK")
    p_hard = _oh("WARCK")
    keys = jax.random.split(jax.random.key(5), 1)

    loss_hard = ESMFold2DesignLoss(exp, features, lm_input="hard", **kw)
    loss_soft = ESMFold2DesignLoss(exp, features, lm_input="soft", **kw)
    loss_st = ESMFold2DesignLoss(exp, features, lm_input="straight_through", **kw)
    loss_st_0 = ESMFold2DesignLoss(exp, features, lm_input="straight_through", lm_grad_scale=0.0, **kw)
    loss_st_01 = ESMFold2DesignLoss(exp, features, lm_input="straight_through", lm_grad_scale=0.1, **kw)

    # Straight-through keeps ESM-C's forward pass on-manifold (identical to hard) even for soft inputs.
    (v_hard, _), g_hard = batch_value_and_grad(loss_hard, p_soft[None], keys)
    (v_st, _), g_st = batch_value_and_grad(loss_st, p_soft[None], keys)
    (v_st_0, _), g_st_0 = batch_value_and_grad(loss_st_0, p_soft[None], keys)
    (v_st_01, _), g_st_01 = batch_value_and_grad(loss_st_01, p_soft[None], keys)
    np.testing.assert_allclose(v_st, v_hard, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_st_0, v_hard, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v_st_01, v_hard, rtol=1e-6, atol=1e-6)

    # lm_grad_scale linearly scales only the ESM-C gradient component.
    np.testing.assert_allclose(g_st_0, g_hard, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(g_st_01, g_hard + 0.1 * (g_st - g_hard), rtol=1e-5, atol=1e-6)
    assert float(jnp.linalg.norm(g_st - g_hard)) > 0.1 * float(jnp.linalg.norm(g_st))

    # At an exact one-hot sequence, straight_through and soft produce identical gradients.
    (_, _), g_soft_oh = batch_value_and_grad(loss_soft, p_hard[None], keys)
    (_, _), g_st_oh = batch_value_and_grad(loss_st, p_hard[None], keys)
    np.testing.assert_allclose(g_st_oh, g_soft_oh, rtol=1e-5, atol=1e-6)

    # Explicit precision="fp32" runs bf16 ESM-C weights in fp32 compute on all backends.
    bf = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, exp.esmc)
    bf_as_fp32 = jax.tree.map(lambda x: x.astype(jnp.float32) if eqx.is_inexact_array(x) else x, bf)
    fp32_from_bf = lm_hidden_states(
        bf,
        features.lm_input_ids,
        features.lm_sequence_id,
        features.token_lm_index,
        soft_tokens=features.lm_tokens(p_soft),
        precision="fp32",
    )
    assert fp32_from_bf.dtype == jnp.float32
    fp32_ref = lm_hidden_states(
        bf_as_fp32,
        features.lm_input_ids,
        features.lm_sequence_id,
        features.token_lm_index,
        soft_tokens=features.lm_tokens(p_soft),
        precision="fp32",
    )
    np.testing.assert_allclose(np.asarray(fp32_from_bf), np.asarray(fp32_ref), rtol=1e-5, atol=1e-5)


def test_fixed_chain_esmc_cache_sandwich_bf16_and_monomer(templates, monkeypatch, on_cpu):
    exp = design_model("experimental")
    calls = record_token_shapes(monkeypatch, EsmcModel)

    def ref_lm(esmc, feats, q, lm_input, precision="fp32"):
        soft = lm_input != "hard"
        toks = feats.lm_tokens(q, soft=soft, straight_through=(lm_input == "straight_through"))
        return lm_hidden_states(
            esmc,
            feats.lm_input_ids if soft else toks,
            feats.lm_sequence_id,
            feats.token_lm_index,
            soft_tokens=toks if soft else None,
            precision="fp32" if soft else precision,
        )

    # Binder sandwiched between two fixed target chains plus a ligand: preserves non-contiguous RoPE positions.
    sandwiched = features_for_job(
        Assembly(
            (Protein("DCEN", ids="T1"), Protein("GGGGG", ids="B"), Protein("MKTA", ids="T2"), Ligand("EDO", ids="L"))
        ),
        ccd=CCD_STORE,
    )
    df = ESMFold2DesignFeatures(sandwiched, binder_rows_of_chain(sandwiched, "B"), templates=templates)
    p_soft = soft_probabilities("WARCK")
    w = jax.random.normal(
        jax.random.key(19), (df.n_tokens, exp.esmc.config.num_hidden_layers + 1, exp.esmc.config.hidden_size)
    )

    calls.clear()
    loss_st = ESMFold2DesignLoss(
        exp, df, output_loss=BinderTargetContact(), lm_input="straight_through", kernel="xla", trunk_precision="fp32"
    )
    assert calls == [(1, 12)]  # T1 (4+2) + T2 (4+2) once in __init__
    calls.clear()
    got_st = loss_st.language_model_states(p_soft)
    assert calls == [(1, 7)]  # B (5+2) only per step
    np.testing.assert_allclose(
        np.asarray(got_st),
        np.asarray(ref_lm(exp.esmc, df, p_soft, "straight_through")),
        rtol=1e-5,
        atol=1e-5,
    )
    g_got = jax.grad(lambda q: (loss_st.language_model_states(q) * w).mean())(p_soft)
    g_ref = jax.grad(lambda q: (ref_lm(exp.esmc, df, q, "straight_through") * w).mean())(p_soft)
    np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-5, atol=1e-5)

    # bf16 ESM-C weights keep exact dtype and parity in both bf16 hard and fp32 soft modes.
    bf_exp = eqx.tree_at(
        lambda m: m.esmc,
        exp,
        jax.tree.map(lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, exp.esmc),
    )
    for lm_input, dtype, tol in (("hard", jnp.bfloat16, 2e-2), ("soft", jnp.float32, 1e-5)):
        loss_bf = ESMFold2DesignLoss(
            bf_exp, df, output_loss=BinderTargetContact(), lm_input=lm_input, kernel="xla", trunk_precision="bf16"
        )
        got_bf = loss_bf.language_model_states(p_soft)
        ref_bf = ref_lm(bf_exp.esmc, df, p_soft, lm_input, precision="bf16")
        assert got_bf.dtype == ref_bf.dtype == dtype
        np.testing.assert_allclose(np.asarray(got_bf, np.float32), np.asarray(ref_bf, np.float32), rtol=tol, atol=tol)

    # Monomer and binder+ligand have no fixed protein chains: __init__ skips ESM-C entirely.
    for comps in ((Protein("GGGGG", ids="B"),), (Protein("GGGGG", ids="B"), Ligand("EDO", ids="L"))):
        job = features_for_job(Assembly(comps), ccd=CCD_STORE)
        solo_df = ESMFold2DesignFeatures(job, binder_rows_of_chain(job, "B"), templates=templates)
        calls.clear()
        solo_loss = ESMFold2DesignLoss(
            exp, solo_df, output_loss=WithinBinderContact(), lm_input="hard", kernel="xla", trunk_precision="fp32"
        )
        assert calls == []
        assert solo_loss.fixed_lm.base_states is None
        got_solo = solo_loss.language_model_states(p_soft)
        assert calls == [(1, 7)]
        np.testing.assert_allclose(
            np.asarray(got_solo), np.asarray(ref_lm(exp.esmc, solo_df, p_soft, "hard")), rtol=1e-5, atol=1e-5
        )

    with pytest.raises(ValueError, match="mutable binder position"):
        CachedFixedLm.build(
            exp.esmc,
            df.lm_input_ids,
            df.lm_sequence_id,
            df.token_lm_index,
            jnp.empty((0,), jnp.int32),
            lm_input="hard",
            precision="fp32",
        )
