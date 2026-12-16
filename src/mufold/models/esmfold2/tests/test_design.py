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
from mufold.alphabet import AMINO_ACIDS
from mufold.design import (
    BinderTargetContact,
    BinderTargetPAE,
    ESMFoldInterContact,
    HelixLoss,
    IPTMLoss,
    LigandContext,
    OutputLoss,
    PLDDTLoss,
    WithinBinderContact,
    batch_value_and_grad,
    batched_simplex_APGM,
)
from mufold.design.outputs import OutputRequirements, validate_output
from mufold.design.validation import (
    check_batch_independence,
    check_directional_derivatives,
    check_native_parity,
    tangent_direction,
)
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.data.lm import lm_inputs
from mufold.models.esmfold2.design import (
    ESMFold2DesignLoss,
    ResidueProximityBias,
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
from mufold.models.esmfold2.model.experimental import ESMFold2Experimental
from mufold.models.esmfold2.model.heads import intra_token_index
from mufold.models.esmfold2.model.lm import lm_hidden_states
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.models.esmfold2.tests import _fixtures as fx_
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, random_lm_states, tiny_model
from mufold.nn.recycling import RecyclingState

pytestmark = fx_.needs_ccd_store


@pytest.fixture(autouse=True, scope="module")
def highest_precision():
    with jax.default_matmul_precision("highest"):
        yield


def randomize_zero_leaves(tree, key):
    leaves, structure = jax.tree.flatten(tree)
    keys = jax.random.split(key, len(leaves))
    leaves = [
        0.1 * jax.random.normal(k, leaf.shape, leaf.dtype)
        if eqx.is_inexact_array(leaf) and not bool(jnp.any(leaf != 0))
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    return jax.tree.unflatten(structure, leaves)


@functools.cache
def design_model(kind: str, **changes):
    return randomize_zero_leaves(tiny_model(kind, esmc=True, **changes), jax.random.key(3))


@pytest.fixture(scope="module")
def release():
    return design_model("release")


@pytest.fixture(scope="module")
def experimental():
    return design_model("experimental")


@pytest.fixture(scope="module", params=["experimental", "release"])
def model(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="module")
def templates():
    return build_atom_templates(CCD_STORE)


@pytest.fixture(scope="module")
def features(templates):
    return design_features(templates)


@pytest.fixture(scope="module")
def soft_features(templates):
    prepared = job("GGGGG")
    return ESMFold2DesignFeatures(prepared, binder_rows(prepared), templates=templates, straight_through=())


def job(binder="WARCK", target="DCEN", *, ligand="EDO", binder_first=False, **binder_options):
    entries = [Protein(binder, ids="B", **binder_options), Protein(target, ids="T")]
    entries = entries if binder_first else entries[::-1]
    return features_for_job(
        Assembly((*entries, *((Ligand(ligand, ids="L"),) if ligand else ())), name="design"), ccd=CCD_STORE
    )


def binder_rows(prepared):
    return binder_rows_of_chain(prepared, "B")


def design_features(templates, binder="WARCK", **options):
    prepared = job("G" * len(binder), **options)
    return ESMFold2DesignFeatures(prepared, binder_rows(prepared), templates=templates)


def probabilities(sequence):
    return jax.nn.one_hot(jnp.asarray([AMINO_ACIDS.index(a) for a in sequence]), 20)


def interior(sequence):
    return 0.8 * probabilities(sequence) + 0.01


class BackboneLoss(OutputLoss):
    @property
    def requires_structure(self):
        return True

    @property
    def requirements(self):
        return OutputRequirements(backbone=True, coordinate_gradients=True)

    def __call__(self, sequence, output, *, key):
        del sequence, key
        value = jnp.square(output.backbone_coordinates).mean()
        return value, {"backbone": value}


class StoppedBackboneLoss(BackboneLoss):
    @property
    def requirements(self):
        return OutputRequirements(backbone=True)


@pytest.mark.parametrize("binder_first", [False, True])
def test_refreshed_atoms_match_native_features_for_every_residue(templates, binder_first):
    sequence = AMINO_ACIDS + "W"
    base = job("G" * len(sequence), binder_first=binder_first)
    native = job(sequence, binder_first=binder_first)
    features = ESMFold2DesignFeatures(base, binder_rows(base), templates=templates)
    f = eqx.filter_jit(lambda features, p: features(p))(features, probabilities(sequence))
    real, native_real = np.asarray(f["atom_attention_mask"]), np.asarray(native.features["atom_attention_mask"])
    assert real.sum() == native_real.sum() == native.n_atom
    layout = np.flatnonzero(real)
    for name in ("ref_pos", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid", "atom_to_token"):
        np.testing.assert_array_equal(np.asarray(f[name])[real], native.features[name][native_real], err_msg=name)
    np.testing.assert_array_equal(layout[native.features["distogram_atom_idx"]], f["distogram_atom_idx"])
    np.testing.assert_array_equal(
        np.asarray(f["intra_token_idx"])[real], intra_token_index(native.features["atom_to_token"])[native_real]
    )
    np.testing.assert_array_equal(np.asarray(f["res_type"]).argmax(-1), native.features["res_type"])
    assert not np.asarray(f["ref_pos"])[~real].any()
    assert not np.asarray(f["ref_element"])[~real].any()
    assert f["ref_pos"].shape[0] == features.atom_capacity


def test_binder_rows_of_chain_names_the_chain_and_refuses_unknown_ones():
    prepared = job("WARCK", binder_first=True)
    np.testing.assert_array_equal(binder_rows_of_chain(prepared, "B"), np.arange(5))
    np.testing.assert_array_equal(binder_rows_of_chain(prepared, "T"), np.arange(5, 9))
    with pytest.raises(KeyError, match="no chain"):
        binder_rows_of_chain(prepared, "Z")


def test_backbone_and_ligand_atoms_are_static_and_complete(features):
    prepared = job("G" * 5)
    mask = np.asarray(features.backbone_mask)
    protein = np.asarray(prepared.features["mol_type"]) == 0
    np.testing.assert_array_equal(mask.all(-1), protein)
    np.testing.assert_array_equal(mask.any(-1), protein)
    names = np.asarray(prepared.atom_array.atom_name)
    layout = np.flatnonzero(np.asarray(features.features["atom_attention_mask"]))
    for token in np.flatnonzero(protein):
        if token in binder_rows(prepared):
            continue
        atoms = np.asarray(features.backbone_indices)[token]
        np.testing.assert_array_equal(names[np.searchsorted(layout, atoms)], ["N", "CA", "C", "O"])
    np.testing.assert_array_equal(features.ligand_atomic_numbers, [6, 8, 6, 8])
    assert len(features.ligand_atoms) == int((~protein).sum())


def test_the_esmc_input_is_the_native_one_with_the_binder_soft(templates):
    for binder_first in (False, True):
        base, native = job("G" * 5, binder_first=binder_first), job("WARCK", binder_first=binder_first)
        features = ESMFold2DesignFeatures(base, binder_rows(base), templates=templates)
        expected = lm_inputs(native.features)
        np.testing.assert_array_equal(features.lm_tokens(probabilities("WARCK"), soft=False), expected.lm_input_ids)
        tokens = np.asarray(features.lm_tokens(probabilities("WARCK")))
        np.testing.assert_array_equal(tokens.argmax(-1), expected.lm_input_ids)
        np.testing.assert_array_equal(tokens.sum(-1), 1)
        np.testing.assert_array_equal(np.asarray(features.lm_sequence_id), expected.lm_sequence_id)
        np.testing.assert_array_equal(np.asarray(features.token_lm_index), expected.token_lm_index)
        p = interior("WARCK")
        soft = np.asarray(features.lm_tokens(p))
        rows = np.asarray(features.lm_binder_positions)
        np.testing.assert_allclose(soft[rows][:, list(ESM_IDS)], p)
        assert np.count_nonzero(soft[rows]) == p.size
        others = np.setdiff1d(np.arange(len(soft)), rows)
        np.testing.assert_array_equal(soft[others], np.asarray(features.lm_tokens(probabilities("WARCK")))[others])
        assert soft[0].argmax() == 0
        assert soft[-1].argmax() == 2


def native_state(model, prepared, key, *, loops, lm_dropout, kernel="xla"):
    f = {k: jnp.asarray(v) for k, v in prepared.features.items()}
    lm = lm_inputs(prepared.features)
    states = lm_hidden_states(
        model.esmc, jnp.asarray(lm.lm_input_ids), jnp.asarray(lm.lm_sequence_id), jnp.asarray(lm.token_lm_index)
    )
    inputs = model.embed_inputs(f)
    extra = {"lm_dropout": lm_dropout} if isinstance(model, ESMFold2Experimental) else {}
    draws = model.draw_trunk(key, prepared.n_token, msa_depth=1, num_loops=loops, **extra)
    z = model.trunk(f, inputs, states, draws, num_loops=loops, lm_dropout=lm_dropout, kernel=kernel)
    return f, inputs, z


@pytest.mark.parametrize(("kind", "binder_first"), [("experimental", False), ("release", True)])
def test_forward_matches_the_models_own_path_at_one_hot_probabilities(request, templates, kind, binder_first):
    model = request.getfixturevalue(kind)
    sequence = "WARCK"
    features = design_features(templates, sequence, binder_first=binder_first)
    native = job(sequence, binder_first=binder_first)
    terms = PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    loss = ESMFold2DesignLoss(
        model, features, output_loss=terms, recycling_steps=1, sampling_steps=2, lm_dropout=0.3, kernel="xla"
    )
    p = probabilities(sequence)
    key = jax.random.key(11)
    feature_key, sample_key, _ = loss.evaluation.keys(key)
    n_real = native.n_atom

    @eqx.filter_jit
    def compare(loss, p, feature_key):
        f, inputs, z = loss.trunk(p, key=feature_key)
        nf, ninputs, nz = native_state(loss.model, native, feature_key, loops=1, lm_dropout=0.3)
        return (f, inputs, z), (nf, ninputs, nz)

    (f, inputs, z), (nf, ninputs, nz) = compare(loss, p, feature_key)
    real = np.asarray(f["atom_attention_mask"])
    layout = np.flatnonzero(real)
    assert len(layout) == n_real
    errors = {
        "s_inputs": check_native_parity(inputs.s_inputs, ninputs.s_inputs, rtol=1e-4, atol=5e-5),
        "z_init": check_native_parity(inputs.z_init, ninputs.z_init, rtol=1e-4, atol=5e-5),
        "z": check_native_parity(z, nz, rtol=1e-4, atol=5e-5),
    }
    assert float(jnp.abs(z).mean()) > 1e-3, "the comparison is vacuous"

    steps = loss.model.structure_head.schedule(loss.sampling_steps).num_steps
    draws = draw_sampler_noise(sample_key, steps, features.atom_capacity, loss.num_samples)
    n_atom = native.n_allocated_atom

    def to_native(a, axis):
        taken = jnp.take(a, layout, axis=axis)
        pad = [(0, 0)] * a.ndim
        pad[axis] = (0, n_atom - n_real)
        return jnp.pad(taken, pad)

    native_draws = draws._replace(init_noise=to_native(draws.init_noise, 1), noise=to_native(draws.noise, 2))

    @eqx.filter_jit
    def sample_both(loss, f, ninputs, nz, nf, sample_key):
        ours = loss.sample((f, ninputs, nz), key=sample_key)
        schedule = loss.model.structure_head.schedule(loss.sampling_steps)
        theirs = loss.model.sample_structures(nf, ninputs, nz, schedule, native_draws)
        return ours, theirs

    ours, theirs = sample_both(loss, f, ninputs, nz, nf, sample_key)
    assert ours.shape == (1, features.atom_capacity, 3)
    np.testing.assert_array_equal(np.asarray(ours)[:, ~real], 0)
    scale = float(np.abs(theirs[:, :n_real]).max())
    deviation = float(np.abs(np.asarray(ours)[:, layout] - np.asarray(theirs)[:, :n_real]).max()) / scale
    errors["coordinates / max |x|"] = deviation
    assert deviation < 5e-5

    coords = jnp.zeros((features.atom_capacity, 3)).at[layout].set(theirs[0, :n_real])
    coords = jnp.where(real[:, None], coords, 1000.0)
    requirements = terms.requirements | OutputRequirements(backbone=True, plddt_ca=True, plddt_contact_rep=True)

    @eqx.filter_jit
    def score_both(loss, state, coords, nf, ninputs, nz, theirs):
        output = loss.output(state, coords, requirements=requirements)
        intra = jnp.asarray(intra_token_index(np.asarray(native.features["atom_to_token"])))
        expected = loss.model.score(nf, ninputs, nz, theirs[:1], intra, kernel="xla")
        return output, expected

    output, expected = score_both(loss, (f, ninputs, nz), coords, nf, ninputs, nz, theirs)
    validate_output(output, requirements, check_values=True)
    atom_plddt = np.asarray(expected["plddt_per_atom"][0])
    rep = np.asarray(native.features["distogram_atom_idx"])
    errors["plddt_contact_rep"] = check_native_parity(output.plddt_contact_rep, atom_plddt[rep], rtol=1e-4, atol=5e-5)
    np.testing.assert_array_equal(output.plddt_token, output.plddt_ca)
    names = np.asarray(native.atom_array.atom_name)
    token = np.asarray(native.features["atom_to_token"])[:n_real]
    ca = np.asarray(
        [
            np.flatnonzero((token == t) & (names == "CA"))[0] if (names[token == t] == "CA").any() else rep[t]
            for t in range(native.n_token)
        ]
    )
    errors["plddt_ca"] = check_native_parity(output.plddt_ca, atom_plddt[ca], rtol=1e-4, atol=5e-5)
    errors["pae"] = check_native_parity(output.pae, expected["pae"][0], rtol=1e-4, atol=5e-5)
    errors["pae_logits"] = check_native_parity(output.pae_logits, expected["pae_logits"][0], rtol=1e-4, atol=5e-5)
    errors["backbone"] = check_native_parity(
        output.backbone_coordinates[binder_rows(native)],
        theirs[0][
            np.asarray(
                [np.flatnonzero((token == t) & np.isin(names, ["N", "CA", "C", "O"]))[:4] for t in binder_rows(native)]
            )
        ],
        rtol=1e-6,
        atol=1e-6,
    )
    print(kind, {k: f"{v:.1e}" for k, v in errors.items()})


def test_the_distogram_is_the_models_and_the_bins_are_the_cookbooks(features, experimental):
    loss = ESMFold2DesignLoss(experimental, features, output_loss=BinderTargetContact())
    p = interior("WARCK")
    f, inputs, z = loss.trunk(p, key=jax.random.key(0))
    output = loss.output((f, inputs, z), None, requirements=OutputRequirements(distogram=True))
    np.testing.assert_array_equal(output.distogram_logits, experimental.distogram(z))
    assert output.distogram_logits is not None
    assert output.distogram_logits.shape == (13, 13, 12)
    np.testing.assert_array_equal(output.distogram_bins, distogram_bin_centers("experimental", 12))
    np.testing.assert_array_equal(output.distogram_boundaries, distogram_boundaries("experimental", 12))
    # Published bin edges are [1, linspace(2, 52, 127), 57].
    edges = np.concatenate([[1.0], np.linspace(2.0, 52.0, 127), [57.0]])
    np.testing.assert_allclose(distogram_bin_centers("experimental", 128), (edges[:-1] + edges[1:]) / 2, rtol=1e-6)
    assert distogram_bin_centers("experimental", 128)[0] == 1.5
    assert distogram_bin_centers("experimental", 128)[-1] == 54.5
    np.testing.assert_allclose(pae_bin_centers(64), np.arange(0.25, 32.0, 0.5))


def test_a_cutoff_above_the_last_finite_boundary_is_refused(features, release, experimental):
    last = float(distogram_boundaries("release", 12)[-1])
    assert float(distogram_boundaries("release", 64)[-1]) < ESMFoldInterContact().contact_distance
    match = re.escape(f"{last:g}")
    with pytest.raises(ValueError, match=match):
        ESMFold2DesignLoss(release, features, output_loss=ESMFoldInterContact())
    with pytest.raises(ValueError, match=match):
        ESMFold2DesignLoss(release, features, output_loss=BinderTargetContact(contact_distance=last + 0.1))
    with pytest.raises(ValueError, match=match):
        ESMFold2DesignLoss(release, features, output_loss=contact_terms() + 0.5 * HelixLoss(max_distance=25.0))
    ESMFold2DesignLoss(release, features, output_loss=ESMFoldInterContact(contact_distance=20.0))
    ESMFold2DesignLoss(release, features, output_loss=BinderTargetContact(contact_distance=last))
    ESMFold2DesignLoss(experimental, features, output_loss=ESMFoldInterContact())
    with pytest.raises(ValueError, match="52"):
        ESMFold2DesignLoss(experimental, features, output_loss=BinderTargetContact(contact_distance=53.0))


def test_the_release_model_designs_against_a_contact_objective(features, release):
    loss = ESMFold2DesignLoss(
        release, features, output_loss=contact_terms(), recycling_steps=0, sampling_steps=1, kernel="xla"
    )
    p = interior("WARCK")
    (value, _), grad = batch_value_and_grad(loss, p[None], jax.random.split(jax.random.key(0), 1))
    assert np.isfinite(value).all()
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0


def test_an_unbound_binder_has_empty_target_rows(features, release):
    for empty in ([], np.array([], dtype=int)):
        loss = ESMFold2DesignLoss(release, features, output_loss=PLDDTLoss(), target_rows=empty)
        assert loss.target_rows.shape == (0,)
    with pytest.raises(ValueError, match="unique and in range"):
        ESMFold2DesignLoss(release, features, output_loss=PLDDTLoss(), target_rows=np.array([99]))


def test_the_fast_experimental_variant_zeroes_the_profile_and_still_designs(features, experimental):
    no_encoder = replace(experimental.config.msa_encoder, enabled=False)
    fast = design_model("experimental", disable_msa_features=True, msa_encoder=no_encoder)
    loss = ESMFold2DesignLoss(fast, features, output_loss=contact_terms(), kernel="xla")
    assert not loss.soft_msa
    p = interior("WARCK")
    _, inputs, _ = loss.trunk(p, key=jax.random.key(0))
    # Feature order is atoms, residue type (33), profile (33), deletion mean.
    assert not np.asarray(inputs.s_inputs)[:, -34:].any()
    assert np.asarray(inputs.s_inputs)[:, -67:-34].any()
    (_, _), grad = batch_value_and_grad(loss, p[None], jax.random.split(jax.random.key(0), 1))
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0


def test_one_hot_soft_tokens_equal_hard_tokens_and_hard_mode_stops_esmc(features, experimental, on_cpu):
    kwargs: dict[str, Any] = {
        "output_loss": BinderTargetContact() + WithinBinderContact(),
        "lm_dropout": 0.3,
        "kernel": "xla",
    }
    soft = ESMFold2DesignLoss(experimental, features, lm_input="soft", **kwargs)
    hard = ESMFold2DesignLoss(experimental, features, lm_input="hard", **kwargs)
    p = probabilities("WARCK")
    key = jax.random.key(2)
    forward = eqx.filter_jit(lambda loss, p: loss.trunk(p, key=key)[2])
    np.testing.assert_allclose(forward(soft, p), forward(hard, p), rtol=1e-6, atol=1e-6)

    class Detached(ESMFold2DesignLoss):
        __init__ = ESMFold2DesignLoss.__init__

        def language_model_states(self, sequence):
            return jax.lax.stop_gradient(super().language_model_states(sequence))

    detached = Detached(experimental, features, lm_input="soft", **kwargs)
    keys = jax.random.split(key, 1)
    (_, _), g_soft = batch_value_and_grad(soft, p[None], keys)
    (_, _), g_hard = batch_value_and_grad(hard, p[None], keys)
    (_, _), g_detached = batch_value_and_grad(detached, p[None], keys)
    np.testing.assert_allclose(g_hard, g_detached, rtol=1e-5, atol=1e-7)
    assert float(jnp.linalg.norm(g_soft - g_hard)) > 0.1 * float(jnp.linalg.norm(g_soft))


def test_soft_esmc_tokens_reproduce_the_ids_exactly_with_a_bfloat16_esmc(features, experimental):
    esmc = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if eqx.is_inexact_array(x) else x, experimental.esmc)
    p = probabilities("WARCK")
    args = (esmc, features.lm_input_ids, features.lm_sequence_id, features.token_lm_index)
    soft = lm_hidden_states(*args, soft_tokens=features.lm_tokens(p))
    hard = lm_hidden_states(esmc, features.lm_tokens(p, soft=False), *args[2:])
    assert soft.dtype == hard.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(soft, np.float32), np.asarray(hard, np.float32))
    grad = jax.grad(lambda x: lm_hidden_states(*args, soft_tokens=features.lm_tokens(x)).astype(jnp.float32).sum())(
        interior("WARCK")
    )
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0


def test_language_model_dropout_is_the_designs_fixed_mask(features, experimental, on_cpu):
    p = interior("WARCK")
    forward = eqx.filter_jit(lambda loss, key: loss.trunk(p, key=key)[2])
    dropout = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_dropout=0.5, kernel="xla")
    key = jax.random.key(0)
    np.testing.assert_array_equal(forward(dropout, key), forward(dropout, key))
    assert not np.allclose(forward(dropout, key), forward(dropout, jax.random.key(1)))
    plain = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_dropout=0.0, kernel="xla")
    np.testing.assert_array_equal(forward(plain, key), forward(plain, jax.random.key(1)))
    own = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_dropout=None, kernel="xla")
    config_rate = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_dropout=0.3, kernel="xla")
    assert experimental.config.lm_dropout == 0.3
    np.testing.assert_array_equal(forward(own, key), forward(config_rate, key))


def contact_terms():
    return BinderTargetContact() + 0.2 * WithinBinderContact()


def directional_check(loss, x, keys, *, coordinates=None, atol=3e-4, rtol=0.03, epsilons=(0.003,)):
    def total(loss, x, keys):
        values = jax.vmap(lambda p, k: loss.evaluate_one(p, key=k, coordinates=coordinates)[0])(x, keys)
        return values.sum()

    evaluate = eqx.filter_jit(total)
    if coordinates is None:
        (_, _), grad = batch_value_and_grad(loss, x, keys)
    else:
        grad = eqx.filter_jit(lambda loss, x, keys: jax.grad(lambda x: total(loss, x, keys))(x))(loss, x, keys)
    assert np.isfinite(grad).all()
    assert np.all(np.linalg.norm(grad, axis=(-2, -1)) > 0)
    random = tangent_direction(jax.random.normal(jax.random.key(8), x.shape))
    return [
        check_directional_derivatives(
            lambda p: evaluate(loss, p, keys),
            x,
            grad,
            direction,
            epsilons=epsilons,
            preserve_argmax=True,
            atol=atol,
            rtol=rtol,
        )
        for direction in (tangent_direction(grad), random)
    ]


@pytest.mark.parametrize("lm_input", ["soft", "hard"])
def test_contact_gradient_matches_a_directional_difference(soft_features, experimental, lm_input):
    loss = ESMFold2DesignLoss(
        experimental,
        soft_features,
        output_loss=contact_terms(),
        lm_input=lm_input,
        lm_dropout=0.3,
        stop_recycling_gradient=False,
        kernel="xla",
    )
    x = interior("WARCK")[None]
    keys = jax.random.split(jax.random.key(1), 1)
    checks = directional_check(loss, x, keys)
    print(lm_input, [[f"{c['relative_error']:.1e}" for c in each] for each in checks])


def test_confidence_gradient_matches_a_directional_difference_on_frozen_coordinates(soft_features, model):
    terms = PLDDTLoss() + BinderTargetPAE() + IPTMLoss()
    loss = ESMFold2DesignLoss(
        model, soft_features, output_loss=terms, lm_dropout=0.3, stop_recycling_gradient=False, kernel="xla"
    )
    coordinates = 5.0 * jax.random.normal(jax.random.key(42), (1, soft_features.atom_capacity, 3))
    x = interior("WARCK")[None]
    keys = jax.random.split(jax.random.key(1), 1)
    checks = directional_check(loss, x, keys, coordinates=coordinates, atol=1e-3, rtol=0.03)
    print(type(model).__name__, [[f"{c['relative_error']:.1e}" for c in each] for each in checks])


def test_recycling_gradient_stops_at_the_carry_and_keeps_the_last_loop(features, experimental, on_cpu):
    x = interior("WARCK")[None]
    keys = jax.random.split(jax.random.key(0), 1)
    results = {}
    for stopped in (False, True):
        for remat in (False, True):
            loss = ESMFold2DesignLoss(
                experimental,
                features,
                output_loss=contact_terms(),
                recycling_steps=2,
                stop_recycling_gradient=stopped,
                remat=remat,
                lm_dropout=0.3,
                kernel="xla",
            )
            (value, _), grad = batch_value_and_grad(loss, x, keys)
            results[stopped, remat] = (value, grad)
    for stopped in (False, True):
        for a, b in zip(results[stopped, False], results[stopped, True], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=2e-5)
    np.testing.assert_allclose(results[True, True][0], results[False, True][0])
    assert not np.allclose(results[True, True][1], results[False, True][1], rtol=1e-3, atol=1e-6)
    assert float(jnp.linalg.norm(results[True, True][1])) > 0


def test_stopped_recycling_equals_a_detached_carry_at_every_loop(features, experimental):
    detach = eqx.nn.Lambda(jax.lax.stop_gradient)
    manual = eqx.tree_at(lambda m: m.pair_loop_proj, experimental, [detach, *experimental.pair_loop_proj])
    kwargs: dict[str, Any] = {
        "output_loss": contact_terms(),
        "recycling_steps": 2,
        "lm_dropout": 0.3,
        "kernel": "xla",
        "remat": False,
    }
    x = interior("WARCK")[None]
    keys = jax.random.split(jax.random.key(0), 1)
    stopped = ESMFold2DesignLoss(experimental, features, stop_recycling_gradient=True, **kwargs)
    by_hand = ESMFold2DesignLoss(manual, features, stop_recycling_gradient=False, **kwargs)
    (v1, _), g1 = batch_value_and_grad(stopped, x, keys)
    (v2, _), g2 = batch_value_and_grad(by_hand, x, keys)
    np.testing.assert_allclose(v1, v2, rtol=1e-6)
    np.testing.assert_allclose(g1, g2, rtol=1e-5, atol=1e-7)


def test_release_recycling_gradient_stops_at_the_carry(features, release, on_cpu):
    p = interior("WARCK")
    key = jax.random.key(0)
    coordinates = 5.0 * jax.random.normal(jax.random.key(42), (1, features.atom_capacity, 3))

    @eqx.filter_jit
    def run(loss, p):
        return jax.value_and_grad(lambda p: loss.evaluate_one(p, key=key, coordinates=coordinates)[0])(p)

    def with_loops(stopped, loops):
        loss = ESMFold2DesignLoss(
            release,
            features,
            output_loss=PLDDTLoss() + BinderTargetPAE(),
            recycling_steps=loops,
            stop_recycling_gradient=stopped,
            lm_dropout=0.3,
            kernel="xla",
        )
        return run(loss, p)

    (v_stop, g_stop), (v_full, g_full) = with_loops(True, 2), with_loops(False, 2)
    np.testing.assert_allclose(v_stop, v_full, rtol=1e-6)
    assert float(jnp.linalg.norm(g_stop)) > 0
    assert not np.allclose(g_stop, g_full, rtol=1e-3, atol=1e-7)
    (_, g_one_stop), (_, g_one_full) = with_loops(True, 0), with_loops(False, 0)
    np.testing.assert_array_equal(g_one_stop, g_one_full)


def test_stopped_sampling_has_zero_coordinate_gradient_and_full_sampling_does_not(features, experimental):
    x = interior("WARCK")[None]
    keys = jax.random.split(jax.random.key(7), 1)
    full = ESMFold2DesignLoss(
        experimental, features, output_loss=BackboneLoss(), sampling_steps=2, coordinate_gradients=True, kernel="xla"
    )
    with pytest.raises(ValueError, match="coordinate_gradients"):
        ESMFold2DesignLoss(experimental, features, output_loss=BackboneLoss(), sampling_steps=2, kernel="xla")
    stopped = ESMFold2DesignLoss(
        experimental, features, output_loss=StoppedBackboneLoss(), sampling_steps=2, num_samples=2, kernel="xla"
    )
    (values, aux), grad = batch_value_and_grad(stopped, x, keys)
    assert np.isfinite(values).all()
    assert aux["samples"]["backbone"].shape == (1, 2)
    assert not np.isclose(aux["samples"]["backbone"][0, 0], aux["samples"]["backbone"][0, 1])
    np.testing.assert_array_equal(grad, 0)
    (_, _), grad = batch_value_and_grad(full, x, keys)
    assert np.isfinite(grad).all()
    assert np.linalg.norm(grad) > 0
    # Rematerialized steps can fuse differently on MPS.
    unchecked = ESMFold2DesignLoss(
        experimental,
        features,
        output_loss=BackboneLoss(),
        sampling_steps=2,
        coordinate_gradients=True,
        remat=False,
        kernel="xla",
    )
    (_, _), plain = batch_value_and_grad(unchecked, x, keys)
    assert np.linalg.norm(grad - plain) < 1e-3 * np.linalg.norm(plain)


def test_binned_coordinates_carry_no_confidence_gradient_even_when_coordinate_gradients_are_on(features, experimental):
    terms = PLDDTLoss() + BinderTargetPAE()
    loss = ESMFold2DesignLoss(
        experimental, features, output_loss=terms, sampling_steps=1, coordinate_gradients=True, kernel="xla"
    )
    p = interior("WARCK")
    xyz = 5.0 * jax.random.normal(jax.random.key(42), (features.atom_capacity, 3))

    def score(p, xyz):
        state = loss.trunk(p, key=jax.random.key(0))
        output = loss.output(state, xyz, requirements=terms.requirements)
        return sum(term(p, output, key=jax.random.key(0))[0] for term in terms.terms)

    sequence_grad, coordinate_grad = jax.grad(score, argnums=(0, 1))(p, xyz)
    assert np.isfinite(sequence_grad).all()
    assert float(jnp.linalg.norm(sequence_grad)) > 0
    np.testing.assert_array_equal(coordinate_grad, 0)


def test_structure_objectives_batch_and_average_samples_within_a_design(features, experimental):
    x = jnp.stack([interior("WARCK"), interior("GKWAR")])
    keys = jax.random.split(jax.random.key(1), 2)
    terms = PLDDTLoss() + BinderTargetPAE()
    loss = ESMFold2DesignLoss(experimental, features, output_loss=terms, num_samples=2, sampling_steps=1, kernel="xla")
    parallel = ESMFold2DesignLoss(
        experimental, features, output_loss=terms, num_samples=2, sampling_steps=1, kernel="xla", batch_size=None
    )
    check_batch_independence(loss, x, keys, alternative=parallel, rtol=1e-4, atol=5e-6)
    (values, aux), _ = batch_value_and_grad(loss, x, keys)
    plddt, pae = aux["samples"]["0"]["plddt"], aux["samples"]["1"]["bt_pae"]
    assert plddt.shape == pae.shape == (2, 2)
    assert not np.isclose(plddt[0, 0], plddt[0, 1])
    np.testing.assert_allclose(values, (-plddt + pae).mean(-1), rtol=1e-4, atol=1e-5)


def test_contact_only_losses_skip_sampling_and_confidence(monkeypatch, experimental, features):
    def forbidden(*args, **kwargs):
        pytest.fail("a contact-only loss called a structure stage")

    monkeypatch.setattr(ESMFold2DesignLoss, "sample", forbidden)
    monkeypatch.setattr(ESMFold2Experimental, "score", forbidden)
    monkeypatch.setattr(ESMFold2Experimental, "sample_structures", forbidden)
    loss = ESMFold2DesignLoss(experimental, features, output_loss=contact_terms(), kernel="xla")
    values, _ = eqx.filter_jit(lambda loss, p: loss(p, key=jax.random.split(jax.random.key(0), 1)))(
        loss, interior("WARCK")[None]
    )
    assert np.isfinite(values).all()


@pytest.mark.parametrize("term", [PLDDTLoss(), IPTMLoss()])
def test_only_requested_outputs_are_produced(experimental, features, term):
    loss = ESMFold2DesignLoss(experimental, features, output_loss=term, kernel="xla")

    @eqx.filter_jit
    def evaluate(loss, p):
        state = loss.trunk(p, key=jax.random.key(0))
        xyz = 5.0 * jax.random.normal(jax.random.key(42), (loss.features.atom_capacity, 3))
        return loss.output(state, xyz, requirements=term.requirements)

    output = evaluate(loss, interior("WARCK"))
    validate_output(output, term.requirements, check_values=True)
    assert output.distogram_logits is None
    assert (output.plddt_token is not None) == term.requirements.plddt_token
    assert output.plddt_ca is None
    assert (output.pae is not None) == term.requirements.pae
    assert (output.pae_logits is not None) == term.requirements.pae_logits
    assert (output.pae_bins is not None) == term.requirements.pae_logits
    assert output.ligand_context is None


def test_output_structure_backbone_ligand_context_and_masks(templates, experimental, features):
    loss = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), kernel="xla")
    p = interior("WARCK")
    requirements = OutputRequirements(
        distogram=True,
        backbone=True,
        coordinates=True,
        ligand_context=True,
        sidechain_context=True,
        plddt_token=True,
        plddt_atom=True,
        plddt_ca=True,
        plddt_contact_rep=True,
        pae=True,
        pae_logits=True,
    )
    xyz = 5.0 * jax.random.normal(jax.random.key(3), (features.atom_capacity, 3))
    state = loss.trunk(p, key=jax.random.key(0))
    output = loss.output(state, xyz, requirements=requirements)
    validate_output(output, requirements, check_values=True)
    assert output.plddt_atom is not None
    assert output.plddt_atom.shape == (features.atom_capacity,)
    np.testing.assert_allclose(output.full_sequence[np.asarray(features.binder_rows)], p)
    np.testing.assert_array_equal(output.binder_rows, features.binder_rows)
    np.testing.assert_array_equal(output.target_rows, np.setdiff1d(np.arange(13), features.binder_rows))
    bb = np.asarray(output.backbone_coordinates)
    mask = np.asarray(output.backbone_mask)
    assert mask.shape == (13, 4)
    assert mask.any(-1).sum() == 9
    np.testing.assert_array_equal(bb[~mask.any(-1)], 0)
    slots = np.asarray(features.binder_atoms)
    np.testing.assert_array_equal(bb[np.asarray(features.binder_rows)], np.asarray(xyz)[slots[:, :4]])
    bias = ResidueProximityBias(target_row=int(output.target_rows[0]), beta=1.0)(output)
    assert bias.shape == (5, 20)
    assert np.isfinite(bias).all()
    assert (np.asarray(bias)[:, [AMINO_ACIDS.index("D"), AMINO_ACIDS.index("E")]] > 0).all()
    assert not np.asarray(bias)[:, [i for i, a in enumerate(AMINO_ACIDS) if a not in "DE"]].any()
    assert output.ligand_context is not None
    np.testing.assert_array_equal(output.ligand_context.coordinates, np.asarray(xyz)[np.asarray(features.ligand_atoms)])
    np.testing.assert_array_equal(output.ligand_context.atomic_numbers, [6, 8, 6, 8])
    assert output.ligand_context.mask.all()
    context = output.sidechain_context
    assert context is not None
    kept = np.flatnonzero(np.asarray(context.mask))
    rows = np.asarray(context.residue_rows)[kept]
    np.testing.assert_array_equal([np.sum(rows == r) for r in np.asarray(features.binder_rows)], [9, 0, 6, 1, 4])
    assert not np.isin(kept, np.asarray(features.ligand_atoms)).any()
    assert set(rows) <= set(np.flatnonzero(mask.all(-1)))
    np.testing.assert_array_equal(context.coordinates, xyz)
    ca, rep = np.asarray(output.plddt_ca), np.asarray(output.plddt_contact_rep)
    assert not np.allclose(ca, rep)
    assert (ca >= 0).all()
    assert (rep <= 1).all()
    np.testing.assert_array_equal(ca[~mask.any(-1)], rep[~mask.any(-1)])
    contact_mode = ESMFold2DesignLoss(
        experimental, features, output_loss=PLDDTLoss(), plddt_token_atom="contact", kernel="xla"
    )
    other = contact_mode.output(state, xyz, requirements=requirements)
    np.testing.assert_array_equal(other.plddt_token, other.plddt_contact_rep)
    np.testing.assert_array_equal(other.pae_bins, pae_bin_centers(8))
    assert other.pae_logits is not None
    assert other.pae_logits.shape == (13, 13, 8)
    bare = design_features(templates, ligand=None)
    bare_loss = ESMFold2DesignLoss(experimental, bare, output_loss=PLDDTLoss(), kernel="xla")
    state = bare_loss.trunk(p, key=jax.random.key(0))
    out = bare_loss.output(state, xyz[: bare.atom_capacity], requirements=OutputRequirements(ligand_context=True))
    assert isinstance(out.ligand_context, LigandContext)
    assert out.ligand_context.coordinates.shape == (0, 3)


def test_invalid_loss_options_are_refused(features, experimental):
    with pytest.raises(ValueError, match="plddt_token_atom"):
        ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), plddt_token_atom="token")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="lm_input"):
        ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_input="argmax")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="lm_dropout"):
        ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), lm_dropout=1.0)
    with pytest.raises(ValueError, match="ESM-C"):
        ESMFold2DesignLoss(
            eqx.tree_at(lambda m: m.esmc, experimental, None, is_leaf=lambda x: x is None),
            features,
            output_loss=PLDDTLoss(),
        )
    with pytest.raises(ValueError, match="disjoint"):
        ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), target_rows=np.arange(3, 8))


def test_invalid_binders_are_refused(templates):
    prepared = job("GGGGG")
    rows = binder_rows(prepared)
    with pytest.raises(ValueError, match="complete chain"):
        ESMFold2DesignFeatures(prepared, rows[:3], templates=templates)
    with pytest.raises(ValueError, match="complete chain"):
        ESMFold2DesignFeatures(prepared, np.array([0, 1, 5, 6, 7]), templates=templates)
    unknown = job("GXGGG")
    with pytest.raises(ValueError, match="standard amino acids"):
        ESMFold2DesignFeatures(unknown, binder_rows(unknown), templates=templates)
    modified = job("GGGGG", modifications=[Modification(3, "SEP")])
    with pytest.raises(ValueError, match=r"standard amino acids|one token per residue"):
        ESMFold2DesignFeatures(modified, binder_rows(modified), templates=templates)
    same = features_for_job(Assembly((Protein("DCEN", ids="B"), Protein("DCEN", ids="T")), name="same"), ccd=CCD_STORE)
    with pytest.raises(ValueError, match="entity"):
        ESMFold2DesignFeatures(same, np.arange(4), templates=templates)
    deep = replace(
        prepared, features={**prepared.features, "msa": np.tile(np.asarray(prepared.features["res_type"]), (3, 1))}
    )
    with pytest.raises(ValueError, match="depth-one"):
        ESMFold2DesignFeatures(deep, rows, templates=templates)
    features = ESMFold2DesignFeatures(prepared, rows, templates=templates)
    with pytest.raises(ValueError, match="L_design"):
        features(jnp.ones((4, 20)) / 20)


def test_a_protein_only_complex_and_a_modified_target_residue_are_supported(templates, experimental):
    prepared = features_for_job(
        Assembly(
            (Protein("GGGGG", ids="B"), Protein("DSEN", ids="T", modifications=[Modification(2, "SEP")])), name="mod"
        ),
        ccd=CCD_STORE,
    )
    features = ESMFold2DesignFeatures(prepared, np.arange(5), templates=templates)
    assert features.n_tokens == prepared.n_token
    modified = np.asarray(features.backbone_mask).all(-1)
    assert modified.sum() == 5 + 3
    assert len(features.ligand_atoms) > 0
    loss = ESMFold2DesignLoss(experimental, features, output_loss=PLDDTLoss(), kernel="xla")
    state = loss.trunk(interior("WARCK"), key=jax.random.key(0))
    xyz = 5.0 * jax.random.normal(jax.random.key(0), (features.atom_capacity, 3))
    reqs = OutputRequirements(backbone=True, ligand_context=True, plddt_token=True)
    output = loss.output(state, xyz, requirements=reqs)
    validate_output(output, reqs, check_values=True)


def assert_recycles(actual, expected):
    expected = np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4 * float(np.abs(expected).max()))


A3M = ">q\nWARCK\n>a\nWARAK\n>b\nWGRCK\n"
KEY = jax.random.key(4)


def loop_draws(draws, start, stop):
    def per_loop(a):
        return None if a is None else a[start:stop]

    return draws._replace(
        parcae_init=draws.parcae_init if start == 0 else None,
        lm_dropout_keys=per_loop(draws.lm_dropout_keys),
        msa_row_indices=per_loop(draws.msa_row_indices),
    )


@pytest.fixture(scope="module")
def alignment():
    prepared = job("WARCK", unpaired_msa=A3M)
    return prepared, {k: jnp.asarray(v) for k, v in prepared.features.items()}


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_a_trunk_continues_from_its_returned_state(kind, alignment):
    prepared, f = alignment
    model = design_model(kind)
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    inputs = model.embed_inputs(f)
    draws = model.draw_trunk(KEY, n, msa_depth=f["msa"].shape[0], num_loops=3, lm_dropout=0.3)
    assert draws.msa_row_indices.shape[0] == 4

    @eqx.filter_jit
    def run(model, draws, loops, initial_state=None):
        return model.trunk_with_state(
            f, inputs, hidden, draws, num_loops=loops, lm_dropout=0.3, kernel="xla", initial_state=initial_state
        )

    z_full, full = run(model, draws, 3)
    _, first = run(model, loop_draws(draws, 0, 2), 1)
    z_rest, rest = run(model, loop_draws(draws, 2, 4), 1, first)
    print(kind, "continuation", np.abs(z_rest - z_full).max(), np.abs(rest.z - full.z).max())
    assert_recycles(z_rest, z_full)
    assert_recycles(rest.z, full.z)
    assert full.s is None
    assert full.z.dtype == z_full.dtype == jnp.float32
    both = eqx.filter_jit(
        lambda model: (
            model.trunk(f, inputs, hidden, draws, num_loops=3, lm_dropout=0.3, kernel="xla"),
            model.trunk_with_state(f, inputs, hidden, draws, num_loops=3, lm_dropout=0.3, kernel="xla")[0],
        )
    )(model)
    assert_recycles(*both)
    own = loop_draws(draws, 2, 4)._replace(parcae_init=draws.parcae_init)
    z_own, _ = run(model, own, 1)
    print(
        kind,
        "the same loops from the model's own start differ by",
        np.abs(np.asarray(z_own) - np.asarray(z_rest)).max(),
    )
    assert np.abs(np.asarray(z_own) - np.asarray(z_rest)).max() > 1e-2
    if kind == "release":
        assert np.abs(np.asarray(full.z) - np.asarray(z_full)).max() > 1e-2
    else:
        np.testing.assert_array_equal(full.z, z_full)


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_the_gradient_reaches_a_given_state_unless_recycling_is_stopped(kind, alignment):
    prepared, f = alignment
    model = design_model(kind)
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    inputs = model.embed_inputs(f)
    draws = model.draw_trunk(KEY, n, msa_depth=f["msa"].shape[0], num_loops=1, lm_dropout=0.3)
    kwargs: dict[str, Any] = {"num_loops": 0, "lm_dropout": 0.3, "kernel": "xla"}

    def whole(h, stop):
        z = model.trunk(f, inputs, h, draws, num_loops=1, lm_dropout=0.3, kernel="xla", stop_recycling_gradient=stop)
        return jnp.sum(jnp.sin(z))

    def split(h, stop, detach=False):
        _, first = model.trunk_with_state(f, inputs, h, loop_draws(draws, 0, 1), **kwargs)
        if detach:
            first = jax.lax.stop_gradient(first)
        second = model.trunk(
            f, inputs, h, loop_draws(draws, 1, 2), initial_state=first, stop_recycling_gradient=stop, **kwargs
        )
        return jnp.sum(jnp.sin(second))

    grads = {
        "whole": jax.jit(jax.grad(lambda h: whole(h, False)))(hidden),
        "split": jax.jit(jax.grad(lambda h: split(h, False)))(hidden),
        "stopped": jax.jit(jax.grad(lambda h: split(h, True)))(hidden),
        "detached by hand": jax.jit(jax.grad(lambda h: split(h, False, detach=True)))(hidden),
    }
    scale = float(jnp.abs(grads["whole"]).max())
    print(kind, "gradients", {k: float(jnp.abs(v - grads["whole"]).max()) / scale for k, v in grads.items()})
    assert_recycles(grads["split"], grads["whole"])
    assert_recycles(grads["stopped"], grads["detached by hand"])
    assert float(jnp.abs(grads["stopped"] - grads["whole"]).max()) > 1e-2 * scale


def test_a_given_state_replaces_the_release_models_random_start(alignment):
    prepared, f = alignment
    release = design_model("release")
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    key = jax.random.key(9)
    draws = release.draw_trunk(key, n, msa_depth=3, num_loops=1)
    np.testing.assert_array_equal(draws.parcae_init, release.draw_parcae_init(jax.random.split(key, 4)[0], n))
    inputs = release.embed_inputs(f)
    start = RecyclingState(None, draws.parcae_init)
    kwargs: dict[str, Any] = {"num_loops": 1, "lm_dropout": 0.3, "kernel": "xla"}
    own = release.trunk(f, inputs, hidden, draws, **kwargs)
    given = release.trunk(f, inputs, hidden, draws._replace(parcae_init=None), initial_state=start, **kwargs)
    assert_recycles(given, own)
    other = RecyclingState(None, 2 * draws.parcae_init + 0.1)
    both = release.trunk(f, inputs, hidden, draws, initial_state=other, **kwargs)
    assert np.abs(np.asarray(both) - np.asarray(own)).max() > 1e-2
    with pytest.raises(ValueError, match="parcae_init"):
        release.trunk(f, inputs, hidden, draws._replace(parcae_init=None), **kwargs)


def test_a_zero_initial_state_is_the_experimental_models_start(alignment):
    prepared, f = alignment
    model = design_model("experimental")
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    inputs = model.embed_inputs(f)
    draws = model.draw_trunk(KEY, n, msa_depth=3, num_loops=1, lm_dropout=0.3)
    zeros = RecyclingState(None, jnp.zeros_like(inputs.z_init))
    kwargs: dict[str, Any] = {"num_loops": 1, "lm_dropout": 0.3, "kernel": "xla"}
    plain = model.trunk(f, inputs, hidden, draws, **kwargs)
    start = model.trunk(f, inputs, hidden, draws, initial_state=zeros, **kwargs)
    assert_recycles(start, plain)


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_a_bfloat16_trunk_carries_and_continues_from_a_float32_state(kind, alignment):
    prepared, f = alignment
    model = design_model(kind)
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    inputs = model.embed_inputs(f)
    draws = model.draw_trunk(KEY, n, msa_depth=3, num_loops=3, lm_dropout=0.3)
    kwargs: dict[str, Any] = {"lm_dropout": 0.3, "kernel": "xla", "precision": "bf16"}

    @eqx.filter_jit
    def run(model, draws, loops, initial_state=None):
        return model.trunk_with_state(f, inputs, hidden, draws, num_loops=loops, initial_state=initial_state, **kwargs)

    _, full = run(model, draws, 3)
    _, first = run(model, loop_draws(draws, 0, 2), 1)
    z_rest, rest = run(model, loop_draws(draws, 2, 4), 1, first)
    assert full.z.dtype == first.z.dtype == z_rest.dtype == jnp.float32
    np.testing.assert_array_equal(first.z, first.z.astype(jnp.bfloat16).astype(jnp.float32))
    relative = float(jnp.abs(rest.z - full.z).max() / jnp.abs(full.z).max())
    print(kind, "bfloat16 continuation against one run, relative to the largest magnitude", relative)
    # Allow BF16 reassociation while detecting a lost carry.
    assert relative < 1e-2


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_a_state_of_the_wrong_kind_or_shape_is_refused(kind, alignment):
    prepared, f = alignment
    model = design_model(kind)
    n, hidden = prepared.n_token, random_lm_states(prepared.n_token)
    inputs = model.embed_inputs(f)
    draws = model.draw_trunk(KEY, n, msa_depth=3, num_loops=0)
    z = jnp.zeros_like(inputs.z_init)
    for bad, message in (
        (RecyclingState(jnp.zeros((n, 32)), z), "single representation"),
        (RecyclingState(None, z[:-1]), "initial_state has shape"),
        (RecyclingState(None, z[..., :-1]), "initial_state has shape"),
    ):
        with pytest.raises(ValueError, match=message):
            model.trunk(f, inputs, hidden, draws, num_loops=0, initial_state=bad)


@pytest.mark.slow
def test_released_experimental_checkpoint_gives_a_gradient_and_apgm_descends(weights_root):
    model = fx_.released_model(weights_root)
    features = fx_.released_binder(weights_root, 8, "MKTAYIAKQRQI")
    loss = ESMFold2DesignLoss(model, features, output_loss=2 * BinderTargetContact() + WithinBinderContact())
    assert (loss.recycling_steps, loss.sampling_steps) == (1, 1)
    key = jax.random.key(0)
    x = jax.nn.softmax(0.5 * jax.random.gumbel(key, (1, 8, 20)), axis=-1)
    (value, _), grad = batch_value_and_grad(loss, x, jax.random.split(key, 1))
    assert np.isfinite(value).all()
    assert np.isfinite(grad).all()
    assert float(jnp.linalg.norm(grad)) > 0
    _, best, losses = batched_simplex_APGM(
        loss_function=loss,
        x=x,
        n_steps=4,
        stepsize=0.1,
        key=key,
        trajectory_fn=lambda metrics, evaluated: float(metrics["loss"][0]),
    )
    print(f"initial loss {float(value[0]):.4f}, gradient norm {float(jnp.linalg.norm(grad)):.4f}, APGM losses {losses}")
    assert np.isfinite(losses).all()
    assert min(losses[1:]) < losses[0]
    assert losses[-1] < losses[0]
    assert best.shape == x.shape
