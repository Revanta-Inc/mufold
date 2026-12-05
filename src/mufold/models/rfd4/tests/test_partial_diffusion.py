from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure import BondList, BondType, concatenate

from mufold.design import ActualRadiusOfGyration, BatchLoss, beam_search
from mufold.models.rfd4 import (
    Guidance,
    RFD4SequenceSampler,
    SamplerConfig,
    features_from_partial_structure,
    features_from_structure,
    generate,
    partial_diffuse,
    to_atom_array,
    trajectory,
)
from mufold.models.rfd4.constants import C_CRDGRP, C_INTCRD, C_SEQ, PROBABILITY_KEYS, RESIDUE_INDEX
from mufold.models.rfd4.data import features_from_condition
from mufold.models.rfd4.diffusion import ca_noise, forward_marginal
from mufold.models.rfd4.search import _sampler_schedule
from mufold.models.rfd4.tests.test_data import protein
from mufold.models.rfd4.tests.test_molecules import custom_ligand
from mufold.models.rfd4.tests.test_search import advance, output

BASE = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0)
CFG = replace(BASE, partial_trajectory_fraction_steps=0.5)
KEY = jax.random.key(47)


def reference():
    path = Path(__file__).parent / "fixtures/partial.npz"
    if not path.exists():
        pytest.skip(f"missing parity fixture {path}")
    with np.load(path) as data:
        return dict(data)


@pytest.mark.parity
@pytest.mark.parametrize("tail", [0, 10])
@pytest.mark.parametrize("remaining", [1, 2, 20, 21, 30, 60])
def test_partial_schedule_and_recycles_retain_the_reference_tail(tail, remaining, on_cpu):
    data = reference()
    full = SamplerConfig(tail_steps=tail)
    cfg = replace(full, partial_trajectory_fraction_steps=remaining / 60)
    times, gt, depths = _sampler_schedule(cfg)
    for i, name in enumerate(("bb_ca", "local_latents")):
        np.testing.assert_allclose(times[:, i], data[f"times.{tail}.{remaining}.{name}"], atol=2e-7, rtol=2e-6)
        np.testing.assert_allclose(gt[:, i], data[f"gt.{tail}.{remaining}.{name}"], atol=2e-5, rtol=3e-5)
    np.testing.assert_array_equal(depths, full.depths()[-remaining:])
    full_times, full_gt, _ = _sampler_schedule(full)
    np.testing.assert_array_equal(times, full_times[-remaining - 1 :])
    np.testing.assert_array_equal(gt, full_gt[-remaining:])


@pytest.mark.parity
def test_corruption_matches_reference_with_context_padding_and_molecule_offsets(on_cpu):
    data = reference()
    f = {
        "padding_mask": jnp.asarray(data["present"]),
        "is_in_context_conditioning": jnp.asarray(data["context"]),
        "coord_cond_mask": jnp.asarray(data["absolute"]),
        "molecule_iid": jnp.asarray(data["molecules"]),
    }
    mask = f["padding_mask"] & ~f["is_in_context_conditioning"]
    noise = ca_noise(jnp.asarray(data["raw_noise"]), jnp.asarray(data["offsets"]), f, jnp.array([0, 1]), zero_com=True)
    actual = forward_marginal(jnp.asarray(data["clean"]), noise, jnp.asarray(data["time"]), mask)
    np.testing.assert_allclose(actual, data["corrupted"], atol=2e-7, rtol=2e-6)
    latent = forward_marginal(
        jnp.asarray(data["latent_clean"]),
        jnp.asarray(data["latent_noise"]),
        jnp.asarray(data["latent_time"]),
        jnp.asarray(data["latent_emit"]),
    )
    np.testing.assert_allclose(latent, data["latent_corrupted"], atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("fraction", [True, False, 0, -0.1, 1.1, float("nan"), float("inf"), 0.001])
def test_invalid_partial_fractions_fail_before_tracing(fraction):
    with pytest.raises(ValueError, match="partial_trajectory_fraction_steps"):
        replace(BASE, partial_trajectory_fraction_steps=fraction)


def test_inverse_folding_and_partial_diffusion_are_distinct_modes():
    with pytest.raises(ValueError, match="mutually exclusive"):
        replace(CFG, inverse_folding=True)


def test_binder_seed_preserves_input_topology_and_conditions_only_target_backbone():
    atoms = protein()
    atoms.chain_id = np.repeat(["A", "A", "T"], 5)
    atoms.bonds = BondList(len(atoms), np.array([[2, 5, BondType.SINGLE]]))
    atoms.ins_code = np.repeat(["", "A", ""], 5)
    original = atoms.copy()
    f = features_from_partial_structure(atoms, fixed_mask=np.array([False, True, False]), pad_to=5)
    np.testing.assert_array_equal(f["design_rows"], [0, 1])
    np.testing.assert_array_equal(f[C_SEQ], [0, RESIDUE_INDEX["ALA"], RESIDUE_INDEX["ALA"], 0, 0])
    np.testing.assert_array_equal(f[C_CRDGRP][:2], -1)
    np.testing.assert_array_equal(f[C_CRDGRP][2, :5], [1, 1, 1, -1, 1])
    np.testing.assert_allclose(np.nanmean(f[C_INTCRD][2], axis=0), 0, atol=1e-6)
    assert f["token_bond_path_length"][0, 1] == 1
    assert f["canonical_polymer_ordering"][0, 1] == -1
    assert any(np.array_equal(edge, [2, 37, BondType.SINGLE]) for edge in f["source_bonds"])
    assert not f["bond_mask"][1, 2]
    assert f["insertion_code"][1] == ord("A")
    assert all(np.isnan(f[name][0]) for name in PROBABILITY_KEYS)
    np.testing.assert_array_equal(atoms.coord, original.coord)
    np.testing.assert_array_equal(atoms.res_name, original.res_name)
    np.testing.assert_array_equal(atoms.bonds.as_array(), original.bonds.as_array())


def test_partial_seed_keeps_atomized_target_chemistry_and_all_atom_conditioning():
    atoms = concatenate([protein(), custom_ligand()])
    f = features_from_partial_structure(atoms)
    np.testing.assert_array_equal(f["design_rows"], [0, 1, 2])
    np.testing.assert_array_equal(f[C_SEQ][:3], 0)
    assert (f[C_SEQ][3:] != 0).all()
    assert (f[C_CRDGRP][3:, 1] == 1).all()
    assert f["charge"].shape == (8, 37)
    assert len(f["source_bonds"]) > 0


def test_native_partial_features_preserve_exact_context_and_custom_conditions(tiny_model, on_cpu):
    atoms = concatenate([protein(), custom_ligand()])
    context = atoms.res_name == "TESTX"
    f = features_from_structure(atoms, sequence_mask=context, coordinate_groups=-1, context_mask=context)
    f["condition_saltbridge_1_atom"][0, 3] = 1
    run = trajectory(tiny_model, f, key=KEY, cfg=CFG, pad_to=10)
    state = eqx.filter_jit(lambda r, k: r.init(key=k))(run, KEY)
    np.testing.assert_array_equal(state.bb_ca[3:], 0)
    np.testing.assert_array_equal(state.local_latents[3:], 0)
    assert run.features["condition_saltbridge_1_atom"][0, 3] == 1
    sample = output(run, state)
    np.testing.assert_array_equal(sample.coordinates[3:8, 1], atoms.coord[context])


def test_initialization_encodes_the_seed_and_corrupts_at_each_first_retained_time(tiny_model, on_cpu):
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, pad_to=5)
    state = eqx.filter_jit(lambda r, k: r.init(key=k))(run, KEY)
    a, b, c, d = jax.random.split(KEY, 4)
    encoder_key, feature_key = jax.random.split(d)
    clean = eqx.filter_jit(lambda m, f, k: m.autoencoder.encoder(f, key=k))(tiny_model, run.features, encoder_key)
    ca_mask, latent_mask = run._emit()
    expected_ca = forward_marginal(run.features["coords_nm"][:, 1], run._ca_noise(a, b), run.times[0, 0], ca_mask)
    latent_noise = jax.random.normal(c, clean["z_latent"].shape) * latent_mask[:, None]
    expected_latents = forward_marginal(clean["z_latent"], latent_noise, run.times[0, 1], latent_mask)
    np.testing.assert_allclose(state.bb_ca, expected_ca, atol=2e-7, rtol=2e-6)
    np.testing.assert_allclose(state.local_latents, expected_latents, atol=2e-6, rtol=2e-6)
    np.testing.assert_array_equal(jax.random.key_data(state.feature_key), jax.random.key_data(feature_key))
    np.testing.assert_array_equal(state.bb_ca[3:], 0)
    np.testing.assert_array_equal(state.local_latents[3:], 0)
    assert not np.allclose(state.bb_ca[:3], run.features["coords_nm"][:3, 1])


def test_seed_centers_and_restores_the_original_frame_without_coordinate_conditions(tiny_model, on_cpu):
    atoms = protein()
    atoms.coord += np.array([100, -40, 25])
    run = trajectory(tiny_model, atoms, key=KEY, cfg=CFG)
    state = run.init(key=KEY)._replace(bb_ca=run.features["coords_nm"][:, 1])
    sample = output(run, state)
    np.testing.assert_allclose(sample.coordinates[:, 1], atoms.coord[atoms.atom_name == "CA"], atol=1e-5)
    np.testing.assert_array_equal(run.features[C_CRDGRP], -1)
    np.testing.assert_allclose(np.asarray(run.features["coords"])[run.features["atom37_mask"]].mean(0), 0, atol=1e-6)


def test_unresolved_generation_layouts_cannot_be_partial_diffusion_seeds(tiny_model, on_cpu):
    with pytest.raises(ValueError, match="resolved finite CA/reference"):
        trajectory(tiny_model, 3, key=KEY, cfg=CFG)
    features = features_from_condition(3)
    with pytest.raises(ValueError, match="resolved finite CA/reference"):
        trajectory(tiny_model, features, key=KEY, cfg=CFG)


def test_partial_generate_helper_and_segmented_search_use_the_same_trajectory(tiny_model, on_cpu):
    atoms = protein()
    atoms.chain_id = np.repeat(["A", "A", "T"], 5)
    original = atoms.coord.copy()
    layout, initial, steps = jax.random.split(KEY, 3)
    features = features_from_partial_structure(atoms)
    run = trajectory(tiny_model, features, key=layout, cfg=CFG, pad_to=5)
    state = run.init(key=initial)
    full = advance(run, state, 0, 2, steps)
    resumed = advance(run, advance(run, state, 0, 1, steps), 1, 2, steps)
    for a, b in zip(full[:-1], resumed[:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    expected = output(run, full)
    actual = partial_diffuse(tiny_model, atoms, key=KEY, cfg=BASE, fraction=0.5, pad_to=5, precision="fp32")
    direct = generate(tiny_model, atoms, key=KEY, cfg=CFG, pad_to=5, precision="fp32", staged=False)
    for sample in (actual, direct):
        np.testing.assert_allclose(sample.coordinates, expected.coordinates, atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(sample.sequence, expected.sequence)
        assert sample.residue_type[2] == RESIDUE_INDEX["ALA"]
        assert np.isfinite(sample.coordinates).all()
        np.testing.assert_array_equal(sample.atom_mask[3:], False)
    next_features = features_from_partial_structure(to_atom_array(actual))
    assert len(next_features["design_rows"]) == 2
    np.testing.assert_array_equal(atoms.coord, original)
    assert BASE.partial_trajectory_fraction_steps is None


class Compactness(BatchLoss):
    def __call__(self, samples, *, key):
        return jnp.square(samples.coordinates[:, :2, 1]).sum((1, 2)), {}


def test_partial_search_lookahead_guidance_and_native_sequence_pools(tiny_model, on_cpu):
    guide = Guidance(ActualRadiusOfGyration(target_radius=1))
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, guidance=guide, pad_to=5)
    result = beam_search(run, Compactness(), key=KEY, checkpoints=(1, 2), beam_width=1, n_branch=2, lookahead_steps=1)
    assert np.isfinite(result.best(1).values).all()
    backend = RFD4SequenceSampler(tiny_model, run)
    assert backend.trajectory.cfg.partial_trajectory_fraction_steps is None
    assert backend.trajectory.num_steps == BASE.num_steps
    assert backend.trajectory.partial_center is None


@pytest.mark.parametrize("options", [{"design_rows": []}, {"fixed_mask": np.array([True])}])
def test_invalid_seed_design_selectors_fail_early(options):
    with pytest.raises(ValueError, match=r"design_rows|design rows|fixed_mask"):
        features_from_partial_structure(protein(), **options)
