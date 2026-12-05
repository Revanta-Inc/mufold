import os
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold.design import BatchLoss, Refolded, UnigramExcess, beam_search, sample_sequence
from mufold.models.rfd4 import Guidance, SamplerConfig, features_from_backbone, generate, inverse_fold, trajectory
from mufold.models.rfd4.constants import C_CENTROID, C_CRD, C_CRDGRP, C_INTCRD, C_SEQ, PROBABILITY_KEYS, RESIDUE_INDEX
from mufold.models.rfd4.data import prepare_features
from mufold.models.rfd4.diffusion import ca_noise, forward_marginal
from mufold.models.rfd4.model import EncoderTransformer, load_model
from mufold.models.rfd4.tests.test_data import disulfide_protein, protein
from mufold.models.rfd4.tests.test_search import advance, output

CFG = SamplerConfig(num_steps=4, tail_steps=0, recycling_steps=0, inverse_folding=True)
KEY = jax.random.key(30)


def test_backbone_builder_preserves_insertions_bonds_and_fixed_identities():
    atoms = disulfide_protein()
    atoms.res_id = np.repeat([11, 11, 12], 6)
    atoms.ins_code = np.repeat(["", "A", ""], 6)
    original = atoms.copy()
    f = features_from_backbone(atoms, design_rows=[0, 1], fixed_mask=np.array([False, True, False]), pad_to=5)
    np.testing.assert_array_equal(f[C_SEQ], [0, RESIDUE_INDEX["CYS"], RESIDUE_INDEX["CYS"], 0, 0])
    np.testing.assert_array_equal(f["design_rows"], [0, 1])
    np.testing.assert_array_equal(f["residue_index"][:3], [11, 11, 12])
    np.testing.assert_array_equal(f["insertion_code"][:3], [0, ord("A"), 0])
    assert f["bond_mask"][0, 2] == 1
    assert np.isnan(f[C_CRD]).all()
    assert np.isnan(f[C_INTCRD]).all()
    assert (f[C_CRDGRP] == -1).all()
    assert all(np.isnan(f[name][0]) for name in PROBABILITY_KEYS)
    assert not f["padding_mask"][3:].any()
    np.testing.assert_array_equal(atoms.coord, original.coord)
    np.testing.assert_array_equal(atoms.bonds.as_array(), original.bonds.as_array())


def test_ca_only_input_and_multiple_chains_are_supported():
    first = protein()
    second = protein()
    second.chain_id[:] = "U"
    second.coord += [0, 10, 0]
    atoms = first + second
    atoms = atoms[atoms.atom_name == "CA"]
    f = features_from_backbone(atoms, design_rows=[0, 1, 2])
    np.testing.assert_array_equal(f["chain_iid"], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(f[C_SEQ], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(f["atom37_mask"].sum(-1), 1)
    np.testing.assert_array_equal(f["coords"][:, 1], atoms.coord)


def test_discarded_sequences_do_not_change_entity_relationships_or_predictions(tiny_model, on_cpu):
    backbone = protein()
    backbone = backbone[backbone.atom_name == "CA"]
    chains = []
    for i, name in enumerate(("T", "U", "V", "W")):
        chain = backbone.copy()
        chain.chain_id[:] = name
        chain.coord += [0, i * 10, 0]
        chains.append(chain)
    atoms = chains[0] + chains[1] + chains[2] + chains[3]
    renamed = atoms.copy()
    renamed.res_name[[0, 3]] = ["ARG", "LYS"]
    fixed = np.zeros(len(atoms), bool)
    fixed[6] = True
    features = [features_from_backbone(a, design_rows=[0, 3, 6], fixed_mask=fixed) for a in (atoms, renamed)]
    expected = np.repeat([0, 1, 2, 2], 3)
    for f in features:
        entity = f["molecule_entity_id"]
        np.testing.assert_array_equal(entity[:, None] == entity[None, :], expected[:, None] == expected[None, :])
        assert f[C_SEQ][6] == RESIDUE_INDEX["ALA"]
    runs = [trajectory(tiny_model, f, key=KEY, cfg=CFG) for f in features]
    state = runs[0].init(key=jax.random.key(31))
    predict = eqx.filter_jit(lambda run, state: run._predict(state, jnp.int32(0)))
    predictions = [predict(run, state) for run in runs]
    for a, b in zip(jax.tree.leaves(predictions[0]), jax.tree.leaves(predictions[1]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_inverse_frame_moves_absolute_conditions_without_mutating_inputs(tiny_model, on_cpu):
    atoms = protein()
    atoms.coord += [50, -17, 23]
    f = features_from_backbone(atoms, pad_to=5)
    f[C_CRD][0, 1] = f["coords"][0, 1]
    f[C_CRDGRP][0, 1] = 0
    f[C_CENTROID][1] = [7, 8, 9]
    f = prepare_features(f) | {"design_rows": np.arange(3)}
    original = {name: value.copy() for name, value in f.items()}
    run = trajectory(tiny_model, f, key=KEY, cfg=CFG)
    assert run.inverse_center is not None
    assert run.inverse_ca is not None
    np.testing.assert_allclose(run.features[C_CRD][0, 1] + run.inverse_center, f[C_CRD][0, 1], atol=1e-6)
    np.testing.assert_allclose(run.features[C_CENTROID][1] + run.inverse_center, [7, 8, 9], atol=1e-6)
    np.testing.assert_array_equal(run.inverse_ca[:3], f["coords"][:3, 1])
    np.testing.assert_array_equal(run.inverse_center, f["coords"][0, 1])
    np.testing.assert_array_equal(run.features["coords"][0, 1], 0)
    for name, value in original.items():
        np.testing.assert_array_equal(f[name], value, err_msg=name)


@pytest.mark.parity
def test_forward_marginals_match_upstream_centering_and_masks(on_cpu):
    path = Path(__file__).parent / "fixtures/sampler.npz"
    if not path.exists():
        pytest.skip("capture with scripts/rfd4/capture_sampler.py")
    with np.load(path) as f:
        if "inverse.noise" not in f:
            pytest.skip("regenerate scripts/rfd4/capture_sampler.py for inverse-folding fixtures")
        features = {
            "padding_mask": jnp.asarray(f["inverse.present"]),
            "is_in_context_conditioning": jnp.asarray(f["inverse.context"]),
            "coord_cond_mask": jnp.asarray(f["inverse.absolute"]),
            "molecule_iid": jnp.asarray(f["inverse.molecules"]),
        }
        noise = ca_noise(
            jnp.asarray(f["inverse.noise"]),
            jnp.asarray(f["inverse.offsets"]),
            features,
            jnp.array([0, 1]),
            zero_com=True,
        )
        mask = features["padding_mask"] & ~features["is_in_context_conditioning"]
        for t in (0.0, 0.2, 0.9, 1.0):
            actual = forward_marginal(jnp.asarray(f["inverse.target"]), noise, jnp.asarray(t), mask)
            np.testing.assert_allclose(actual, f[f"inverse.marginal.{t}"], atol=2e-7, rtol=2e-6)


def test_every_step_resamples_backbone_independently_of_previous_state(tiny_model, on_cpu):
    run = trajectory(tiny_model, protein(), key=KEY, cfg=CFG, pad_to=5)
    resolved = np.asarray(run.features["atom37_mask"])
    np.testing.assert_allclose(np.asarray(run.features["coords"])[resolved].mean(0), 0, atol=1e-6)
    initial = run.init(key=jax.random.key(31))
    alternate = initial._replace(bb_ca=initial.bb_ca + jnp.arange(15).reshape(5, 3))
    key = jax.random.key(32)
    a = advance(run, initial, 0, 1, key)
    b = advance(run, alternate, 0, 1, key)
    np.testing.assert_array_equal(a.bb_ca, b.bb_ca)
    assert not np.allclose(a.bb_ca[:3], run.features["coords_nm"][:3, 1])
    other_draw = advance(run, initial, 0, 1, jax.random.key(33))
    assert not np.allclose(a.bb_ca[:3], other_draw.bb_ca[:3])
    next_a = advance(run, a, 1, 2, key)
    next_other = advance(run, other_draw, 1, 2, jax.random.key(33))
    assert not np.allclose(next_a.local_latents[:3], next_other.local_latents[:3])
    final = advance(run, initial, 0, run.num_steps, key)
    np.testing.assert_array_equal(final.bb_ca, run.features["coords_nm"][:, 1])
    np.testing.assert_array_equal(a.bb_ca[3:], 0)
    np.testing.assert_array_equal(final.local_latents[3:], 0)


def test_native_decode_restores_exact_ca_and_respects_fixed_sequence(tiny_model, on_cpu):
    atoms = protein()
    atoms.res_id = np.repeat([11, 11, 12], 5)
    atoms.ins_code = np.repeat(["", "A", ""], 5)
    fixed = np.array([False, True, False])
    f = features_from_backbone(atoms, fixed_mask=fixed)
    run = trajectory(tiny_model, f, key=KEY, cfg=CFG, pad_to=5)
    final = advance(run, run.init(key=jax.random.key(34)), 0, 4, jax.random.key(35))
    logits = jnp.full_like(final.sequence_logits, -100).at[:, RESIDUE_INDEX["VAL"]].set(100)
    sample = output(run, final._replace(sequence_logits=logits))
    np.testing.assert_array_equal(sample.coordinates[:3, 1], atoms.coord[atoms.atom_name == "CA"])
    np.testing.assert_array_equal(
        sample.residue_type[:3], [RESIDUE_INDEX["VAL"], RESIDUE_INDEX["ALA"], RESIDUE_INDEX["VAL"]]
    )
    np.testing.assert_array_equal(sample.insertion_code[:3], [0, ord("A"), 0])
    np.testing.assert_array_equal(sample.coordinates[3:], 0)
    assert np.isfinite(sample.coordinates).all()


def test_inverse_fold_copies_config_skips_encoder_and_accepts_samples(tiny_model, monkeypatch, on_cpu):
    def no_encoder(*args, **kwargs):
        raise AssertionError("inverse folding initializes sequence latents from noise")

    monkeypatch.setattr(EncoderTransformer, "__call__", no_encoder)
    cfg = replace(CFG, inverse_folding=False)
    atoms = protein()
    original = atoms.coord.copy()
    sample = inverse_fold(tiny_model, atoms, key=KEY, cfg=cfg, pad_to=5, precision="fp32")
    assert not cfg.inverse_folding
    np.testing.assert_array_equal(atoms.coord, original)
    np.testing.assert_array_equal(sample.coordinates[:3, 1], original[atoms.atom_name == "CA"])
    again = inverse_fold(tiny_model, sample, key=jax.random.key(36), cfg=cfg, pad_to=6, precision="fp32")
    np.testing.assert_array_equal(again.coordinates[:3, 1], sample.coordinates[:3, 1])


def test_inverse_generate_resumes_and_both_lookaheads_keep_input_backbone(tiny_model, on_cpu):
    layout, initial_key, key = jax.random.split(KEY, 3)
    atoms = protein()
    run = trajectory(tiny_model, atoms, key=layout, cfg=CFG, pad_to=5)
    initial = run.init(key=initial_key)
    full = advance(run, initial, 0, 4, key)
    prefix = advance(run, initial, 0, 2, key)
    resumed = advance(run, prefix, 2, 4, key)
    for a, b in zip(full[:-1], resumed[:-1], strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(jax.random.key_data(full.feature_key), jax.random.key_data(resumed.feature_key))
    samples = [
        output(run, full),
        generate(tiny_model, atoms, key=KEY, cfg=CFG, pad_to=5, precision="fp32"),
        eqx.filter_jit(lambda r, s: r.lookahead(s, jnp.int32(2), key=key, num_steps=10))(run, prefix),
        eqx.filter_jit(lambda r, s: r.lookahead(s, jnp.int32(2), key=key, num_steps=1))(run, prefix),
        eqx.filter_jit(lambda r, s: r.denoised(s, jnp.int32(2)))(run, prefix),
    ]
    for sample in samples:
        np.testing.assert_array_equal(sample.coordinates[:3, 1], atoms.coord[atoms.atom_name == "CA"])
        assert np.isfinite(sample.coordinates).all()
        assert not sample.atom_mask[3:].any()
    for sample in samples[1:3]:
        np.testing.assert_allclose(sample.coordinates, samples[0].coordinates, atol=2e-5, rtol=2e-5)


def test_latent_guidance_changes_sequences_latents_without_moving_ca(tiny_model, on_cpu):
    atoms = protein()
    guide = Guidance(UnigramExcess(), bb_ca=0, local_latents=0.1)
    guided = trajectory(tiny_model, atoms, key=KEY, cfg=CFG, guidance=guide)
    plain = eqx.tree_at(lambda r: r.guidance, guided, None)
    initial = guided.init(key=jax.random.key(37))
    key = jax.random.key(38)
    a, b = advance(guided, initial, 0, 1, key), advance(plain, initial, 0, 1, key)
    np.testing.assert_array_equal(a.bb_ca, b.bb_ca)
    assert np.linalg.norm(a.local_latents - b.local_latents) > 0
    np.testing.assert_array_equal(output(guided, a).coordinates[:, 1], atoms.coord[atoms.atom_name == "CA"])


class SequenceObjective(BatchLoss):
    def __call__(self, x, *, key):
        return jnp.square(x[..., 0] - 0.4).sum(-1), {}


@pytest.mark.parametrize("lookahead", ["rollout", "denoised"])
def test_inverse_folding_composes_with_batched_beam_search(tiny_model, lookahead, on_cpu):
    atoms = protein()
    run = trajectory(tiny_model, atoms, key=KEY, cfg=CFG, pad_to=5)
    result = beam_search(
        run,
        Refolded(sample_sequence, SequenceObjective()),
        key=jax.random.key(39),
        checkpoints=(2, 4),
        beam_width=2,
        n_branch=2,
        batch_size=2,
        reward_batch_size=1,
        lookahead=lookahead,
    )
    best = result.best(2)
    expected = np.broadcast_to(atoms.coord[atoms.atom_name == "CA"], (2, 3, 3))
    np.testing.assert_array_equal(best.samples.coordinates[:, :3, 1], expected)
    assert np.isfinite(best.values).all()


def test_incomplete_source_and_backbone_guidance_fail_before_sampling(tiny_model, on_cpu):
    with pytest.raises(ValueError, match="resolved finite CA"):
        trajectory(tiny_model, 3, key=KEY, cfg=CFG)
    with pytest.raises(ValueError, match=r"set guidance\.bb_ca=0"):
        trajectory(tiny_model, protein(), key=KEY, cfg=CFG, guidance=Guidance(UnigramExcess()))
    with pytest.raises(ValueError, match="inverse_folding must be a bool"):
        replace(CFG, inverse_folding="yes")


@pytest.mark.parametrize("rows", [[], [0, 0], [-1], [3], [0.5]])
def test_invalid_design_rows_are_rejected(rows):
    with pytest.raises(ValueError, match="distinct input residues"):
        features_from_backbone(protein(), design_rows=rows)


def test_released_native_inverse_folding_smoke(on_cpu):
    source = os.environ.get("RFD4_TEST_CHECKPOINT")
    if source is None:
        pytest.skip("set RFD4_TEST_CHECKPOINT to the published safetensors bundle")
    atoms = protein()
    sample = inverse_fold(
        load_model(source),
        atoms,
        key=KEY,
        cfg=replace(CFG, num_steps=3),
        fixed_mask=np.array([True, False, False]),
        precision="fp32",
    )
    np.testing.assert_array_equal(sample.coordinates[:, 1], atoms.coord[atoms.atom_name == "CA"])
    assert np.isfinite(sample.coordinates).all()
    assert sample.atom_mask[:, 1].all()
    assert sample.residue_type[0] == RESIDUE_INDEX["ALA"]
