import dataclasses
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.inference import PadTo, SamplerConfig, precompile, predict
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, needs_ccd_store, random_lm_states, tiny_model

pytestmark = needs_ccd_store


@pytest.fixture(scope="module")
def job():
    return features_for_job(Assembly([Protein("MKTAYIAKQR"), Ligand("ATP")], name="pair"), ccd=CCD_STORE)


@pytest.fixture(scope="module")
def quick(job):
    return {
        "sampler": SamplerConfig(num_steps=3, num_samples=1),
        "recycling_steps": 1,
        "lm_hidden_states": random_lm_states(job.n_token),
    }


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_predict_returns_a_scored_set_of_samples(kind, job):
    model = tiny_model(kind)
    sampler = SamplerConfig(num_steps=4, num_samples=3)
    result = predict(
        model,
        job,
        key=jax.random.key(1),
        sampler=sampler,
        recycling_steps=1,
        lm_hidden_states=random_lm_states(job.n_token),
    )
    assert result.coords.shape == (3, job.n_allocated_atom, 3)
    assert result.distogram_logits.shape[:2] == (job.n_token, job.n_token)
    assert result.confidence.plddt_atom.shape == (3, job.n_atom)
    assert result.confidence.plddt_token.shape == (3, job.n_token)
    assert result.confidence.plddt_logits is None
    assert (result.confidence.pde is None) == (kind == "experimental")
    assert np.isfinite(np.asarray(result.coords)).all()
    assert len(result.summaries) == 3
    assert sorted(result.ranking.tolist()) == [0, 1, 2]
    plddt = np.asarray(result.confidence.plddt_atom)
    assert (plddt >= 0).all()
    assert (plddt <= 1).all()


def test_samples_are_the_summaries_and_the_written_structure_in_the_shared_form(job):
    sampler = SamplerConfig(num_steps=3, num_samples=2)
    result = predict(
        tiny_model("release"),
        job,
        key=jax.random.key(1),
        sampler=sampler,
        recycling_steps=1,
        lm_hidden_states=random_lm_states(job.n_token),
    )
    samples = result.samples()
    real = np.asarray(job.features["atom_attention_mask"], bool)
    assert [s.index for s in samples] == [0, 1]
    for s, summary in zip(samples, result.summaries, strict=True):
        assert s.n_atom == job.n_atom
        assert s.n_token == job.n_token
        np.testing.assert_array_equal(s.atoms.coord, np.asarray(result.coords[s.index])[real])
        assert s.plddt_atom is not None
        np.testing.assert_allclose(s.plddt_atom, result.confidence.plddt_atom[s.index], rtol=1e-6)
        np.testing.assert_allclose(s.atoms.b_factor, 100.0 * result.confidence.plddt_atom[s.index], rtol=1e-5)
        assert s.plddt_token is not None
        np.testing.assert_allclose(s.plddt_token, summary.plddt, rtol=1e-6)
        np.testing.assert_allclose(s.plddt_token, result.confidence.plddt_token[s.index], rtol=1e-6)
        np.testing.assert_array_equal(s.pae, summary.pae)
        assert (s.ptm, s.iptm) == (summary.ptm, summary.iptm)
    tokens = samples[0]
    assert tokens.token_mol_type.tolist() == ["protein"] * 10 + ["ligand"] * (job.n_token - 10)
    assert tokens.chain_ids == tuple(c.chain_id for c in job.chains)
    assert tokens.token_res_id[:10].tolist() == list(range(1, 11))
    with pytest.raises(ValueError, match="carries no job"):
        dataclasses.replace(result, job=None).samples()


def test_same_key_same_structure_and_different_key_different_structure(job, quick, on_cpu):
    model = tiny_model("experimental")
    a = predict(model, job, key=jax.random.key(1), **quick).coords
    b = predict(model, job, key=jax.random.key(1), **quick).coords
    c = predict(model, job, key=jax.random.key(2), **quick).coords
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert not np.allclose(np.asarray(a), np.asarray(c))


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_pair_steering_uses_the_recurrence_carry(kind):
    from mufold.models.esmfold2.inference import steered_predict
    from mufold.tests._steering import check_prediction

    job = features_for_job(Assembly([Protein("ACDE")], name="steering"), ccd=CCD_STORE)
    check_prediction(
        predict,
        steered_predict,
        tiny_model(kind),
        job,
        precision="fp32",
        kernel="xla",
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        lm_dropout=0.0,
        lm_hidden_states=random_lm_states(job.n_token),
    )


def test_a_model_without_esmc_and_without_hidden_states_is_refused(job):
    with pytest.raises(ValueError, match="no ESM-C"):
        predict(tiny_model("experimental"), job, key=jax.random.key(0))


def test_hidden_states_may_be_bfloat16(job, quick):
    options = quick | {"recycling_steps": 0, "lm_hidden_states": quick["lm_hidden_states"].astype(jnp.bfloat16)}
    result = predict(tiny_model("experimental"), job, key=jax.random.key(1), **options)
    assert np.isfinite(np.asarray(result.coords)).all()


@pytest.mark.parametrize("entrypoint", [predict, precompile])
@pytest.mark.parametrize("axis", [0, 1, 2, None], ids=["tokens", "layers", "channels", "extra-batch"])
@pytest.mark.parametrize("padded", [False, True])
def test_cached_hidden_states_cannot_broadcast_or_have_an_extra_batch(entrypoint, axis, padded, job, quick):
    states = quick["lm_hidden_states"]
    invalid = states[None] if axis is None else states[tuple(slice(1) if i == axis else slice(None) for i in range(3))]
    options = quick | {"lm_hidden_states": invalid}
    if padded:
        options["pad_to"] = PadTo(job.n_token + 4, job.n_allocated_atom + 32, 1)
    with pytest.raises(ValueError, match="lm_hidden_states must have shape"):
        entrypoint(tiny_model("experimental"), job, key=jax.random.key(0), **options)


@pytest.mark.parametrize("entrypoint", [predict, precompile])
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_, jnp.complex64])
def test_cached_hidden_states_require_a_floating_dtype(entrypoint, dtype, job, quick):
    options = quick | {"lm_hidden_states": quick["lm_hidden_states"].astype(dtype)}
    with pytest.raises(ValueError, match="lm_hidden_states must have a floating-point dtype"):
        entrypoint(tiny_model("experimental"), job, key=jax.random.key(0), **options)


MSA_DIR = Path(__file__).resolve().parents[2] / "opendde" / "tests" / "fixtures" / "msa_pairing"


@pytest.mark.skipif(not (MSA_DIR / "alpha_unpaired.a3m").exists(), reason="no tracked hemoglobin a3m files")
@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_real_alignments_reach_the_trunk(kind):
    sequences = json.loads((MSA_DIR / "sequences.json").read_text())

    def entry(name: str, chain: str, *, aligned: bool) -> Protein:
        if not aligned:
            return Protein(sequences[name], ids=chain)
        return Protein(
            sequences[name],
            ids=chain,
            unpaired_msa=(MSA_DIR / f"{name}_unpaired.a3m").read_text(),
            paired_msa=(MSA_DIR / f"{name}_pair.a3m").read_text(),
        )

    pair = [("alpha", "A"), ("beta", "B")]
    with_msa = features_for_job(Assembly([entry(n, c, aligned=True) for n, c in pair], name="hb"), ccd=CCD_STORE)
    without = features_for_job(Assembly([entry(n, c, aligned=False) for n, c in pair], name="hb"), ccd=CCD_STORE)
    assert with_msa.features["msa"].shape[0] > 8 > without.features["msa"].shape[0]
    model = tiny_model(kind)
    kwargs: dict[str, Any] = {"sampler": SamplerConfig(num_steps=3, num_samples=1), "recycling_steps": 1}
    a = predict(model, with_msa, key=jax.random.key(1), lm_hidden_states=random_lm_states(with_msa.n_token), **kwargs)
    b = predict(model, without, key=jax.random.key(1), lm_hidden_states=random_lm_states(without.n_token), **kwargs)
    assert np.isfinite(np.asarray(a.coords)).all()
    assert not np.allclose(np.asarray(a.distogram_logits), np.asarray(b.distogram_logits))


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_disable_msa_features_zeros_profile_and_deletion_mean(kind, job):
    model = tiny_model(kind, disable_msa_features=True)
    f = dict(job.features)
    f_alt = f | {
        "profile": np.full((job.n_token, 33), 0.25, dtype=np.float32),
        "deletion_mean": np.ones((job.n_token,), dtype=np.float32),
    }
    in_a = model.embed_inputs(f)
    in_b = model.embed_inputs(f_alt)
    np.testing.assert_array_equal(np.asarray(in_a.s_inputs), np.asarray(in_b.s_inputs))
    np.testing.assert_array_equal(np.asarray(in_a.z_init), np.asarray(in_b.z_init))
    np.testing.assert_array_equal(np.asarray(in_a.s_inputs)[:, -34:], 0.0)


def test_non_prefix_padded_job_steering_samples_and_design_rejection():
    from mufold.design import PairContacts
    from mufold.models.esmfold2.data.pipeline import JobFeatures
    from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures
    from mufold.models.esmfold2.inference import steered_predict
    from mufold.steering import SteeringConfig

    base = features_for_job(Assembly([Protein("ACDE", ids="A")], name="prep"), ccd=CCD_STORE)
    f = dict(base.features)
    # Prepend one padded token slot (non-prefix token_mask: [False, True, True, True, True]).
    n_tok = base.n_token
    padded = {}
    for k, v in f.items():
        arr = np.asarray(v)
        if k == "token_bonds":
            padded[k] = np.pad(arr, ((1, 0), (1, 0), (0, 0)))
        elif k in ("msa", "has_deletion", "deletion_value", "msa_attention_mask"):
            padded[k] = np.pad(arr, ((0, 0), (1, 0)))
        elif k == "atom_to_token":
            padded[k] = np.where(np.asarray(f["atom_attention_mask"], bool), arr + 1, 0)
        elif arr.ndim >= 1 and arr.shape[0] == n_tok and not k.startswith(("ref_", "atom_")):
            padded[k] = np.pad(arr, ((1, 0), *[(0, 0)] * (arr.ndim - 1)))
        else:
            padded[k] = arr
    prep = JobFeatures(base.name, padded, base.atom_array, base.chains, base.tokens, components=base.components)
    assert prep.token_mask.tolist() == [False, True, True, True, True]

    with pytest.raises(ValueError, match="unpadded"):
        ESMFold2DesignFeatures(prep, np.arange(n_tok))

    pairs = prep.resolve_pairs([(("A", 1), ("A", 4))])
    assert pairs.tolist() == [[1, 4]]
    objective = PairContacts(pairs, cutoff=8.0)
    model = tiny_model("release")
    opts: dict[str, Any] = {
        "precision": "fp32",
        "trimul_kernel": "xla",
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "recycling_steps": 0,
        "lm_dropout": 0.0,
        "lm_hidden_states": random_lm_states(prep.n_allocated_token),
    }
    for cfg in (SteeringConfig(steps=0), SteeringConfig(steps=1, rounds=1, lookahead=1)):
        result, report = steered_predict(model, prep, objective=objective, key=0, config=cfg, **opts)
        (sample,) = result.samples()
        assert int(sample.atom_token.max()) == n_tok - 1
        assert result.distogram_distribution.atom_token is not None
        np.testing.assert_array_equal(result.distogram_distribution.atom_token, sample.atom_token)
        assert report.sampled_pair_distances is not None
        rep_atoms = prep.distogram_atom
        expected = np.linalg.norm(sample.atoms.coord[rep_atoms[0]] - sample.atoms.coord[rep_atoms[3]])
        np.testing.assert_allclose(report.sampled_pair_distances[0, 0], expected, atol=1e-5)
