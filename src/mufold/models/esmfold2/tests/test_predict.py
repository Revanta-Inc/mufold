import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.design import PairContacts
from mufold.models.esmfold2.data import features_for_job
from mufold.models.esmfold2.data.pipeline import JobFeatures
from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures
from mufold.models.esmfold2.inference import PadTo, SamplerConfig, precompile, predict, steered_predict
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, needs_ccd_store, random_lm_states, tiny_model
from mufold.steering import SteeringConfig

pytestmark = needs_ccd_store
MSA_DIR = Path(__file__).resolve().parents[2] / "opendde" / "tests" / "fixtures" / "msa_pairing"


@pytest.fixture(scope="module")
def job():
    return features_for_job(Assembly([Protein("MKTAYIAKQR"), Ligand("ATP")]), ccd=CCD_STORE)


@pytest.fixture(scope="module")
def quick(job):
    return {
        "sampler": SamplerConfig(num_steps=3, num_samples=1),
        "recycling_steps": 1,
        "lm_hidden_states": random_lm_states(job.n_token),
    }


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_experimental_and_release_pde_contract(kind, job):
    result = predict(
        tiny_model(kind),
        job,
        key=jax.random.key(1),
        sampler=SamplerConfig(num_steps=4, num_samples=3),
        recycling_steps=1,
        lm_hidden_states=random_lm_states(job.n_token),
    )
    assert result.coords.shape == (3, job.n_allocated_atom, 3)
    assert (result.confidence.pde is None) == (kind == "experimental")
    assert len(result.summaries) == 3
    assert sorted(result.ranking.tolist()) == [0, 1, 2]
    for sample, summary, table in zip(
        result.samples(), result.summaries, result.confidence.chain_pair_iptm, strict=True
    ):
        scored_on_a, scored_on_b = summary.pair_chains_iptm[0, 1], summary.pair_chains_iptm[1, 0]
        assert scored_on_a != scored_on_b
        assert (table[0, 1], table[1, 0]) == (scored_on_b, scored_on_a)
        assert sample.chain_pair_iptm == {"A": {"B": scored_on_b}, "B": {"A": scored_on_a}}


def test_a_model_without_esmc_and_without_hidden_states_is_refused(job):
    with pytest.raises(ValueError, match="no ESM-C"):
        predict(tiny_model("experimental"), job, key=jax.random.key(0))


def test_hidden_states_may_be_bfloat16(job, quick):
    opts = quick | {"recycling_steps": 0, "lm_hidden_states": quick["lm_hidden_states"].astype(jnp.bfloat16)}
    assert np.isfinite(np.asarray(predict(tiny_model("experimental"), job, key=jax.random.key(1), **opts).coords)).all()


@pytest.mark.parametrize("entrypoint", [predict, precompile])
@pytest.mark.parametrize("axis", [0, 1, 2, None], ids=["tokens", "layers", "channels", "extra-batch"])
@pytest.mark.parametrize("padded", [False, True])
def test_cached_hidden_states_cannot_broadcast_or_have_an_extra_batch(entrypoint, axis, padded, job, quick):
    states = quick["lm_hidden_states"]
    invalid = states[None] if axis is None else states[tuple(slice(1) if i == axis else slice(None) for i in range(3))]
    opts = (
        quick
        | {"lm_hidden_states": invalid}
        | ({"pad_to": PadTo(job.n_token + 4, job.n_allocated_atom + 32, 1)} if padded else {})
    )
    with pytest.raises(ValueError, match="lm_hidden_states must have shape"):
        entrypoint(tiny_model("experimental"), job, key=jax.random.key(0), **opts)


@pytest.mark.parametrize("entrypoint", [predict, precompile])
@pytest.mark.parametrize("dtype", [jnp.int32, jnp.bool_, jnp.complex64])
def test_cached_hidden_states_require_a_floating_dtype(entrypoint, dtype, job, quick):
    opts = quick | {"lm_hidden_states": quick["lm_hidden_states"].astype(dtype)}
    with pytest.raises(ValueError, match="lm_hidden_states must have a floating-point dtype"):
        entrypoint(tiny_model("experimental"), job, key=jax.random.key(0), **opts)


@pytest.mark.skipif(not (MSA_DIR / "alpha_unpaired.a3m").exists(), reason="no tracked hemoglobin a3m files")
@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_real_alignments_reach_the_trunk(kind):
    seqs = json.loads((MSA_DIR / "sequences.json").read_text())

    def entry(name: str, chain: str, *, aligned: bool) -> Protein:
        if not aligned:
            return Protein(seqs[name], ids=chain)
        return Protein(
            seqs[name],
            ids=chain,
            unpaired_msa=(MSA_DIR / f"{name}_unpaired.a3m").read_text(),
            paired_msa=(MSA_DIR / f"{name}_pair.a3m").read_text(),
        )

    pair = [("alpha", "A"), ("beta", "B")]
    with_msa = features_for_job(Assembly([entry(n, c, aligned=True) for n, c in pair]), ccd=CCD_STORE)
    without = features_for_job(Assembly([entry(n, c, aligned=False) for n, c in pair]), ccd=CCD_STORE)
    assert with_msa.features["msa"].shape[0] > 8 > without.features["msa"].shape[0]
    model, kw = tiny_model(kind), {"sampler": SamplerConfig(num_steps=3, num_samples=1), "recycling_steps": 1}
    a = predict(model, with_msa, key=jax.random.key(1), lm_hidden_states=random_lm_states(with_msa.n_token), **kw)
    b = predict(model, without, key=jax.random.key(1), lm_hidden_states=random_lm_states(without.n_token), **kw)
    assert np.isfinite(np.asarray(a.coords)).all()
    assert not np.allclose(np.asarray(a.distogram_logits), np.asarray(b.distogram_logits))


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_disable_msa_features_zeros_profile_and_deletion_mean(kind, job):
    model, f = tiny_model(kind, disable_msa_features=True), dict(job.features)
    f_alt = f | {
        "profile": np.full((job.n_token, 33), 0.25, np.float32),
        "deletion_mean": np.ones((job.n_token,), np.float32),
    }
    in_a, in_b = model.embed_inputs(f), model.embed_inputs(f_alt)
    np.testing.assert_array_equal(np.asarray(in_a.s_inputs), np.asarray(in_b.s_inputs))
    np.testing.assert_array_equal(np.asarray(in_a.z_init), np.asarray(in_b.z_init))
    np.testing.assert_array_equal(np.asarray(in_a.s_inputs)[:, -34:], 0.0)


def test_non_prefix_padded_job_steering_samples_and_design_rejection():
    base = features_for_job(Assembly([Protein("ACDE", ids="A")]), ccd=CCD_STORE)
    f, n_tok, padded = dict(base.features), base.n_token, {}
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
    prep = JobFeatures(padded, base.atom_array, base.chains, base.tokens, components=base.components)
    assert prep.token_mask.tolist() == [False, True, True, True, True]
    with pytest.raises(ValueError, match="unpadded"):
        ESMFold2DesignFeatures(prep, np.arange(n_tok))

    pairs = prep.resolve_pairs([(("A", 1), ("A", 4))])
    assert pairs.tolist() == [[1, 4]]
    opts: dict[str, Any] = {
        "precision": "fp32",
        "trimul_kernel": "xla",
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "recycling_steps": 0,
        "lm_dropout": 0.0,
        "lm_hidden_states": random_lm_states(prep.n_allocated_token),
    }
    for cfg in (SteeringConfig(steps=0), SteeringConfig(steps=1, rounds=1, lookahead=1)):
        result, report = steered_predict(
            tiny_model("release"), prep, objective=PairContacts(pairs, cutoff=8.0), key=0, config=cfg, **opts
        )
        (sample,) = result.samples()
        assert int(sample.atom_token.max()) == n_tok - 1
        assert result.distogram_distribution.atom_token is not None
        np.testing.assert_array_equal(result.distogram_distribution.atom_token, sample.atom_token)
        assert report.sampled_pair_distances is not None
        rep_atoms = prep.distogram_atom
        np.testing.assert_allclose(
            report.sampled_pair_distances[0, 0],
            np.linalg.norm(sample.atoms.coord[rep_atoms[0]] - sample.atoms.coord[rep_atoms[3]]),
            atol=1e-5,
        )
