from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from mufold import Assembly, Ligand, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.alphabet import AMINO_ACIDS
from mufold.models.bioemu2.config import tiny_config
from mufold.models.bioemu2.data import features_for_job
from mufold.models.bioemu2.predict import compilation_cache, embed, load_model, precompile, predict
from mufold.models.bioemu2.propagation import propagate_with_embeddings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    f = dict(np.load(FIXTURES / "model.npz"))
    weights = {k.removeprefix("weight."): v for k, v in f.items() if k.startswith("weight.")}
    dest = tmp_path_factory.mktemp("bioemu2_backfill") / "test.safetensors"
    save_file(weights, str(dest))
    return load_model(dest, config=tiny_config()).result()


def _one_hot(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, AMINO_ACIDS.index(ch)] = 1.0
    return arr


def test_mufold_job_acceptance_and_capability_rejection(model) -> None:
    job = Assembly([Protein("GW", ids="B"), Protein("DC", ids="T")], name="fj_complex")
    result = predict(model, job, key=3, sampling_steps=2, num_samples=1, trimul_kernel="xla", triattn_kernel="xla")
    assert result.n_sample == 1
    assert result.job.token_chain_id.tolist() == ["B", "B", "T", "T"]
    assert result.job.token_mol_type.tolist() == ["protein"] * 4
    assert np.isfinite(result.coordinates).all()

    with pytest.raises(ValueError, match="ligand"):
        features_for_job(Assembly([Protein("GW", ids="A"), Ligand("ATP", ids="B")], name="lig"))


def test_pad_to_matches_unpadded_and_reuses_compiled_cache(model) -> None:
    short_job = Assembly([Protein("GW", ids="A")], name="short")
    long_job = Assembly([Protein("GWDC", ids="A")], name="long")
    short_prep = features_for_job(short_job, window_size=4)
    long_prep = features_for_job(long_job, window_size=4)
    pad = PadTo.fit([short_prep, long_prep], atom_multiple=4)

    unpadded = predict(model, short_job, key=7, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")
    compilation_cache.clear()
    precompile(model, short_job, key=7, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", pad_to=pad)
    assert len(compilation_cache) == 1
    padded_short = predict(
        model, short_job, key=7, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", pad_to=pad
    )
    padded_long = predict(
        model, long_job, key=7, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", pad_to=pad
    )
    assert len(compilation_cache) == 1
    assert padded_short.distogram_logits.shape == unpadded.distogram_logits.shape
    assert padded_long.distogram_logits.shape == (4, 4, unpadded.distogram_logits.shape[-1])
    np.testing.assert_allclose(
        np.asarray(padded_short.distogram_logits), np.asarray(unpadded.distogram_logits), atol=1e-4, rtol=1e-4
    )


def test_soft_inputs_one_hot_parity_and_continuous_perturbation(model) -> None:
    job = Assembly([Protein("GW", ids="A"), Protein("DC", ids="B")], name="soft_bioemu")
    hard = predict(model, job, key=11, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")

    one_hot = SoftInputs(SoftSequence("A", _one_hot("GW")))
    soft_oh = predict(
        model, job, key=11, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", soft_inputs=one_hot
    )
    np.testing.assert_allclose(
        np.asarray(soft_oh.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-5, rtol=1e-5
    )
    assert soft_oh.rounded_residues == (RoundedResidue("A", 1, "G"), RoundedResidue("A", 2, "W"))
    assert soft_oh.metadata["rounded_residues"] == [
        {"chain_id": "A", "position": 1, "amino_acid": "G"},
        {"chain_id": "A", "position": 2, "amino_acid": "W"},
    ]

    mixed = SoftInputs(
        SoftSequence("A", [{"G": 0.6, "A": 0.4}], positions=[1]),
        straight_through=(),
    )
    soft_mix = predict(
        model, job, key=11, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", soft_inputs=mixed
    )
    assert np.isfinite(np.asarray(soft_mix.distogram_logits)).all()
    assert not np.allclose(np.asarray(soft_mix.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-6)
    assert soft_mix.rounded_residues == (RoundedResidue("A", 1, "G"),)


def test_embed_pad_to_and_propagate_with_embeddings(model) -> None:
    job = Assembly([Protein("GW", ids="A")], name="prop_pad")
    prep = features_for_job(job, window_size=4)
    pad = PadTo(tokens=6, atoms=64)
    emb = embed(model, job, recycling_steps=0, kernel="xla", mode="equilibrium", pad_to=pad)
    x0 = prep.atom_array.copy()
    x0.coord = np.random.default_rng(3).normal(size=(prep.n_atom, 3)).astype(np.float32)
    out = propagate_with_embeddings(model, emb, x0=x0, lag_time_ns=1.0, sampling_steps=2, key=2)
    assert out.coord.shape == (1, prep.n_atom, 3)
    assert np.isfinite(out.coord).all()


def test_unknown_residue_x_predict_and_base_sequence_soft_inputs(model) -> None:
    x_job = Assembly([Protein("XX", ids="A"), Protein("GX", ids="B")], name="bioemu_x")
    hard = predict(model, x_job, key=5, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla")
    assert np.isfinite(hard.coordinates).all()
    assert hard.job.atom_array.res_name[hard.job.atom_array.chain_id == "A"].tolist() == ["UNK"] * 10

    soft = SoftInputs(SoftSequence("A", _one_hot("GW")), atom_topology="base_sequence")
    out = predict(
        model, x_job, key=5, recycling_steps=0, sampling_steps=2, num_samples=1, kernel="xla", soft_inputs=soft
    )
    assert np.isfinite(out.coordinates).all()
    assert out.job.atom_array.res_name[out.job.atom_array.chain_id == "A"].tolist() == ["UNK"] * 10
    assert out.rounded_residues == (RoundedResidue("A", 1, "G"), RoundedResidue("A", 2, "W"))
