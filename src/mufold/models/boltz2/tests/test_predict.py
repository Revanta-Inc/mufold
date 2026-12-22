from dataclasses import replace

import equinox as eqx
import jax
import numpy as np
import pytest
from highpairformer import jax as hpf_jax

from mufold import DNA, RNA, Assembly, Component, Ligand, PadTo, Protein, SoftInputs, SoftSequence
from mufold.design import PairContacts
from mufold.models.boltz2 import inference as boltz2_inf
from mufold.models.boltz2.config import InferenceConfig
from mufold.models.boltz2.data import features_for_job
from mufold.models.boltz2.data.features import pad_features
from mufold.models.boltz2.inference import Prediction, _pass_inputs, precompile, predict, steered_predict
from mufold.models.boltz2.steering import embed_inputs
from mufold.models.boltz2.tests._tiny import needs_store, tiny_model
from mufold.steering import SteeringConfig
from mufold.tests.test_predict_ports import _assert_written_chem_comp
from mufold.tests.test_stages import patch_fake_stages

pytestmark = needs_store
JOB = Assembly(
    [Protein("MKTAY", ids=("A", "C")), Ligand("EDO", ids=("B",)), DNA("ACG", ids=("D",)), RNA("GU", ids=("E",))]
)


@pytest.fixture(scope="module")
def padding() -> PadTo:
    fit = PadTo.fit([features_for_job(JOB)])
    return replace(fit, tokens=fit.tokens + 5, atoms=fit.atoms + 64)


@pytest.fixture(scope="module")
def result(padding) -> Prediction:
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=3)
    return predict(tiny_model(), JOB, key=jax.random.key(2), cfg=cfg, precision="fp32", pad_to=padding)


@pytest.mark.skipif(hpf_jax.active_backend() != "mlx", reason="requires MLX on Apple Silicon GPU")
def test_mlx_bf16_padded_samples_match_fp32(result, padding):
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=3)
    got = predict(tiny_model(), JOB, key=2, cfg=cfg, precision="bf16", pad_to=padding)
    for sample, ref in zip(got.coords, result.coords, strict=True):
        assert np.linalg.norm(sample - ref) < 1e-2 * np.linalg.norm(ref)
    np.testing.assert_allclose(got.confidence.plddt_token, result.confidence.plddt_token, atol=5e-3)


def test_padded_multimodal_samples_preserve_polymer_types(result, padding):
    assert padding.tokens > result.job.n_token
    assert padding.atoms > int(np.asarray(result.job.features["atom_pad_mask"]).sum()) == result.job.n_atom
    tokens = result.samples()[0]
    assert tokens.token_mol_type.tolist() == ["protein"] * 10 + ["ligand"] * 4 + ["dna"] * 3 + ["rna"] * 2
    assert tokens.chain_ids == ("A", "C", "B", "D", "E")
    assert tokens.token_res_id.tolist() == [1, 2, 3, 4, 5] * 2 + [1] * 4 + [1, 2, 3, 1, 2]


def test_chain_pair_tables_agree_on_the_aligned_chain(result):
    sample, table = result.samples()[0], result.confidence.chain_pair_iptm[0]
    assert not np.allclose(table, table.T)
    for i, aligned in enumerate(sample.chain_ids):
        for j, scored in enumerate(sample.chain_ids):
            assert sample.summary["pair_chains_iptm"][j][i] == table[i, j]
            assert i == j or sample.chain_pair_iptm[aligned][scored] == table[i, j]


def test_streaming_confidence_and_bf16_pair_threshold(monkeypatch):
    model, prepared = tiny_model(), features_for_job(Assembly([Protein("ACDE", ids="A")]))
    pad = replace(PadTo.fit([prepared]), tokens=prepared.n_token + 3, atoms=prepared.n_allocated_atom + 32)
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=2)

    stats = patch_fake_stages(monkeypatch, predict, "_compiled", pos=2)
    monkeypatch.setenv("MUFOLD_STREAM_CONFIDENCE_ABOVE", "1")
    res = predict(model, prepared, key=1, cfg=cfg, precision="fp32", kernel="xla", pad_to=pad)
    assert stats["calls"] == [1, 1, 2]
    assert stats["slice_views"] > 0
    assert isinstance(res.coords, np.ndarray)
    assert isinstance(res.distogram_logits, np.ndarray)
    assert res.coords.shape == (2, prepared.n_atom, 3)
    assert res.distogram_logits.shape[:2] == (prepared.n_token, prepared.n_token)
    assert res.confidence.pae is not None
    assert res.confidence.pae.shape == (2, prepared.n_token, prepared.n_token)

    monkeypatch.undo()
    monkeypatch.setenv("MUFOLD_BF16_PAIR_ABOVE", "1")
    emb = embed_inputs(model, _pass_inputs(model, prepared.features, cfg, kernel="xla", precision="bf16")[0], "bf16")
    assert emb.z_init is None
    assert emb.relpos is None
    steered, rep = steered_predict(
        model,
        prepared,
        objective=PairContacts([[0, 3]], cutoff=6.0),
        config=SteeringConfig(steps=1, release=1),
        key=1,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
    )
    assert rep.steps == 1
    assert np.isfinite(steered.coords).all()


def test_custom_components_msa_padding_shared_pad_and_atom_topology(tmp_path):
    comp = Component.from_smiles("CCO", code="ETOH", seed=0)
    job = Assembly(
        [
            Protein("MKTAY", ids="A", unpaired_msa=">q\nMKTAY\n>h1\nMKTGY\n"),
            Ligand(comp, ids="B"),
            Ligand(smiles="CC=O", ids="C"),
        ]
    )
    model, cfg = tiny_model(), InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=1)

    raw_res = predict(model, job, cfg=cfg, precision="fp32", kernel="xla")
    _assert_written_chem_comp(raw_res, tmp_path / "etoh", "ETOH", "C2 H6 O")
    _assert_written_chem_comp(raw_res, tmp_path / "smiles", "LIG1", "C2 H4 O")

    prepared = features_for_job(job, seed=0)
    prep_res = predict(model, prepared, cfg=cfg, precision="fp32", kernel="xla")
    padded = features_for_job(job, seed=0, max_tokens=prepared.n_token + 4, max_atoms=prepared.n_allocated_atom + 32)
    padded_res = predict(model, padded, cfg=cfg, precision="fp32", kernel="xla")
    assert padded_res.coords.shape == raw_res.coords.shape
    np.testing.assert_allclose(
        np.asarray(padded_res.distogram_distribution.logits)[: prepared.n_token, : prepared.n_token],
        np.asarray(prep_res.distogram_distribution.logits),
        atol=1e-4,
        rtol=1e-4,
    )

    padded_msa = pad_features(prepared.features, max_msa_rows=prepared.features["msa"].shape[0] + 4)
    assert padded_msa["msa"].shape[0] == prepared.features["msa"].shape[0] + 4
    assert np.all(padded_msa["msa_mask"][prepared.features["msa"].shape[0] :] == 0)

    small_prepared = features_for_job(Assembly([Protein("ACDE", ids="A")]), seed=0)
    shared_pad = PadTo.fit([small_prepared, prepared], atom_multiple=32)
    boltz2_inf.compilation_cache.clear()
    precompile(
        eqx.filter_eval_shape(lambda: model), small_prepared, cfg=cfg, precision="fp32", kernel="xla", pad_to=shared_pad
    )
    assert len(boltz2_inf.compilation_cache) == 1
    for item in (small_prepared, prepared):
        res = predict(model, item, cfg=cfg, precision="fp32", kernel="xla", pad_to=shared_pad)
        assert res.coords.shape == (1, item.n_atom, 3)
        assert res.pbfactor is None or res.pbfactor.shape[0] == item.n_token
    assert len(boltz2_inf.compilation_cache) == 1

    x_job, seq_wy = Assembly([Protein("XXXX", ids="A")]), SoftSequence("A", [{"W": 0.8, "Y": 0.2}] * 4)
    argmax_res = predict(
        model,
        x_job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        soft_inputs=SoftInputs(seq_wy, atom_topology="argmax"),
    )
    base_res = predict(
        model,
        x_job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        soft_inputs=SoftInputs(seq_wy, atom_topology="base_sequence"),
    )
    assert argmax_res.coords.shape[1] > base_res.coords.shape[1]
