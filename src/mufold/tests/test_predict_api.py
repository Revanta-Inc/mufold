import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biotite.structure.io import pdbx
from tensorferry import exists

from mufold import Assembly, Component, Ligand, PadTo, Protein
from mufold.models import boltz2, esmfold2, mol1, opendde, promera, protenix2
from mufold.output import write_prediction
from mufold.weights import repo_path


def test_unified_pad_to_validation() -> None:
    pad = PadTo(
        tokens=np.int64(64),  # ty: ignore[invalid-argument-type]
        atoms=512,
        msa_rows=16,
        structural_tokens=128,
        chains=2,
        token_atoms=14,
        lm_length=64,
    )
    assert type(pad.tokens) is int
    assert pad.masked_centering is True
    for bad in (
        {"tokens": 0, "atoms": 32},
        {"tokens": 32, "atoms": -1},
        {"tokens": True, "atoms": 32},
        {"tokens": 32, "atoms": 32, "msa_rows": 0},
        {"tokens": 32, "atoms": 32, "structural_tokens": 0},
    ):
        with pytest.raises(ValueError, match="positive integer"):
            PadTo(**bad)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="at least one job"):
        PadTo.fit([])
    with pytest.raises(TypeError, match="PreparedJob"):
        PadTo.fit([Assembly([Protein("ACDE")], name="raw")])


def _assert_written_chem_comp(prediction, out_dir, expected_code: str, expected_formula: str) -> None:
    samples = prediction.samples()
    assert samples
    for s in samples:
        assert s.ranking_score is not None
        assert np.isfinite(s.ranking_score)
        assert expected_code in s.components
    manifest = write_prediction(prediction, out_dir, name="test")
    summary = json.loads(manifest.samples[0].summary.read_text())
    assert summary["ranking_score"] == pytest.approx(samples[int(prediction.ranking[0])].ranking_score)
    cif = pdbx.CIFFile.read(manifest.samples[0].structure)
    chem_comp = cif.block["chem_comp"]
    formulas = dict(zip(chem_comp["id"].as_array(), chem_comp["formula"].as_array(), strict=True))
    assert formulas[expected_code] == expected_formula


def test_boltz2_raw_and_prepared_job_components_and_msa_padding(tmp_path) -> None:
    from mufold.models.boltz2.config import InferenceConfig
    from mufold.models.boltz2.data.features import pad_features
    from mufold.models.boltz2.data.mols import default_store_path
    from mufold.models.boltz2.tests.test_predict import toy_model

    if not exists(default_store_path()):
        pytest.skip("no boltz2 molecule store")

    comp = Component.from_smiles("CCO", code="ETOH", seed=0)
    a3m = ">q\nMKTAY\n>h1\nMKTGY\n"
    job = Assembly(
        [Protein("MKTAY", ids="A", unpaired_msa=a3m), Ligand(comp, ids="B"), Ligand(smiles="CC=O", ids="C")],
        name="boltz_api",
    )
    model = toy_model()
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=1)

    boltz2.precompile(eqx.filter_eval_shape(lambda: model), job, cfg=cfg, precision="fp32", kernel="xla")
    raw_res = boltz2.predict(model, job, cfg=cfg, precision="fp32", kernel="xla")
    _assert_written_chem_comp(raw_res, tmp_path / "boltz_raw", "ETOH", "C2 H6 O")
    _assert_written_chem_comp(raw_res, tmp_path / "boltz_raw_smiles", "LIG1", "C2 H4 O")

    prepared = boltz2.features_for_job(job, seed=0)
    prep_res = boltz2.predict(model, prepared, cfg=cfg, precision="fp32", kernel="xla")
    assert prep_res.coords.shape == raw_res.coords.shape
    prep_padded = boltz2.features_for_job(
        job, seed=0, max_tokens=prepared.n_token + 4, max_atoms=prepared.n_allocated_atom + 32
    )
    prep_padded_res = boltz2.predict(model, prep_padded, cfg=cfg, precision="fp32", kernel="xla")
    assert prep_padded_res.coords.shape == raw_res.coords.shape
    assert prep_padded_res.distogram_distribution is not None
    assert prep_res.distogram_distribution is not None
    np.testing.assert_allclose(
        np.asarray(prep_padded_res.distogram_distribution.logits)[: prepared.n_token, : prepared.n_token],
        np.asarray(prep_res.distogram_distribution.logits),
        atol=1e-4,
        rtol=1e-4,
    )
    with pytest.raises(TypeError, match="JobFeatures"):
        boltz2.predict(model, prepared, method="xray", cfg=cfg, precision="fp32")

    padded_msa = pad_features(prepared.features, max_msa_rows=prepared.features["msa"].shape[0] + 4)
    assert padded_msa["msa"].shape[0] == prepared.features["msa"].shape[0] + 4
    assert np.all(padded_msa["msa_mask"][prepared.features["msa"].shape[0] :] == 0)

    from mufold.models.boltz2 import inference as boltz2_inf

    small_job = Assembly([Protein("ACDE", ids="A")], name="boltz_small")
    small_prepared = boltz2.features_for_job(small_job, seed=0)
    shared_pad = PadTo.fit([small_prepared, prepared], atom_multiple=32)
    boltz2_inf.compilation_cache.clear()
    boltz2.precompile(
        eqx.filter_eval_shape(lambda: model), small_prepared, cfg=cfg, precision="fp32", kernel="xla", pad_to=shared_pad
    )
    assert len(boltz2_inf.compilation_cache) == 1
    for item in (small_prepared, prepared):
        pad_res = boltz2.predict(model, item, cfg=cfg, precision="fp32", kernel="xla", pad_to=shared_pad)
        assert pad_res.coords.shape == (1, item.n_atom, 3)
        if pad_res.pbfactor is not None:
            assert pad_res.pbfactor.shape[0] == item.n_token
    assert len(boltz2_inf.compilation_cache) == 1


def test_protenix2_and_mol1_raw_job_namespace_and_smiles_cif(tmp_path) -> None:
    from mufold.models.protenix2.inference import FoldOptions
    from mufold.models.protenix2.tests._tiny import tiny_model
    from mufold.nn.alphafold3.sampler import SamplerConfig

    if not exists(repo_path("protenix2", "conformers.npz")):
        pytest.skip("no protenix2 conformer store")

    job = Assembly([Protein("ACDE", ids="A"), Ligand(smiles="CCO", ids="B")], name="px_api")
    model = tiny_model()
    opts: FoldOptions = {
        "precision": "fp32",
        "sampler": SamplerConfig(num_steps=2, num_samples=1),
        "recycling_steps": 0,
        "msa_sampling": False,
        "mc_dropout": False,
        "trimul_kernel": "xla",
        "triattn_kernel": "xla",
    }

    res = protenix2.predict(model, job, **opts)
    assert res.job is not None
    assert res.job.conformer_namespace == "protenix2"
    _assert_written_chem_comp(res, tmp_path / "protenix_raw", "l01", "C2 H6 O")

    if exists(repo_path("mol1", "conformers.npz")):
        mol_res = mol1.predict(model, job, **opts)
        assert mol_res.job is not None
        assert mol_res.job.conformer_namespace == "mol1"
        _assert_written_chem_comp(mol_res, tmp_path / "mol1_raw", "l01", "C2 H6 O")


def test_opendde_raw_job_and_smiles_cif(tmp_path) -> None:
    from mufold.models.opendde.config import ModelConfig, StageConfig
    from mufold.models.opendde.data.ccd import get_component
    from mufold.models.opendde.model.opendde import OpenDDE
    from mufold.nn.alphafold3.sampler import SamplerConfig

    try:
        if get_component("ALA") is None:
            pytest.skip("no opendde conformer store")
    except FileNotFoundError:
        pytest.skip("no opendde conformer store")

    cfg = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=1,
        n_heads=4,
        c_m=8,
        msa_n_blocks=1,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        atom_encoder=StageConfig(1, 2),
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(1)
    model = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )
    job = Assembly([Protein("ACDE", ids="A"), Ligand(smiles="CCO", ids="B")], name="od_api")
    res = opendde.predict(
        model,
        job,
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        precision="fp32",
        trimul_kernel="xla",
        triattn_kernel="xla",
    )
    _assert_written_chem_comp(res, tmp_path / "opendde_raw", "LIG1", "C2 H6 O")


def test_promera_raw_and_prepared_job_and_smiles_cif(tmp_path) -> None:
    from mufold.models.promera.config import (
        Dims,
        InferenceConfig,
        MSAConfig,
        PairformerConfig,
        PromeraConfig,
        ScoreModelConfig,
    )
    from mufold.models.promera.model import PromeraModel

    if not exists(repo_path("promera", "ccd_ideal.npz")):
        pytest.skip("no promera ccd store")

    cfg = PromeraConfig(
        dims=Dims(atom_s=16, atom_z=4, token_s=16, token_z=8),
        input_embedder_atom_encoder_depth=0,
        input_embedder_atom_encoder_heads=2,
        msa=MSAConfig(msa_s=8, msa_blocks=1, pairwise_head_width=4, pairwise_num_heads=2),
        pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        confidence_pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        contact_pairformer=PairformerConfig(num_blocks=1, num_heads=2, pairwise_head_width=4, pairwise_num_heads=2),
        score_model=ScoreModelConfig(
            dim_fourier=16,
            atom_encoder_depth=1,
            atom_encoder_heads=2,
            token_transformer_depth=1,
            token_transformer_heads=2,
            atom_decoder_depth=1,
            atom_decoder_heads=2,
            conditioning_transition_layers=1,
        ),
    )
    shape = eqx.filter_eval_shape(PromeraModel, cfg, key=jax.random.key(0))
    rng = np.random.default_rng(2)
    model = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x, shape
    )
    job = Assembly([Protein("ACDE", ids="A"), Ligand(smiles="CCO", ids="B")], name="pm_api")
    inf = InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=1)

    res = promera.predict(model, job, cfg=inf, kernel="xla", precision="fp32")
    _assert_written_chem_comp(res, tmp_path / "promera_raw", "LIG1", "C2 H6 O")

    prepared = promera.features_for_job(job, rng=np.random.RandomState(0))
    prep_res = promera.predict(model, prepared, cfg=inf, kernel="xla", precision="fp32")
    assert prep_res.coords.shape == res.coords.shape
    with pytest.raises(TypeError, match="JobFeatures"):
        promera.predict(model, prepared, epitopes={"A": [1]}, cfg=inf, kernel="xla", precision="fp32")


def test_esmfold2_raw_job_and_smiles_cif(tmp_path) -> None:
    from mufold.models.esmfold2.inference import SamplerConfig
    from mufold.models.esmfold2.tests._fixtures import CCD_STORE, random_lm_states, tiny_model

    if not exists(CCD_STORE):
        pytest.skip("no esmfold2 conformer store")

    job = Assembly([Protein("ACDE", ids="A"), Ligand(smiles="CCO", ids="B")], name="ef_api")
    prepared = esmfold2.features_for_job(job, ccd=CCD_STORE)
    model = tiny_model("release")
    lm = random_lm_states(prepared.n_token)
    res = esmfold2.predict(
        model,
        prepared,
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        lm_hidden_states=lm,
    )
    _assert_written_chem_comp(res, tmp_path / "esmfold2_prep", "LIG1", "C2 H6 O")

    raw_res = esmfold2.predict(
        model,
        job,
        sampler=SamplerConfig(num_steps=2, num_samples=1),
        recycling_steps=0,
        lm_hidden_states=lm,
    )
    assert raw_res.coords.shape == res.coords.shape
