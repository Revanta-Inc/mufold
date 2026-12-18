import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold import Assembly, Ligand, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.alphabet import AMINO_ACIDS
from mufold.models import boltz2, esmfold2, mol1, opendde, promera, protenix2, simplefold2
from mufold.weights import repo_path


def _one_hot(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, AMINO_ACIDS.index(ch)] = 1.0
    return arr


def _assert_soft_metadata(res, expected: tuple[RoundedResidue, ...]) -> None:
    assert res.rounded_residues == expected
    assert res.metadata["rounded_residues"] == [r.as_dict() for r in expected]


def test_boltz2_soft_predict_argmax_and_base_sequence_topology() -> None:
    from mufold.models.boltz2.config import InferenceConfig
    from mufold.models.boltz2.data.mols import default_store_path
    from mufold.models.boltz2.tests.test_predict import toy_model

    if not exists(default_store_path()):
        pytest.skip("no boltz2 molecule store")

    model = toy_model()
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=2, diffusion_samples=1)
    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    hard = boltz2.predict(model, job, key=0, cfg=cfg, precision="fp32", kernel="xla")

    soft_oh = boltz2.predict(
        model,
        job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE"))),
    )
    assert soft_oh.distogram_distribution is not None
    assert hard.distogram_distribution is not None
    np.testing.assert_allclose(
        np.asarray(soft_oh.distogram_distribution.logits),
        np.asarray(hard.distogram_distribution.logits),
        atol=1e-4,
    )

    from mufold.models.boltz2 import inference as boltz2_inf

    pad = PadTo(tokens=16, atoms=128)
    mix = SoftInputs(SoftSequence("A", [{"A": 0.6, "W": 0.4}], positions=[1]), straight_through=())
    boltz2_inf.compilation_cache.clear()
    boltz2.precompile(
        eqx.filter_eval_shape(lambda: model),
        job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        pad_to=pad,
        soft_inputs=mix,
    )
    assert len(boltz2_inf.compilation_cache) == 1
    soft_mix = boltz2.predict(model, job, key=0, cfg=cfg, precision="fp32", kernel="xla", pad_to=pad, soft_inputs=mix)
    assert len(boltz2_inf.compilation_cache) == 1
    assert soft_mix.distogram_distribution is not None
    assert np.isfinite(np.asarray(soft_mix.distogram_distribution.logits)).all()
    assert not np.allclose(
        np.asarray(soft_mix.distogram_distribution.logits),
        np.asarray(hard.distogram_distribution.logits),
        atol=1e-6,
    )
    _assert_soft_metadata(soft_mix, (RoundedResidue("A", 1, "A"),))

    x_job = Assembly([Protein("XXXX", ids="A")])
    seq_wy = SoftSequence("A", [{"W": 0.8, "Y": 0.2}] * 4)
    argmax_res = boltz2.predict(
        model,
        x_job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        soft_inputs=SoftInputs(seq_wy, atom_topology="argmax"),
    )
    base_res = boltz2.predict(
        model,
        x_job,
        key=0,
        cfg=cfg,
        precision="fp32",
        kernel="xla",
        soft_inputs=SoftInputs(seq_wy, atom_topology="base_sequence"),
    )
    assert argmax_res.coords.shape[1] > base_res.coords.shape[1]


def test_protenix2_and_mol1_soft_predict() -> None:
    from mufold.models.protenix2.tests._tiny import tiny_model
    from mufold.nn.alphafold3.sampler import SamplerConfig

    if not exists(repo_path("protenix2", "conformers.npz")):
        pytest.skip("no protenix2 conformer store")

    model = tiny_model()
    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    def _run_px(pad_to: PadTo | None = None, soft_inputs: SoftInputs | None = None):
        return protenix2.predict(
            model,
            job,
            key=0,
            precision="fp32",
            sampler=sampler,
            recycling_steps=0,
            msa_sampling=False,
            mc_dropout=False,
            trimul_kernel="xla",
            triattn_kernel="xla",
            pad_to=pad_to,
            soft_inputs=soft_inputs,
        )

    hard = _run_px()
    oh = _run_px(soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE"))))
    np.testing.assert_allclose(np.asarray(oh.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-4)

    mix = SoftInputs(SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=())
    soft_mix = _run_px(pad_to=PadTo(tokens=16, atoms=128), soft_inputs=mix)
    assert np.isfinite(np.asarray(soft_mix.distogram_logits)).all()
    assert not np.allclose(np.asarray(soft_mix.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-6)
    _assert_soft_metadata(soft_mix, (RoundedResidue("A", 1, "A"),))

    if exists(repo_path("mol1", "conformers.npz")):
        mol_hard = mol1.predict(
            model,
            job,
            key=0,
            precision="fp32",
            sampler=sampler,
            recycling_steps=0,
            msa_sampling=False,
            mc_dropout=False,
            trimul_kernel="xla",
            triattn_kernel="xla",
        )
        mol_soft = mol1.predict(
            model,
            job,
            key=0,
            precision="fp32",
            sampler=sampler,
            recycling_steps=0,
            msa_sampling=False,
            mc_dropout=False,
            trimul_kernel="xla",
            triattn_kernel="xla",
            soft_inputs=mix,
        )
        assert np.isfinite(np.asarray(mol_soft.distogram_logits)).all()
        assert not np.allclose(np.asarray(mol_soft.distogram_logits), np.asarray(mol_hard.distogram_logits), atol=1e-6)
        _assert_soft_metadata(mol_soft, (RoundedResidue("A", 1, "A"),))


def test_opendde_soft_predict() -> None:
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
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )
    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    def _run_od(pad_to: PadTo | None = None, soft_inputs: SoftInputs | None = None):
        return opendde.predict(
            model,
            job,
            key=0,
            sampler=sampler,
            recycling_steps=0,
            precision="fp32",
            trimul_kernel="xla",
            triattn_kernel="xla",
            pad_to=pad_to,
            soft_inputs=soft_inputs,
        )

    hard = _run_od()
    oh = _run_od(soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE"))))
    np.testing.assert_allclose(np.asarray(oh.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-4)

    mix = SoftInputs(SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=())
    soft_mix = _run_od(pad_to=PadTo(tokens=16, atoms=128), soft_inputs=mix)
    assert np.isfinite(np.asarray(soft_mix.distogram_logits)).all()
    assert not np.allclose(np.asarray(soft_mix.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-6)
    _assert_soft_metadata(soft_mix, (RoundedResidue("A", 1, "A"),))


def test_promera_soft_predict() -> None:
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
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )
    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    inf = InferenceConfig(recycling_steps=0, diffusion_steps=2, diffusion_samples=1)

    hard = promera.predict(model, job, key=0, cfg=inf, kernel="xla", precision="fp32")
    oh = promera.predict(
        model,
        job,
        key=0,
        cfg=inf,
        kernel="xla",
        precision="fp32",
        soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE"))),
    )
    np.testing.assert_allclose(oh.distogram_logits, hard.distogram_logits, atol=1e-4)

    mix = SoftInputs(SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=())
    soft_mix = promera.predict(
        model, job, key=0, cfg=inf, kernel="xla", precision="fp32", pad_to=PadTo(tokens=16, atoms=128), soft_inputs=mix
    )
    assert np.isfinite(soft_mix.distogram_logits).all()
    assert not np.allclose(soft_mix.distogram_logits, hard.distogram_logits, atol=1e-6)
    _assert_soft_metadata(soft_mix, (RoundedResidue("A", 1, "A"),))


def test_esmfold2_soft_predict_soft_and_hard_lm() -> None:
    from mufold.models.esmfold2.inference import SamplerConfig
    from mufold.models.esmfold2.tests._fixtures import CCD_STORE, tiny_model

    if not exists(CCD_STORE):
        pytest.skip("no esmfold2 conformer store")

    model = tiny_model("release", esmc=True)
    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    def _run_ef(pad_to: PadTo | None = None, soft_inputs: SoftInputs | None = None):
        return esmfold2.predict(
            model,
            job,
            key=0,
            sampler=sampler,
            recycling_steps=0,
            lm_dropout=0.0,
            precision="fp32",
            trimul_kernel="xla",
            pad_to=pad_to,
            soft_inputs=soft_inputs,
        )

    hard = _run_ef()
    oh_soft = _run_ef(soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE")), lm_input="soft"))
    np.testing.assert_allclose(np.asarray(oh_soft.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-4)

    mix_soft_lm = _run_ef(
        pad_to=PadTo(tokens=16, atoms=128),
        soft_inputs=SoftInputs(
            SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), lm_input="soft"
        ),
    )
    mix_hard_lm = _run_ef(
        pad_to=PadTo(tokens=16, atoms=128),
        soft_inputs=SoftInputs(
            SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), lm_input="hard"
        ),
    )
    assert np.isfinite(np.asarray(mix_soft_lm.distogram_logits)).all()
    assert not np.allclose(np.asarray(mix_soft_lm.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-6)
    assert not np.allclose(
        np.asarray(mix_soft_lm.distogram_logits), np.asarray(mix_hard_lm.distogram_logits), atol=1e-6
    )
    _assert_soft_metadata(mix_soft_lm, (RoundedResidue("A", 1, "A"),))


def test_simplefold2_soft_predict_soft_and_hard_lm() -> None:
    import equinox as eqx

    from mufold.models.esmc.config import EsmcConfig
    from mufold.models.esmc.model import EsmcModel
    from mufold.models.simplefold2.inference import SamplerConfig, prepare
    from mufold.models.simplefold2.tests._tiny import spread_tree, tiny_confidence_model, tiny_e1_model, tiny_model

    e1 = tiny_e1_model(seed=4).prestacked()
    esmc = spread_tree(
        EsmcModel(EsmcConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=3), key=jax.random.key(5)),
        seed=5,
        std=0.1,
    ).prestacked()
    fold = prepare(tiny_model(seed=3))
    model = eqx.tree_at(lambda m: (m.esmc, m.e1), fold, (esmc, e1), is_leaf=lambda x: x is None)
    conf = tiny_confidence_model(seed=6)

    a3m = ">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"
    job = Assembly([Protein("ACDE", ids="A", unpaired_msa=a3m), Ligand(smiles="CCO", ids="B")])
    sampler = SamplerConfig(num_steps=2, num_samples=1)

    def _run_sf2(pad_to: PadTo | None = None, soft_inputs: SoftInputs | None = None):
        return simplefold2.predict(
            model,
            job,
            key=0,
            sampler=sampler,
            confidence_model=conf,
            precision="fp32",
            kernel="xla",
            pad_to=pad_to,
            soft_inputs=soft_inputs,
        )

    hard = _run_sf2()
    oh_soft = _run_sf2(soft_inputs=SoftInputs(SoftSequence("A", _one_hot("ACDE")), lm_input="soft"))
    assert hard.distogram_logits is not None
    assert oh_soft.distogram_logits is not None
    np.testing.assert_allclose(np.asarray(oh_soft.coords), np.asarray(hard.coords), atol=1e-4)
    np.testing.assert_allclose(np.asarray(oh_soft.distogram_logits), np.asarray(hard.distogram_logits), atol=1e-4)

    mix_soft_lm = _run_sf2(
        pad_to=PadTo(tokens=16, atoms=64),
        soft_inputs=SoftInputs(
            SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), lm_input="soft"
        ),
    )
    mix_hard_lm = _run_sf2(
        pad_to=PadTo(tokens=16, atoms=64),
        soft_inputs=SoftInputs(
            SoftSequence("A", [{"A": 0.55, "W": 0.45}], positions=[1]), straight_through=(), lm_input="hard"
        ),
    )
    assert mix_soft_lm.distogram_logits is not None
    assert mix_hard_lm.distogram_logits is not None
    assert np.isfinite(np.asarray(mix_soft_lm.coords)).all()
    assert np.isfinite(np.asarray(mix_soft_lm.distogram_logits)).all()
    assert not np.allclose(np.asarray(mix_soft_lm.coords), np.asarray(hard.coords), atol=1e-6)
    assert not np.allclose(np.asarray(mix_soft_lm.coords), np.asarray(mix_hard_lm.coords), atol=1e-6)
    _assert_soft_metadata(mix_soft_lm, (RoundedResidue("A", 1, "A"),))
