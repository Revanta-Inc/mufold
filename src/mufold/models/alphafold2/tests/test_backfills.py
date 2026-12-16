import jax
import numpy as np
import pytest

from mufold import Assembly, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.alphabet import AMINO_ACIDS
from mufold.models.alphafold2 import JobFeatures, features_for_job, predict
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.inference import _EXECUTABLES, Model
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer


def _tiny_af2_model(*, multimer: bool) -> Model:
    name = "model_1_multimer_v3" if multimer else "model_1_ptm"
    cfg = model_config(name)
    cfg = cfg.replace(
        {
            "model.num_recycle": 1,
            "model.embeddings_and_evoformer.evoformer_num_block": 1,
            "model.embeddings_and_evoformer.extra_msa_stack_num_block": 1,
            "model.embeddings_and_evoformer.msa_channel": 16,
            "model.embeddings_and_evoformer.pair_channel": 16,
            "model.embeddings_and_evoformer.seq_channel": 16,
            "model.embeddings_and_evoformer.extra_msa_channel": 8,
            "model.embeddings_and_evoformer.evoformer.msa_row_attention_with_pair_bias.num_head": 2,
            "model.embeddings_and_evoformer.evoformer.msa_column_attention.num_head": 2,
            "model.embeddings_and_evoformer.evoformer.triangle_attention_starting_node.num_head": 2,
            "model.embeddings_and_evoformer.evoformer.triangle_attention_ending_node.num_head": 2,
            "model.embeddings_and_evoformer.evoformer.triangle_multiplication_outgoing.num_intermediate_channel": 8,
            "model.embeddings_and_evoformer.evoformer.triangle_multiplication_incoming.num_intermediate_channel": 8,
            "model.embeddings_and_evoformer.evoformer.outer_product_mean.num_outer_channel": 8,
            "model.embeddings_and_evoformer.template.enabled": False,
            "model.heads.structure_module.num_channel": 16,
            "model.heads.structure_module.num_head": 2,
            "model.heads.structure_module.num_layer": 1,
            "model.heads.structure_module.sidechain.num_channel": 16,
            "model.heads.predicted_lddt.num_channels": 16,
            "model.global_config.subbatch_size": 4,
            "model.resample_msa_in_recycling": False,
        }
    )
    if multimer:
        cfg = cfg.replace(
            {
                "model.global_config.bfloat16": False,
                "model.embeddings_and_evoformer.num_msa": 8,
                "model.embeddings_and_evoformer.num_extra_msa": 8,
            }
        )
    else:
        cfg = cfg.replace(
            {
                "data.eval.max_msa_clusters": 8,
                "data.common.max_extra_msa": 8,
                "data.common.num_recycle": 1,
            }
        )
    cls = AlphaFoldMultimer if multimer else AlphaFold
    net = cls(cfg.model, key=jax.random.key(1 if multimer else 0))
    rng = np.random.default_rng(11 if multimer else 7)
    net = jax.tree.map(
        lambda x: (
            jax.numpy.asarray(rng.normal(0, 0.1, x.shape), x.dtype)
            if isinstance(x, jax.Array) and jax.numpy.issubdtype(x.dtype, jax.numpy.floating)
            else x
        ),
        net,
    )
    return Model(name=name, config=cfg, network=net)


def _one_hot(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, AMINO_ACIDS.index(ch)] = 1.0
    return arr


@pytest.fixture(scope="module")
def monomer_model() -> Model:
    return _tiny_af2_model(multimer=False)


@pytest.fixture(scope="module")
def multimer_model() -> Model:
    return _tiny_af2_model(multimer=True)


def test_features_for_job_recycling_override_pad_to_and_soft_monomer(monomer_model: Model) -> None:
    job = Assembly([Protein("ACDEFG", ids="A")], name="mono")
    prepared = features_for_job(job, multimer=False, config=monomer_model.config, seed=0, recycling_steps=0)
    assert isinstance(prepared, JobFeatures)
    assert prepared.n_token == 6

    res_job = predict(monomer_model, job, seed=0, recycling_steps=0, kernel="xla")
    res_prep = predict(monomer_model, prepared, seed=0, recycling_steps=0, kernel="xla")
    assert res_job.num_recycles == 0
    np.testing.assert_allclose(
        res_job.result["structure_module"]["final_atom_positions"],
        res_prep.result["structure_module"]["final_atom_positions"],
        atol=1e-5,
    )

    pad = PadTo(tokens=10, atoms=370)
    res_pad = predict(monomer_model, job, seed=0, recycling_steps=0, pad_to=pad, kernel="xla")
    sm_pad = res_pad.result["structure_module"]
    assert sm_pad["final_atom_positions"].shape[0] == 6
    assert sm_pad["final_atom14_positions"].shape[0] == 6
    assert sm_pad["final_affines"].shape[0] == 6
    assert res_pad.confidence is not None
    assert res_pad.confidence.plddt_token.shape == (1, 6)
    assert res_job.job is job
    assert res_prep.job is prepared
    np.testing.assert_allclose(
        sm_pad["final_atom_positions"],
        res_job.result["structure_module"]["final_atom_positions"],
        atol=1e-4,
    )

    before = len(_EXECUTABLES)
    _ = predict(monomer_model, job, seed=0, recycling_steps=0, kernel="xla")
    assert len(_EXECUTABLES) == before

    msa_job = Assembly(
        [Protein("ACDEFG", ids="A", unpaired_msa=">q\nACDEFG\n>h1\nA-DEFG\n>h2\nACGEFG\n")], name="mono_msa"
    )
    mix_soft = SoftInputs(SoftSequence("A", [{"A": 0.6, "W": 0.4}], positions=[1]), straight_through=())
    res_msa_soft = predict(monomer_model, msa_job, seed=0, recycling_steps=0, soft_inputs=mix_soft, kernel="xla")
    assert np.isfinite(res_msa_soft.result["distogram"]["logits"]).all()

    oh_soft = SoftInputs(SoftSequence("A", _one_hot("ACDEFG")))
    res_oh = predict(monomer_model, job, seed=0, recycling_steps=0, soft_inputs=oh_soft, kernel="xla")
    np.testing.assert_allclose(res_oh.result["distogram"]["logits"], res_job.result["distogram"]["logits"], atol=1e-4)
    assert len(res_oh.rounded_residues) == 6

    res_mix = predict(monomer_model, job, seed=0, recycling_steps=0, soft_inputs=mix_soft, kernel="xla")
    assert np.isfinite(res_mix.result["distogram"]["logits"]).all()
    assert not np.allclose(res_mix.result["distogram"]["logits"], res_job.result["distogram"]["logits"], atol=1e-6)
    assert res_mix.rounded_residues == (RoundedResidue("A", 1, "A"),)
    assert res_mix.metadata["rounded_residues"] == [{"chain_id": "A", "position": 1, "amino_acid": "A"}]


def test_pad_to_and_soft_multimer(multimer_model: Model) -> None:
    job = Assembly(
        [
            Protein("ACDE", ids="A", unpaired_msa=">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"),
            Protein("FGHI", ids="B"),
        ],
        name="dimer",
    )
    res_hard = predict(multimer_model, job, key=0, recycling_steps=0, kernel="xla")
    assert res_hard.num_recycles == 0
    assert res_hard.confidence is not None
    assert res_hard.confidence.plddt_token.shape == (1, 8)
    assert res_hard.job is job

    pad = PadTo(tokens=12, atoms=444)
    res_pad = predict(multimer_model, job, key=0, recycling_steps=0, pad_to=pad, kernel="xla")
    assert res_pad.result["structure_module"]["final_atom_positions"].shape[0] == 8
    assert res_pad.result["structure_module"]["final_atom14_positions"].shape[0] == 8
    assert res_pad.confidence is not None
    assert res_pad.confidence.plddt_token.shape == (1, 8)
    np.testing.assert_allclose(
        res_pad.result["structure_module"]["final_atom_positions"],
        res_hard.result["structure_module"]["final_atom_positions"],
        atol=1e-4,
    )

    oh_soft = SoftInputs(SoftSequence("A", _one_hot("ACDE")))
    res_oh = predict(multimer_model, job, key=0, recycling_steps=0, soft_inputs=oh_soft, kernel="xla")
    np.testing.assert_allclose(res_oh.result["distogram"]["logits"], res_hard.result["distogram"]["logits"], atol=1e-4)

    mix_soft = SoftInputs(SoftSequence("B", [{"F": 0.55, "W": 0.45}], positions=[1]), straight_through=())
    res_mix = predict(multimer_model, job, key=0, recycling_steps=0, soft_inputs=mix_soft, kernel="xla")
    assert np.isfinite(res_mix.result["distogram"]["logits"]).all()
    assert not np.allclose(res_mix.result["distogram"]["logits"], res_hard.result["distogram"]["logits"], atol=1e-6)
    assert res_mix.rounded_residues == (RoundedResidue("B", 1, "F"),)
