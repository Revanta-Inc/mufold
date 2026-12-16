import dataclasses

import numpy as np
import pytest

from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.confidence import predicted_tm_score
from mufold.models.alphafold2.inference import Prediction, _build_confidence
from mufold.prediction import ConfidenceOutputs, StructurePrediction


def _fake_multimer_prediction(seed: int = 0) -> Prediction:
    rng = np.random.default_rng(seed)
    n_a, n_b = 7, 5
    n = n_a + n_b
    breaks = np.linspace(0.0, 31.0, 63).astype(np.float32)
    logits = rng.normal(size=(n, n, 64)).astype(np.float32)
    aatype = rng.integers(0, 20, n)
    mask = residue_constants.STANDARD_ATOM_MASK[aatype].astype(np.float32)
    positions = rng.normal(size=(n, 37, 3)).astype(np.float32) * 5
    features = {
        "aatype": aatype,
        "residue_index": np.concatenate([np.arange(n_a), np.arange(n_b)]),
        "asym_id": np.repeat([1, 2], [n_a, n_b]),
    }
    result = {
        "structure_module": {"final_atom_positions": positions, "final_atom_mask": mask},
        "predicted_aligned_error": {"logits": logits, "breaks": breaks},
    }
    raw_conf = {
        "plddt": rng.uniform(0, 100, n).astype(np.float32),
        "predicted_aligned_error": rng.uniform(0, 31, (n, n)).astype(np.float32),
        "ptm": np.float32(0.5),
        "iptm": np.float32(0.4),
        "ranking_confidence": np.float32(0.42),
    }
    return Prediction(
        model="model_1_multimer_v3",
        sequences=["A" * n_a, "G" * n_b],
        features=features,
        result=result,
        confidence=_build_confidence(raw_conf, features, result),
        num_recycles=3,
    )


def _fake_monomer_prediction(seed: int = 0) -> Prediction:
    p = _fake_multimer_prediction(seed)
    assert p.confidence is not None
    plddt_token = np.asarray(p.confidence.plddt_token, np.float32)
    return dataclasses.replace(
        p,
        model="model_1",
        sequences=["".join(p.sequences)],
        features={"aatype": p.features["aatype"], "residue_index": np.arange(plddt_token.shape[1])},
        result={"structure_module": p.result["structure_module"]},
        confidence=ConfidenceOutputs(
            plddt_token=plddt_token,
            ranking_score=np.array([float(plddt_token.mean() * 100.0)], dtype=np.float32),
        ),
    )


def test_chain_ptm_is_ptm_of_each_chain_block():
    p = _fake_multimer_prediction()
    logits, breaks = p.result["predicted_aligned_error"].values()
    chains = p.chain_ptm()
    assert set(chains) == {"A", "B"}
    assert chains["A"] == pytest.approx(float(predicted_tm_score(logits[:7, :7], breaks)))
    assert chains["B"] == pytest.approx(float(predicted_tm_score(logits[7:, 7:], breaks)))


def test_summary_and_structure():
    p = _fake_multimer_prediction()
    summary = p.summary()
    assert set(summary) == {
        "structure",
        "plddt",
        "pae",
        "ptm",
        "iptm",
        "chains_ptm",
        "ranking_confidence",
    }
    assert summary["pae"].shape == (12, 12)
    atoms = p.atoms()
    assert sorted(set(atoms.chain_id)) == ["A", "B"]
    first = atoms[atoms.res_id == 1]
    assert p.confidence is not None
    assert np.allclose(first.b_factor[first.chain_id == "A"], p.confidence.plddt_token[0, 0] * 100.0)
    assert summary["structure"].startswith("data_prediction")


def test_samples_are_the_prediction_in_the_shared_form():
    p = _fake_multimer_prediction()
    proto: StructurePrediction = p
    assert proto.confidence is p.confidence
    assert proto.job is None
    atoms, c = p.atoms(), p.confidence
    assert c is not None
    assert c.plddt_token.shape == (1, 12)
    assert c.chain_ptm is not None
    assert c.chain_ptm.shape == (1, 2)
    assert c.chain_pair_iptm is not None
    assert c.chain_pair_iptm.shape == (1, 2, 2)
    np.testing.assert_allclose(np.diagonal(c.chain_pair_iptm[0]), c.chain_ptm[0])
    (sample,) = p.samples()
    assert sample.index == 0
    for name in ("chain_id", "res_id", "res_name", "atom_name", "element"):
        np.testing.assert_array_equal(sample.atoms.get_annotation(name), atoms.get_annotation(name))
    np.testing.assert_array_equal(sample.atoms.coord, atoms.coord)
    np.testing.assert_allclose(sample.atoms.b_factor, atoms.b_factor, rtol=1e-6)
    assert sample.plddt_token is not None
    np.testing.assert_allclose(sample.plddt_token, c.plddt_token[0], rtol=1e-6)
    np.testing.assert_array_equal(sample.pae, c.pae[0])
    assert (sample.ptm, sample.iptm) == (float(c.ptm[0]), float(c.iptm[0]))
    assert sample.chain_ids == ("A", "B")
    assert sample.token_res_id.tolist() == [*range(1, 8), *range(1, 6)]
    assert sample.token_mol_type.tolist() == ["protein"] * 12
    np.testing.assert_array_equal(sample.token_chain_id[sample.atom_token], atoms.chain_id)
    np.testing.assert_array_equal(sample.token_res_id[sample.atom_token], atoms.res_id)


def test_a_monomer_sample_without_an_aligned_error_head():
    p = _fake_monomer_prediction()
    (sample,) = p.samples()
    assert sample.chain_ids == ("A",)
    assert sample.token_res_id.tolist() == list(range(1, 13))
    assert (sample.pae, sample.ptm, sample.iptm) == (None, None, None)
    np.testing.assert_array_equal(sample.atoms.coord, p.atoms().coord)
    assert sample.plddt_token is not None
    assert p.confidence is not None
    np.testing.assert_allclose(sample.plddt_token, p.confidence.plddt_token[0], rtol=1e-6)


def test_a_residue_without_atoms_has_no_token():
    p = _fake_multimer_prediction()
    p.features["aatype"][3] = residue_constants.unk_restype_index
    p.result["structure_module"]["final_atom_mask"][3] = 0
    (sample,) = p.samples()
    kept = np.delete(np.arange(12), 3)
    assert sample.token_res_id.tolist() == [1, 2, 3, 5, 6, 7, 1, 2, 3, 4, 5]
    assert sample.plddt_token is not None
    assert p.confidence is not None
    np.testing.assert_allclose(sample.plddt_token, p.confidence.plddt_token[0, kept], rtol=1e-6)
    np.testing.assert_array_equal(sample.pae, p.confidence.pae[0][np.ix_(kept, kept)])


def test_predict_accepts_mufold_job_for_monomer_multimer_and_colabfold(monkeypatch):
    from typing import Any

    from biotite.structure import Atom, array

    from mufold import Assembly, Protein, Template
    from mufold.models.alphafold2.colabfold import config as cf_config
    from mufold.models.alphafold2.config import model_config
    from mufold.models.alphafold2.inference import Model, predict
    from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
    from mufold.msa_server import ChainAlignments

    seq_a = "ACDEFGH"
    seq_b = "IKLMNPQ"

    three = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS"}
    backbone = (("N", "N", -1.2, 0.4), ("CA", "C", 0.0, 0.0), ("C", "C", 1.3, 0.5), ("O", "O", 1.8, 1.6))
    atoms = array(
        [
            Atom(
                [float(idx) * 3.8 + dx, dy, 0.0],
                chain_id="T",
                res_id=idx,
                res_name=three[ch],
                atom_name=aname,
                element=el,
            )
            for idx, ch in enumerate(seq_a, start=1)
            for aname, el, dx, dy in backbone
        ]
    )

    seen_multimer: dict[str, Any] = {}
    fake_multimer = object.__new__(AlphaFoldMultimer)

    def fake_run_multimer(_net, batch, _rng, _kernel):
        seen_multimer["batch"] = batch
        n = int(batch["aatype"].shape[0])
        return {
            "structure_module": {
                "final_atom_positions": np.zeros((n, 37, 3), np.float32),
                "final_atom_mask": np.ones((n, 37), np.float32),
            },
            "confidence": {
                "plddt": np.full((n,), 80.0, np.float32),
                "ranking_confidence": np.float32(0.8),
            },
            "num_recycles": np.int32(1),
        }

    monkeypatch.setattr("mufold.models.alphafold2.inference._run_multimer", fake_run_multimer)
    multimer_model = Model("model_1_multimer_v3", model_config("model_1_multimer_v3"), fake_multimer)
    job_multi = Assembly(
        [
            Protein(
                seq_a,
                ids="A",
                paired_msa=f">q\n{seq_a}\n>UniRef100_A1_1/\nACDEFGK\n",
                templates=[Template(atoms, "T")],
            ),
            Protein(seq_b, ids="B", paired_msa=f">q\n{seq_b}\n>UniRef100_B1_1/\nIKLMNPE\n"),
        ],
        name="heteromer",
    )
    res_multi = predict(multimer_model, job_multi, key=0)
    assert res_multi.sequences == [seq_a, seq_b]
    assert res_multi.job is job_multi
    assert bool(np.asarray(seen_multimer["batch"]["template_all_atom_mask"]).any())

    with pytest.raises(TypeError, match="on Protein entries"):
        predict(multimer_model, job_multi, msas=[])
    with pytest.raises(TypeError, match="on Protein entries"):
        predict(multimer_model, job_multi, templates=[None, None])

    seen_monomer: dict[str, Any] = {}
    fake_monomer = object.__new__(AlphaFold)

    def fake_run_monomer(_net, batch, _kernel):
        seen_monomer["batch"] = batch
        n = int(batch["aatype"].shape[1])
        return {
            "structure_module": {
                "final_atom_positions": np.zeros((n, 37, 3), np.float32),
                "final_atom_mask": np.ones((n, 37), np.float32),
            },
            "confidence": {
                "plddt": np.full((n,), 90.0, np.float32),
                "ranking_confidence": np.float32(90.0),
            },
        }

    monkeypatch.setattr("mufold.models.alphafold2.inference._run_monomer", fake_run_monomer)
    monkeypatch.setattr(
        "mufold.msa_server.fetch_alignments",
        lambda seqs, **_kw: {s: ChainAlignments(unpaired=f">q\n{s}\n>h1\nACDEFGK\n", paired=None) for s in seqs},
    )
    monomer_model = Model("model_1_ptm", model_config("model_1_ptm"), fake_monomer)
    res_mono = predict(
        monomer_model, Assembly([Protein(seq_a, templates=[Template(atoms, "T")])], name="mono"), fetch_msas=True
    )
    assert res_mono.sequences == [seq_a]
    assert res_mono.extra["msa_depth"] == 2
    assert bool(np.asarray(seen_monomer["batch"]["template_all_atom_masks"]).any())

    with pytest.raises(ValueError, match="monomer model"):
        predict(monomer_model, job_multi)

    cf_cfg = cf_config.model_config("model_1_multimer_v3", recycling_steps=1)
    cf_model = Model(
        "model_1_multimer_v3",
        cf_cfg,
        fake_multimer,
        profile="colabfold",
        options={
            "num_recycle": 1,
            "recycle_early_stop_tolerance": 0.5,
            "calc_extra_ptm": False,
            "use_probs_extra": True,
            "rank_by": "auto",
            "stop_at_score": 100.0,
            "use_bfloat16": True,
        },
    )

    seen_cf: dict[str, Any] = {}

    def fake_cf_run(_net, batch, **_kw):
        seen_cf["batch"] = batch
        n = int(batch["aatype"].shape[0])
        return (
            {
                "structure_module": {
                    "final_atom_positions": np.zeros((n, 37, 3), np.float32),
                    "final_atom_mask": np.ones((n, 37), np.float32),
                },
                "plddt": np.full((n,), 85.0, np.float16),
                "mean_plddt": np.float16(85.0),
                "ptm": np.float16(0.7),
                "iptm": np.float16(0.6),
                "ranking_confidence": np.float16(0.62),
                "tol": np.float16(0.0),
            },
            1,
            [{"r": 0, "tol": 0.0, "ranking_confidence": 0.62, "mean_plddt": 85.0}],
        )

    monkeypatch.setattr("mufold.models.alphafold2.colabfold.model._network_for", lambda m, _c: m.network)
    monkeypatch.setattr("mufold.models.alphafold2.colabfold.model.run_network", fake_cf_run)
    res_cf = predict(cf_model, job_multi, key=0)
    assert res_cf.sequences == [seq_a, seq_b]
    assert res_cf.job is job_multi
    assert res_cf.extra["msa_depth"] is not None
    with pytest.raises(TypeError, match="on Protein entries"):
        predict(cf_model, job_multi, msas=[])

    job_reordered = Assembly(
        [
            Protein(
                seq_a,
                ids="A",
                paired_msa=f">q\n{seq_a}\n>h1 key=1\nACDEFGK\n>h2 key=2\nACDEFGR\n>h3 key=3\nACDEFGW\n",
            ),
            Protein(
                seq_b,
                ids="B",
                paired_msa=f">q\n{seq_b}\n>h2 key=2\nIKLMNPR\n>h1 key=1\nIKLMNPE\n",
            ),
        ],
        name="cf_align",
    )
    predict(cf_model, job_reordered, key=0)
    cf_msa = np.asarray(seen_cf["batch"]["msa"])
    # Paired rows follow keys 1 and 2.
    aa_idx = residue_constants.restype_order
    assert int(cf_msa[1, len(seq_a) - 1]) == aa_idx["K"]
    assert int(cf_msa[1, len(seq_a) + len(seq_b) - 1]) == aa_idx["E"]
    assert int(cf_msa[2, len(seq_a) - 1]) == aa_idx["R"]
    assert int(cf_msa[2, len(seq_a) + len(seq_b) - 1]) == aa_idx["R"]

    job_unequal_unkeyed = Assembly(
        [
            Protein(seq_a, ids="A", paired_msa=f">q\n{seq_a}\n>r1\nACDEFGK\n>r2\nACDEFGR\n"),
            Protein(seq_b, ids="B", paired_msa=f">q\n{seq_b}\n>r1\nIKLMNPE\n"),
        ],
        name="cf_unequal_raw",
    )
    predict(cf_model, job_unequal_unkeyed, key=0)
    raw_msa = np.asarray(seen_cf["batch"]["msa"])
    assert int(raw_msa[1, len(seq_a) - 1]) == aa_idx["K"]
    assert int(raw_msa[1, len(seq_a) + len(seq_b) - 1]) == aa_idx["E"]

    from mufold import Ligand

    monkeypatch.setattr(
        "mufold.msa_server.fetch_alignments",
        lambda *_a, **_kw: pytest.fail("fetch_alignments should not be called for invalid jobs"),
    )
    with pytest.raises(ValueError, match="ligand"):
        predict(multimer_model, Assembly([Protein(seq_a), Ligand("ATP")], name="lig"), fetch_msas=True)
    with pytest.raises(ValueError, match="monomer model"):
        predict(monomer_model, Assembly([Protein(seq_a), Protein(seq_b)], name="two"), fetch_msas=True)
    cf_ptm_model = Model(
        "model_1_ptm",
        cf_config.model_config("model_1_ptm", recycling_steps=1),
        fake_monomer,
        profile="colabfold",
        options=cf_model.options,
    )
    with pytest.raises(NotImplementedError, match="ColabFold ptm templates"):
        predict(
            cf_ptm_model, Assembly([Protein(seq_a, templates=[Template(atoms, "T")])], name="ptm_t"), fetch_msas=True
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model", "sequences"),
    [
        ("model_3_ptm", "NLYIQWLKDGGPSSGRPPPS"),
        ("model_1_multimer_v3", ["NLYIQWLKDGGPSSGRPPPS", "LSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"]),
    ],
)
def test_predict_single_sequence(model: str, sequences):
    from tensorferry import exists, join

    from mufold.models.alphafold2.inference import DEFAULT_WEIGHTS, load_model, predict

    if not exists(join(DEFAULT_WEIGHTS, f"params_{model}.safetensors")):
        pytest.skip("parameters not converted")
    result = predict(load_model(model, recycling_steps=1), sequences, seed=0)
    n = sum(map(len, [sequences] if isinstance(sequences, str) else sequences))
    assert result.confidence is not None
    assert result.confidence.plddt_token.shape == (1, n)
    assert np.all(np.isfinite(result.result["structure_module"]["final_atom_positions"]))
    assert 0.0 < float(result.confidence.ptm[0]) < 1.0
    assert result.summary()["structure"]
    (sample,) = result.samples()
    assert sample.n_token == n
    assert sample.chain_ids == ("A", "B")[: len(result.sequences)]
    np.testing.assert_array_equal(sample.atoms.coord, result.atoms().coord)
