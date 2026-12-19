import dataclasses
from typing import Any

import numpy as np
import pytest

from mufold import Assembly, Ligand, Protein
from mufold.models.alphafold2.colabfold import config as cf_config
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.confidence import predicted_tm_score
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.inference import Model, Prediction, _build_confidence, predict
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.msa_server import ChainAlignments
from mufold.prediction import ConfidenceOutputs, StructurePrediction
from mufold.tests._helpers import synthetic_backbone_template


def _fake_multimer_prediction(seed: int = 0) -> Prediction:
    rng, n_a, n_b = np.random.default_rng(seed), 7, 5
    n = n_a + n_b
    aatype = rng.integers(0, 20, n)
    features = {
        "aatype": aatype,
        "residue_index": np.r_[np.arange(n_a), np.arange(n_b)],
        "asym_id": np.repeat([1, 2], [n_a, n_b]),
    }
    result = {
        "structure_module": {
            "final_atom_positions": rng.normal(size=(n, 37, 3)).astype(np.float32) * 5,
            "final_atom_mask": residue_constants.STANDARD_ATOM_MASK[aatype].astype(np.float32),
        },
        "predicted_aligned_error": {
            "logits": rng.normal(size=(n, n, 64)).astype(np.float32),
            "breaks": np.linspace(0.0, 31.0, 63).astype(np.float32),
        },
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
    plddt = np.asarray(p.confidence.plddt_token, np.float32)
    return dataclasses.replace(
        p,
        model="model_1",
        sequences=["".join(p.sequences)],
        features={"aatype": p.features["aatype"], "residue_index": np.arange(plddt.shape[1])},
        result={"structure_module": p.result["structure_module"]},
        confidence=ConfidenceOutputs(
            plddt_token=plddt, ranking_score=np.array([float(plddt.mean() * 100.0)], np.float32)
        ),
    )


def test_chain_ptm_and_summary_and_structure():
    p = _fake_multimer_prediction()
    logits, breaks = p.result["predicted_aligned_error"].values()
    chains = p.chain_ptm()
    assert set(chains) == {"A", "B"}
    assert chains["A"] == pytest.approx(float(predicted_tm_score(logits[:7, :7], breaks)))
    assert chains["B"] == pytest.approx(float(predicted_tm_score(logits[7:, 7:], breaks)))

    summary = p.summary()
    assert set(summary) == {"structure", "plddt", "pae", "ptm", "iptm", "chains_ptm", "ranking_confidence"}
    assert summary["pae"].shape == (12, 12)
    assert summary["structure"].startswith("data_prediction")
    atoms = p.atoms()
    assert sorted(set(atoms.chain_id)) == ["A", "B"]
    assert p.confidence is not None
    first = atoms[atoms.res_id == 1]
    assert np.allclose(first.b_factor[first.chain_id == "A"], p.confidence.plddt_token[0, 0] * 100.0)


def test_samples_multimer_monomer_and_missing_atom_residue():
    p = _fake_multimer_prediction()
    proto: StructurePrediction = p
    atoms, c = p.atoms(), p.confidence
    assert proto.confidence is c
    assert proto.job is None
    assert c is not None
    assert c.plddt_token.shape == (1, 12)
    assert c.chain_ptm.shape == (1, 2)
    assert c.chain_pair_iptm.shape == (1, 2, 2)
    np.testing.assert_allclose(np.diagonal(c.chain_pair_iptm[0]), c.chain_ptm[0])
    (sample,) = p.samples()
    assert sample.index == 0
    assert sample.chain_ids == ("A", "B")
    assert sample.token_mol_type.tolist() == ["protein"] * 12
    assert sample.token_res_id.tolist() == [*range(1, 8), *range(1, 6)]
    for name in ("chain_id", "res_id", "res_name", "atom_name", "element"):
        np.testing.assert_array_equal(sample.atoms.get_annotation(name), atoms.get_annotation(name))
    np.testing.assert_array_equal(sample.atoms.coord, atoms.coord)
    np.testing.assert_allclose(sample.atoms.b_factor, atoms.b_factor, rtol=1e-6)
    np.testing.assert_allclose(sample.plddt_token, c.plddt_token[0], rtol=1e-6)
    np.testing.assert_array_equal(sample.pae, c.pae[0])
    assert (sample.ptm, sample.iptm) == (float(c.ptm[0]), float(c.iptm[0]))
    np.testing.assert_array_equal(sample.token_chain_id[sample.atom_token], atoms.chain_id)
    np.testing.assert_array_equal(sample.token_res_id[sample.atom_token], atoms.res_id)

    mono = _fake_monomer_prediction()
    (ms,) = mono.samples()
    assert ms.chain_ids == ("A",)
    assert ms.token_res_id.tolist() == list(range(1, 13))
    assert (ms.pae, ms.ptm, ms.iptm) == (None, None, None)
    assert mono.confidence is not None
    np.testing.assert_array_equal(ms.atoms.coord, mono.atoms().coord)
    np.testing.assert_allclose(ms.plddt_token, mono.confidence.plddt_token[0], rtol=1e-6)

    p.features["aatype"][3] = residue_constants.unk_restype_index
    p.result["structure_module"]["final_atom_mask"][3] = 0
    (dropped,) = p.samples()
    kept = np.delete(np.arange(12), 3)
    assert dropped.token_res_id.tolist() == [1, 2, 3, 5, 6, 7, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(dropped.plddt_token, c.plddt_token[0, kept], rtol=1e-6)
    np.testing.assert_array_equal(dropped.pae, c.pae[0][np.ix_(kept, kept)])


def _stub_sm(n: int) -> dict[str, np.ndarray]:
    return {"final_atom_positions": np.zeros((n, 37, 3), np.float32), "final_atom_mask": np.ones((n, 37), np.float32)}


def test_predict_accepts_mufold_job_for_monomer_multimer_and_colabfold(monkeypatch):
    seq_a, seq_b = "ACDEFGH", "IKLMNPQ"
    tpl, seen = synthetic_backbone_template(seq_a, chain_id="T"), {}
    fake_multimer, fake_monomer = object.__new__(AlphaFoldMultimer), object.__new__(AlphaFold)

    def fake_run_multimer(_net, batch, _rng, _kernel):
        seen["multimer"], n = batch, int(batch["aatype"].shape[0])
        return {
            "structure_module": _stub_sm(n),
            "confidence": {"plddt": np.full((n,), 80.0, np.float32), "ranking_confidence": np.float32(0.8)},
            "num_recycles": np.int32(1),
        }

    def fake_run_monomer(_net, batch, _kernel):
        seen["monomer"], n = batch, int(batch["aatype"].shape[1])
        return {
            "structure_module": _stub_sm(n),
            "confidence": {"plddt": np.full((n,), 90.0, np.float32), "ranking_confidence": np.float32(90.0)},
        }

    def fake_cf_run(_net, batch, **_kw):
        seen["cf"], n = batch, int(batch["aatype"].shape[0])
        out = {
            "structure_module": _stub_sm(n),
            "plddt": np.full((n,), 85.0, np.float16),
            "mean_plddt": np.float16(85.0),
            "ptm": np.float16(0.7),
            "iptm": np.float16(0.6),
            "ranking_confidence": np.float16(0.62),
            "tol": np.float16(0.0),
        }
        return out, 1, [{"r": 0, "tol": 0.0, "ranking_confidence": 0.62, "mean_plddt": 85.0}]

    monkeypatch.setattr("mufold.models.alphafold2.inference._run_multimer", fake_run_multimer)
    monkeypatch.setattr("mufold.models.alphafold2.inference._run_monomer", fake_run_monomer)
    monkeypatch.setattr("mufold.models.alphafold2.colabfold.model._network_for", lambda m, _c: m.network)
    monkeypatch.setattr("mufold.models.alphafold2.colabfold.model.run_network", fake_cf_run)
    monkeypatch.setattr(
        "mufold.msa_server.fetch_alignments",
        lambda seqs, **_kw: {s: ChainAlignments(unpaired=f">q\n{s}\n>h1\nACDEFGK\n", paired=None) for s in seqs},
    )

    multimer_model = Model("model_1_multimer_v3", model_config("model_1_multimer_v3"), fake_multimer)
    monomer_model = Model("model_1_ptm", model_config("model_1_ptm"), fake_monomer)
    cf_opts: dict[str, Any] = {
        "num_recycle": 1,
        "recycle_early_stop_tolerance": 0.5,
        "calc_extra_ptm": False,
        "use_probs_extra": True,
        "rank_by": "auto",
        "stop_at_score": 100.0,
        "use_bfloat16": True,
    }
    cf_model = Model(
        "model_1_multimer_v3",
        cf_config.model_config("model_1_multimer_v3", recycling_steps=1),
        fake_multimer,
        profile="colabfold",
        options=cf_opts,
    )

    job_multi = Assembly(
        [
            Protein(seq_a, ids="A", paired_msa=f">q\n{seq_a}\n>UniRef100_A1_1/\nACDEFGK\n", templates=[tpl]),
            Protein(seq_b, ids="B", paired_msa=f">q\n{seq_b}\n>UniRef100_B1_1/\nIKLMNPE\n"),
        ]
    )
    res_multi = predict(multimer_model, job_multi, key=0)
    assert res_multi.sequences == [seq_a, seq_b]
    assert res_multi.job is job_multi
    assert bool(np.asarray(seen["multimer"]["template_all_atom_mask"]).any())
    for bad in ({"msas": []}, {"templates": [None, None]}):
        with pytest.raises(TypeError, match="on Protein entries"):
            predict(multimer_model, job_multi, **bad)

    res_mono = predict(monomer_model, Assembly([Protein(seq_a, templates=[tpl])]), fetch_msas=True)
    assert res_mono.sequences == [seq_a]
    assert res_mono.extra["msa_depth"] == 2
    assert bool(np.asarray(seen["monomer"]["template_all_atom_masks"]).any())
    with pytest.raises(ValueError, match="monomer model"):
        predict(monomer_model, job_multi)

    res_cf = predict(cf_model, job_multi, key=0)
    assert res_cf.sequences == [seq_a, seq_b]
    assert res_cf.job is job_multi
    assert res_cf.extra["msa_depth"] is not None
    with pytest.raises(TypeError, match="on Protein entries"):
        predict(cf_model, job_multi, msas=[])

    aa_idx = residue_constants.restype_order
    predict(
        cf_model,
        Assembly(
            [
                Protein(
                    seq_a,
                    ids="A",
                    paired_msa=f">q\n{seq_a}\n>h1 key=1\nACDEFGK\n>h2 key=2\nACDEFGR\n>h3 key=3\nACDEFGW\n",
                ),
                Protein(seq_b, ids="B", paired_msa=f">q\n{seq_b}\n>h2 key=2\nIKLMNPR\n>h1 key=1\nIKLMNPE\n"),
            ]
        ),
        key=0,
    )
    cf_msa = np.asarray(seen["cf"]["msa"])
    assert (int(cf_msa[1, len(seq_a) - 1]), int(cf_msa[1, len(seq_a) + len(seq_b) - 1])) == (aa_idx["K"], aa_idx["E"])
    assert (int(cf_msa[2, len(seq_a) - 1]), int(cf_msa[2, len(seq_a) + len(seq_b) - 1])) == (aa_idx["R"], aa_idx["R"])

    predict(
        cf_model,
        Assembly(
            [
                Protein(seq_a, ids="A", paired_msa=f">q\n{seq_a}\n>r1\nACDEFGK\n>r2\nACDEFGR\n"),
                Protein(seq_b, ids="B", paired_msa=f">q\n{seq_b}\n>r1\nIKLMNPE\n"),
            ]
        ),
        key=0,
    )
    raw_msa = np.asarray(seen["cf"]["msa"])
    assert (int(raw_msa[1, len(seq_a) - 1]), int(raw_msa[1, len(seq_a) + len(seq_b) - 1])) == (aa_idx["K"], aa_idx["E"])

    monkeypatch.setattr(
        "mufold.msa_server.fetch_alignments",
        lambda *_a, **_kw: pytest.fail("fetch_alignments should not be called for invalid jobs"),
    )
    with pytest.raises(ValueError, match="ligand"):
        predict(multimer_model, Assembly([Protein(seq_a), Ligand("ATP")]), fetch_msas=True)
    with pytest.raises(ValueError, match="monomer model"):
        predict(monomer_model, Assembly([Protein(seq_a), Protein(seq_b)]), fetch_msas=True)
    cf_ptm = Model(
        "model_1_ptm",
        cf_config.model_config("model_1_ptm", recycling_steps=1),
        fake_monomer,
        profile="colabfold",
        options=cf_opts,
    )
    with pytest.raises(NotImplementedError, match="ColabFold ptm templates"):
        predict(cf_ptm, Assembly([Protein(seq_a, templates=[tpl])]), fetch_msas=True)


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

    from mufold.models.alphafold2.inference import DEFAULT_WEIGHTS, load_model

    try:
        has_weights = bool(exists(join(DEFAULT_WEIGHTS, f"params_{model}.safetensors")))
    except Exception:
        has_weights = False
    if not has_weights:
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
