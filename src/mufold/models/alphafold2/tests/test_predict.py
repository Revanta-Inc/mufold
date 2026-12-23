import copy
import dataclasses
import gc
import pickle
import weakref
from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest
from tensorferry import Pending

from mufold import Assembly, Ligand, PadTo, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.models.alphafold2 import _inference_batch, features_for_job, predict
from mufold.models.alphafold2.colabfold import config as cf_config
from mufold.models.alphafold2.colabfold import model as cf_model
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.confidence import predicted_tm_score
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data.multimer import ChainInput
from mufold.models.alphafold2.inference import Model, Prediction, _build_confidence
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.prediction import ConfidenceOutputs, StructurePrediction
from mufold.tests._helpers import one_hot_sequence, randomize_tree, synthetic_backbone_template

SEQ_A, SEQ_B = "ACDEFGH", "IKLMNPQ"
FAKE_NETWORK: Any = object()


def _tiny_model(*, multimer: bool) -> Model:
    name = "model_1_multimer_v3" if multimer else "model_1_ptm"
    embeddings = "model.embeddings_and_evoformer"
    updates = {
        "model.num_recycle": 1,
        f"{embeddings}.evoformer_num_block": 1,
        f"{embeddings}.extra_msa_stack_num_block": 1,
        f"{embeddings}.msa_channel": 16,
        f"{embeddings}.pair_channel": 16,
        f"{embeddings}.seq_channel": 16,
        f"{embeddings}.extra_msa_channel": 8,
        f"{embeddings}.evoformer.msa_row_attention_with_pair_bias.num_head": 2,
        f"{embeddings}.evoformer.msa_column_attention.num_head": 2,
        f"{embeddings}.evoformer.triangle_attention_starting_node.num_head": 2,
        f"{embeddings}.evoformer.triangle_attention_ending_node.num_head": 2,
        f"{embeddings}.evoformer.triangle_multiplication_outgoing.num_intermediate_channel": 8,
        f"{embeddings}.evoformer.triangle_multiplication_incoming.num_intermediate_channel": 8,
        f"{embeddings}.evoformer.outer_product_mean.num_outer_channel": 8,
        f"{embeddings}.template.enabled": False,
        "model.heads.structure_module.num_channel": 16,
        "model.heads.structure_module.num_head": 2,
        "model.heads.structure_module.num_layer": 1,
    }
    if multimer:
        updates |= {
            "model.global_config.bfloat16": False,
            f"{embeddings}.num_msa": 8,
            f"{embeddings}.num_extra_msa": 8,
        }
    else:
        updates |= {
            "data.eval.max_msa_clusters": 8,
            "data.common.max_extra_msa": 8,
            "data.common.num_recycle": 1,
        }
    cfg = model_config(name).replace(updates)
    network = (AlphaFoldMultimer if multimer else AlphaFold)(cfg.model, key=jax.random.key(0))
    return Model(name, cfg, randomize_tree(network, jax.random.key(1), 0.1))


@pytest.fixture(scope="module")
def tiny_models() -> dict[bool, Model]:
    return {multimer: _tiny_model(multimer=multimer) for multimer in (False, True)}


MONOMER_JOB = Assembly([Protein("ACDEFG", ids="L")])
COPIES_JOB = Assembly(
    [
        Protein("ACDE", ids="H", unpaired_msa=">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"),
        Protein("FGHIK", ids="L"),
        Protein("ACDE", ids="K", unpaired_msa=">q\nACDE\n>h1\nA-DE\n>h2\nACGE\n"),
    ]
)


@pytest.mark.parametrize(("multimer", "job"), [(False, MONOMER_JOB), (True, COPIES_JOB)])
def test_padding_and_one_hot_rows_keep_the_prediction(tiny_models, multimer: bool, job: Assembly):
    def run(source, **kwargs) -> Prediction:
        return predict(tiny_models[multimer], source, seed=0, recycling_steps=0, kernel="xla", **kwargs)

    hard = run(job)
    sequences = {entry.ids[0]: entry.sequence for entry in job.components if isinstance(entry, Protein)}
    n_token = sum(map(len, sequences.values()))
    assert hard.num_recycles == 0
    assert hard.job is job
    assert hard.chain_ids == tuple(sequences)
    ca = (atoms := hard.atoms())[atoms.atom_name == "CA"]
    for chain_id, sequence in sequences.items():
        names = ca.res_name[ca.chain_id == chain_id]
        assert "".join(residue_constants.restype_3to1[name] for name in names) == sequence

    prepared = features_for_job(job, multimer=multimer, config=tiny_models[multimer].config, recycling_steps=0)
    soft_l = sequences["L"]
    same = {
        "prepared": run(prepared),
        "padded": run(job, pad_to=PadTo(tokens=20, atoms=740)),
        "one-hot": run(job, soft_inputs=SoftInputs(SoftSequence("L", one_hot_sequence(soft_l)))),
    }
    for what, other in same.items():
        structure = other.result["structure_module"]
        assert structure["final_atom14_positions"].shape[0] == n_token, what
        assert other.confidence is not None
        assert other.confidence.plddt_token.shape == (1, n_token), what
        np.testing.assert_allclose(
            structure["final_atom_positions"],
            hard.result["structure_module"]["final_atom_positions"],
            atol=1e-4,
            err_msg=what,
        )
        np.testing.assert_allclose(
            other.result["distogram"]["logits"], hard.result["distogram"]["logits"], atol=1e-4, err_msg=what
        )
    assert len(same["one-hot"].rounded_residues) == len(soft_l)

    mixed = SoftInputs(SoftSequence("L", [{soft_l[0]: 0.6, "W": 0.4}], positions=[1]), straight_through=())
    soft = run(job, soft_inputs=mixed)
    assert np.isfinite(soft.result["distogram"]["logits"]).all()
    assert not np.allclose(soft.result["distogram"]["logits"], hard.result["distogram"]["logits"], atol=1e-6)
    assert soft.rounded_residues == (RoundedResidue("L", 1, soft_l[0]),)


def test_predict_compiles_once_and_does_not_keep_the_weights(monkeypatch):
    traces = []
    metrics = _inference_batch.get_confidence_metrics
    monkeypatch.setattr(
        _inference_batch, "get_confidence_metrics", lambda *a, **kw: traces.append(1) or metrics(*a, **kw)
    )
    model = _tiny_model(multimer=False)
    weight = weakref.ref(next(x for x in jax.tree.leaves(model.network) if eqx.is_array(x)))
    with Pending(lambda _, model=model: model, shape=model) as loaded:
        for _ in range(2):
            predict(loaded, "ACDEFGHI", recycling_steps=0, kernel="xla")
    assert len(traces) == 1
    del model, loaded
    gc.collect()
    assert weight() is None


@pytest.mark.parametrize("multimer", [False, True])
def test_prepared_features_describe_the_job(multimer: bool):
    seq = "ACDEFGHIKL"
    template = synthetic_backbone_template(seq)
    chains = [Protein(seq, ids="H"), Protein("GSHMLE", ids="L"), Protein(seq, ids="K", templates=[template])]
    job = Assembly(chains if multimer else chains[2:])
    prepared = features_for_job(job, multimer=multimer)
    lengths = [len(s) for s in prepared.sequences]
    aatype = prepared.features["aatype"] if multimer else prepared.features["aatype"][0]
    assert "".join(residue_constants.restypes_with_x[i] for i in aatype) == "".join(prepared.sequences)
    assert prepared.residue_index.tolist() == [i for n in lengths for i in range(n)]
    assert prepared.asym_id.tolist() == np.repeat(np.arange(len(lengths)) + 1, lengths).tolist()
    assert prepared.entity_id.tolist() == np.repeat([1, 2, 1][: len(lengths)], lengths).tolist()
    mask = prepared.features["template_all_atom_mask" if multimer else "template_all_atom_masks"]
    on_template = np.repeat(np.array(prepared.chain_ids) == "K", lengths)
    np.testing.assert_array_equal(mask.any(axis=(*range(mask.ndim - 2), -1)), on_template)


def test_query_cluster_size_counts_rows_cropped_from_the_extra_msa():
    rng = np.random.default_rng(0)
    seq = "ACDEFGHIKL"
    rows = ["".join(np.where(rng.random(10) < 0.2, rng.choice(list(seq), 10), list(seq))) for _ in range(200)]
    msa = "".join(f">{i}\n{row}\n" for i, row in enumerate([seq, *dict.fromkeys(rows)]))
    config = model_config("model_1_ptm").replace({"data.eval.max_msa_clusters": 8, "data.common.max_extra_msa": 8})
    features = features_for_job(Assembly([Protein(seq, unpaired_msa=msa)]), config=config).features
    size = features["query_cluster_size"]
    assert size.max() > 9
    counts = features["msa_feat"][:, 0, :, 25:48] * size[..., None]
    np.testing.assert_allclose(counts, np.rint(counts), atol=1e-4)


def test_config_can_be_copied_and_pickled():
    config = model_config("model_1_ptm")
    assert copy.deepcopy(config) == pickle.loads(pickle.dumps(config)) == config


def _fake_model(name: str, profile: Any = "deepmind", **options: Any) -> Model:
    if profile == "deepmind":
        return Model(name, model_config(name), FAKE_NETWORK)
    defaults = {
        "num_recycle": 1,
        "recycle_early_stop_tolerance": 0.5,
        "calc_extra_ptm": False,
        "use_probs_extra": True,
        "rank_by": "auto",
        "stop_at_score": 100.0,
        "use_bfloat16": True,
    }
    config = cf_config.model_config(name, recycling_steps=1)
    return Model(name, config, FAKE_NETWORK, profile="colabfold", options=defaults | options)


TEMPLATE = synthetic_backbone_template(SEQ_A)
TWO_CHAINS = Assembly([Protein(SEQ_A), Protein(SEQ_B)])
WITH_TEMPLATE = Assembly([Protein(SEQ_A, templates=[TEMPLATE])])
DIFFERENT_MSAS = Assembly([Protein(SEQ_A), Protein(SEQ_A, unpaired_msa=f">q\n{SEQ_A}\n>h\nACDEFGK\n")])


@pytest.mark.parametrize(
    ("name", "profile", "source", "kwargs", "error", "match"),
    [
        ("model_1_multimer_v3", "deepmind", TWO_CHAINS, {"msas": []}, TypeError, "on Protein entries"),
        ("model_1_multimer_v3", "deepmind", TWO_CHAINS, {"templates": [None] * 2}, TypeError, "on Protein entries"),
        ("model_1_multimer_v3", "colabfold", TWO_CHAINS, {"msas": []}, TypeError, "on Protein entries"),
        ("model_1_multimer_v3", "deepmind", DIFFERENT_MSAS, {}, ValueError, "chains 1 and 2 share a sequence"),
        ("model_1_multimer_v3", "colabfold", DIFFERENT_MSAS, {}, ValueError, "chains 1 and 2 share a sequence"),
        (
            "model_1_multimer_v3",
            "deepmind",
            Assembly([Protein(SEQ_A), Ligand("ATP")]),
            {"fetch_msas": True},
            ValueError,
            "ligand",
        ),
        ("model_1_ptm", "deepmind", TWO_CHAINS, {"fetch_msas": True}, ValueError, "monomer model"),
        ("model_3_ptm", "deepmind", WITH_TEMPLATE, {"fetch_msas": True}, ValueError, "model_3_ptm does not take temp"),
        ("model_3_ptm", "deepmind", SEQ_A, {"templates": {}}, ValueError, "model_3_ptm does not take templates"),
        *(
            (name, profile, SEQ_A, {"msas": msas}, ValueError, "MSA's first row")
            for name, profile, msas in (
                ("model_1_ptm", "deepmind", [f">q\n{SEQ_B}\n"]),
                ("model_1_ptm", "colabfold", f">q\n{SEQ_B}\n"),
                ("model_1_multimer_v3", "deepmind", [ChainInput(SEQ_A, [f">q\n{SEQ_B}\n"])]),
            )
        ),
        ("model_1_ptm", "deepmind", SEQ_A.lower(), {}, ValueError, "unsupported letters"),
        ("model_1_ptm", "colabfold", SEQ_A.lower(), {}, ValueError, "unsupported letters"),
        (
            "model_3_ptm",
            "deepmind",
            features_for_job(WITH_TEMPLATE),
            {},
            ValueError,
            "model_3_ptm does not take templates",
        ),
        ("model_1_ptm", "deepmind", features_for_job(WITH_TEMPLATE), {"seed": 1}, ValueError, "seed=1"),
        ("model_1_ptm", "colabfold", WITH_TEMPLATE, {"fetch_msas": True}, NotImplementedError, "ptm templates"),
        (
            "model_1_ptm",
            "colabfold",
            SEQ_A,
            {"pairing": "rows", "pad": True, "tf_threads": 2},
            NotImplementedError,
            r"\['pairing', 'pad', 'tf_threads'\] need a profile='deepmind' model",
        ),
    ],
)
def test_input_that_cannot_be_honoured_is_refused(monkeypatch, name, profile, source, kwargs, error, match):
    monkeypatch.setattr("mufold.msa_server.fetch_alignments", lambda *_a, **_kw: pytest.fail("fetched MSAs"))
    with pytest.raises(error, match=match):
        predict(_fake_model(name, profile), source, **kwargs)


def _colabfold_run(monkeypatch, source: Any, **options: Any) -> tuple[Prediction, dict[str, Any]]:
    seen: dict[str, Any] = {}

    def run_network(_network, batch, **kwargs):
        seen.update(kwargs, batch=batch)
        n = batch["aatype"].shape[0]
        out = {
            "structure_module": {
                "final_atom_positions": np.zeros((n, 37, 3), np.float32),
                "final_atom_mask": np.ones((n, 37), np.float32),
            },
            "plddt": np.full(n, 85.0, np.float16),
            **dict.fromkeys(("mean_plddt", "ptm", "iptm", "ranking_confidence", "tol"), np.float16(0.5)),
        }
        return out, 1, []

    monkeypatch.setattr(cf_model, "_network_for", lambda model, _: model.network)
    monkeypatch.setattr(cf_model, "run_network", run_network)
    return predict(_fake_model("model_1_multimer_v3", "colabfold", **options), source), seen


@pytest.mark.parametrize(
    ("rows_a", "rows_b", "expected"),
    [
        (("h1 key=1", "h2 key=2", "h3 key=3"), ("h2 key=2", "h1 key=1"), ["KE", "RR"]),
        (("r1", "r2"), ("r1", "r2"), ["KR", "RE"]),
    ],
    ids=["keyed", "by row"],
)
def test_colabfold_pairs_the_rows_of_a_job(monkeypatch, rows_a, rows_b, expected):
    msas = [
        f">q\n{seq}\n" + "".join(f">{name}\n{seq[:-1]}{last}\n" for name, last in zip(rows, lasts, strict=False))
        for seq, rows, lasts in ((SEQ_A, rows_a, "KRW"), (SEQ_B, rows_b, "RE"))
    ]
    job = Assembly([Protein(SEQ_A, ids="H", paired_msa=msas[0]), Protein(SEQ_B, ids="L", paired_msa=msas[1])])
    prediction, seen = _colabfold_run(monkeypatch, job)
    last = seen["batch"]["msa"][1 : 1 + len(expected), [len(SEQ_A) - 1, -1]]
    assert ["".join(residue_constants.restypes[i] for i in row) for row in last] == expected
    assert prediction.sequences == [SEQ_A, SEQ_B]
    assert prediction.chain_ids == ("H", "L")
    assert prediction.job is job


@pytest.mark.parametrize(("use_bfloat16", "precision"), [(True, None), (False, "fp32")])
def test_colabfold_use_bfloat16_sets_the_precision(monkeypatch, use_bfloat16, precision):
    _, seen = _colabfold_run(monkeypatch, [SEQ_A, SEQ_B], use_bfloat16=use_bfloat16)
    assert seen["precision"] == precision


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
        chain_ids=("H", "L"),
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
        chain_ids=("H",),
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
    assert set(chains) == {"H", "L"}
    assert chains["H"] == pytest.approx(float(predicted_tm_score(logits[:7, :7], breaks)))
    assert chains["L"] == pytest.approx(float(predicted_tm_score(logits[7:, 7:], breaks)))

    summary = p.summary()
    assert set(summary) == {"structure", "plddt", "pae", "ptm", "iptm", "chains_ptm", "ranking_confidence"}
    assert summary["pae"].shape == (12, 12)
    assert summary["structure"].startswith("data_prediction")
    atoms = p.atoms()
    assert sorted(set(atoms.chain_id)) == ["H", "L"]
    assert p.confidence is not None
    first = atoms[atoms.res_id == 1]
    assert np.allclose(first.b_factor[first.chain_id == "H"], p.confidence.plddt_token[0, 0] * 100.0)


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
    assert sample.chain_ids == ("H", "L")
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
    assert ms.chain_ids == ("H",)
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
