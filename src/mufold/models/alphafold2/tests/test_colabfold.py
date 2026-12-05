import io
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold.models.alphafold2.colabfold import config as cf_config
from mufold.models.alphafold2.colabfold import features as cf_features
from mufold.models.alphafold2.colabfold import scores as cf_scores
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data.features import parse_a3m
from mufold.models.alphafold2.model.attention import Attention, GlobalAttention, with_softmax
from mufold.models.alphafold2.nn import bfloat16_params
from mufold.weights import repo_path

FIXTURES = Path(__file__).parent / "fixtures" / "colabfold"
WEIGHTS = repo_path("alphafold2")
MULTIMER_CASES = ["cf_multimer_msa", "cf_multimer_genie3_msa", "cf_multimer_single"]
TEMPLATE_CASE = "cf_multimer_template"
ALL_MULTIMER = [*MULTIMER_CASES, TEMPLATE_CASE]
EXTRA_PTM_KEYS = ("pairwise_actifptm", "pairwise_iptm", "per_chain_ptm", "actifptm")


def load_case(name: str) -> tuple[dict, dict, dict, dict]:
    path = FIXTURES / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"{path.name} not captured")
    with np.load(path) as data:
        meta = json.loads(str(data["meta"]))
        raw = {k[4:]: data[k] for k in data.files if k.startswith("raw:")}
        batch = {k[6:]: data[k] for k in data.files if k.startswith("batch:")}
        rest = {k: data[k] for k in data.files if ":" in k and k.split(":")[0] not in ("raw", "batch")}
    return meta, raw, batch, rest


def model_result(rest: dict, index: int) -> dict:
    out: dict = {}
    for key, value in rest.items():
        tag, _, path = key.partition(":")
        if tag != f"model{index}":
            continue
        node = out
        *parents, leaf = path.split("/")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def scores_of(meta: dict, index: int) -> dict:
    tag = meta["tags"][index]
    return next(v for k, v in meta["scores"].items() if k.endswith(tag))


def _weights(name: str) -> str | Path:
    file = f"params_{name}.safetensors"
    path = join(WEIGHTS, file)
    if not exists(path):
        pytest.skip(f"{file} not converted")
    return path


def multimer_chains(meta: dict) -> tuple[list, bool]:
    from mufold.models.alphafold2.colabfold.model import _chains
    from mufold.msa_server import ChainAlignments

    query = meta["queries"][0]
    seqs = query[1]
    if "mmseqs" in meta:
        mmseqs = meta["mmseqs"]
        msas = {s: ChainAlignments(mmseqs["unpaired"][s], mmseqs["paired"][s]) for s in seqs}
        return _chains(seqs, msas, None, False)
    if query[2] is not None:
        return _chains(seqs, query[2][0], None, False)
    return _chains(seqs, None, None, False)


def test_compiled_model_is_model_3_unless_ptm_templates():
    assert cf_config.compiled_model("model_1_ptm") == "model_3_ptm"
    assert cf_config.compiled_model("model_5_ptm") == "model_3_ptm"
    assert cf_config.compiled_model("model_2_ptm", use_templates=True) == "model_1_ptm"
    assert cf_config.compiled_model("model_4_ptm", use_templates=True) == "model_3_ptm"
    assert cf_config.compiled_model("model_5_multimer_v3") == "model_3_multimer_v3"


@pytest.mark.parametrize(
    ("name", "kwargs", "expected"),
    [
        ("model_1_multimer_v3", {"single_sequence": True}, (1, 1, 1)),
        ("model_1_multimer_v3", {"single_sequence": True, "use_templates": True}, (5, 1, 5)),
        ("model_1_ptm", {"single_sequence": True}, (1, 1, 1)),
        ("model_1_multimer_v3", {"single_sequence": False}, (508, 2048, 508)),
        ("model_1_multimer_v3", {"single_sequence": False, "num_seqs": 42}, (42, 1, 508)),
        (
            "model_1_ptm",
            {"single_sequence": False, "num_seqs": 182, "max_msa": (16, 48)},
            (16, 48, 16),
        ),
        ("model_1_ptm", {"single_sequence": False, "num_seqs": 600}, (512, 88, 512)),
    ],
)
def test_msa_limits(name: str, kwargs: dict, expected: tuple[int, int, int]):
    limits = cf_config.msa_limits(name, **kwargs)
    assert (limits.max_seq, limits.max_extra_seq, limits.pad_seq) == expected


def test_msa_limits_match_the_runs():
    for name in ("cf_monomer_single", "cf_multimer_single", TEMPLATE_CASE):
        path = FIXTURES / f"{name}.npz"
        if not path.exists():
            continue
        meta, *_ = load_case(name)
        cfg = meta["config"]
        preset = "model_1_ptm" if cfg["model_type"] == "alphafold2_ptm" else "model_1_multimer_v3"
        limits = cf_config.msa_limits(preset, single_sequence=True, use_templates=cfg["use_templates"])
        assert (limits.max_seq, limits.max_extra_seq) == (cfg["max_seq"], cfg["max_extra_seq"])


def test_fuse_params_concatenates_left_then_right():
    scope = "alphafold/alphafold_iteration/evoformer/evoformer_iteration/triangle_multiplication_incoming"
    rng = np.random.default_rng(0)
    projections = ("left_projection", "right_projection", "left_gate", "right_gate")
    flat = {f"{scope}/{m}//{p}": rng.normal(size=(2, 4, 3)) for m in projections for p in ("weights", "bias")}
    norms = ("center_layer_norm", "layer_norm_input")
    flat |= {f"{scope}/{m}//{p}": rng.normal(size=(2, 4)) for m in norms for p in ("scale", "offset")}
    fused = cf_config.fuse_params(flat)
    for part in ("projection", "gate"):
        for p in ("weights", "bias"):
            expected = np.concatenate([flat[f"{scope}/left_{part}//{p}"], flat[f"{scope}/right_{part}//{p}"]], -1)
            np.testing.assert_array_equal(fused[f"{scope}/{part}//{p}"], expected)
    np.testing.assert_array_equal(fused[f"{scope}/left_norm_input//scale"], flat[f"{scope}/layer_norm_input//scale"])
    assert f"{scope}/center_norm//offset" in fused
    assert f"{scope}/left_gate//bias" not in fused


def test_softmax_switch_defaults_to_deepmind():
    cfg = model_config("model_1_ptm").model.embeddings_and_evoformer.evoformer
    att = Attention(cfg.msa_row_attention_with_pair_bias, 8, 8, 8, key=jax.random.key(0))
    assert att.softmax == "deepmind"
    switched = with_softmax({"a": att, "g": [att]}, "colabfold")
    assert switched["a"].softmax == "colabfold"
    assert switched["g"][0].softmax == "colabfold"
    assert att.softmax == "deepmind"
    assert switched["a"].query_w is att.query_w
    glob = GlobalAttention(cfg.msa_column_attention, 8, 8, 8, key=jax.random.key(1))
    assert with_softmax(glob, "colabfold").softmax == "colabfold"


@pytest.mark.parametrize(
    ("preset", "stack"),
    [
        ("model_1_ptm", "extra_msa_stack"),
        ("model_1_ptm", "evoformer_iteration"),
        ("model_1_multimer_v3", "evoformer_iteration"),
    ],
)
def test_evoformer_block_matches_colabfold(preset: str, stack: str, on_cpu):
    from mufold.models.alphafold2.inference import load_model

    path = FIXTURES / "cf_evoformer_blocks.npz"
    if not path.exists():
        pytest.skip("cf_evoformer_blocks not captured")
    _weights(preset)
    with np.load(path) as data:
        tag = f"{preset}/{stack}"
        fixture = {k.removeprefix(tag + "/"): data[k] for k in data.files if k.startswith(tag)}
    network = load_model(preset, profile="colabfold").result().network
    block = getattr(network.alphafold_iteration.evoformer, stack)
    block = bfloat16_params(jax.tree.map(lambda x: x[0], block))
    bf16 = {k: jnp.asarray(v, jnp.bfloat16) for k, v in fixture.items() if k.startswith(("in_", "msa_", "pair_"))}
    run = eqx.filter_jit(lambda b: b(bf16["in_msa"], bf16["in_pair"], bf16["msa_mask"], bf16["pair_mask"]))
    msa, pair = run(block)
    np.testing.assert_array_equal(np.asarray(msa, np.float32), fixture["out_msa"])
    np.testing.assert_array_equal(np.asarray(pair, np.float32), fixture["out_pair"])


@pytest.mark.parametrize("name", ["cf_monomer_msa", "cf_monomer_single"])
def test_monomer_features_match_colabfold(name: str):
    meta, raw_ref, batch_ref, _ = load_case(name)
    query = meta["queries"][0]
    a3m = query[2][0] if query[2] is not None else None
    cfg = meta["config"]
    num_seqs = None if a3m is None else len(parse_a3m(a3m).sequences)
    limits = cf_config.msa_limits(
        "model_1_ptm",
        single_sequence=a3m is None,
        num_seqs=num_seqs,
        max_msa=(16, 48) if name == "cf_monomer_msa" else None,
    )
    config = cf_config.model_config("model_1_ptm", max_seq=limits.max_seq, max_extra_seq=limits.max_extra_seq)
    raw, batch = cf_features.monomer_features(query[1], a3m, config, random_seed=cfg["random_seed"])
    for key, value in raw_ref.items():
        if value.dtype.kind not in "OSU":
            np.testing.assert_array_equal(raw[key], value, err_msg=key)
    assert set(batch_ref) - set(batch) == {"is_distillation"}
    for key, value in batch.items():
        assert value.dtype == batch_ref[key].dtype, key
        np.testing.assert_array_equal(value, batch_ref[key], err_msg=key)


def test_monomer_tensorflow_emulation_differs_from_colabfolds():
    from mufold.models.alphafold2.data.monomer import process_features

    meta, _, batch_ref, _ = load_case("cf_monomer_msa")
    query = meta["queries"][0]
    config = cf_config.model_config("model_1_ptm", max_seq=16, max_extra_seq=48)
    raw, _ = cf_features.monomer_features(query[1], query[2][0], config, random_seed=0)
    tf = process_features(raw, config, random_seed=0, pad=True, emulate="tensorflow")
    assert not np.array_equal(tf["msa_feat"], batch_ref["msa_feat"])
    np.testing.assert_array_equal(tf["true_msa"], batch_ref["true_msa"])


@pytest.mark.parametrize("name", MULTIMER_CASES)
def test_multimer_features_match_colabfold(name: str):
    meta, _, batch_ref, _ = load_case(name)
    chains, single = multimer_chains(meta)
    max_msa = (32, 64) if name == "cf_multimer_msa" else None
    limits = cf_config.msa_limits("model_1_multimer_v3", single_sequence=single, max_msa=max_msa)
    batch = cf_features.process_multimer_features(chains, min_num_seq=limits.pad_seq + 4)
    assert set(batch) == set(batch_ref)
    for key, value in batch.items():
        assert np.asarray(value).dtype == batch_ref[key].dtype, key
        np.testing.assert_array_equal(value, batch_ref[key], err_msg=key)


def test_unserialize_a3m_reads_genie3s_complex_msa():
    meta, *_ = load_case("cf_multimer_genie3_msa")
    seqs, cards, unpaired, paired = cf_features.unserialize_a3m(meta["a3m"])
    assert seqs == meta["queries"][0][1]
    assert cards == [1, 1]
    assert unpaired[0].count(">") == 1
    assert paired is not None
    assert all(p.count(">") == 1 for p in paired)


def _template_structure(cif_text: str):
    from biotite.structure.io import pdbx

    return pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(cif_text)), model=1)


def test_template_features_match_colabfolds_hhsearch():
    from mufold.models.alphafold2.data.templates import template_features

    meta, _, batch_ref, rest = load_case(TEMPLATE_CASE)
    target = meta["queries"][0][1][1]
    assert rest["template:binder:template_aatype"].size == 0
    ours = template_features(target, _template_structure(meta["template_cif"]), "A")
    ref = {k.removeprefix("template:target:"): v for k, v in rest.items() if k.startswith("template:target:")}
    np.testing.assert_array_equal(np.argmax(ours["template_aatype"], -1), np.argmax(ref["template_aatype"], -1))
    np.testing.assert_array_equal(ours["template_all_atom_masks"], ref["template_all_atom_masks"])
    np.testing.assert_array_equal(ours["template_all_atom_positions"], ref["template_all_atom_positions"])
    from mufold.models.alphafold2.colabfold.features import ColabFoldChain, process_multimer_features

    binder = meta["queries"][0][1][0]
    chains = [ColabFoldChain(binder), ColabFoldChain(target, templates=ours)]
    batch = process_multimer_features(chains, min_num_seq=5 + 4)
    for key in ("template_aatype", "template_all_atom_mask", "template_all_atom_positions"):
        np.testing.assert_array_equal(batch[key], batch_ref[key], err_msg=key)


@pytest.mark.parametrize("name", ALL_MULTIMER)
def test_scores_json_matches_colabfold(name: str):
    meta, _, batch, rest = load_case(name)
    for index in range(len(meta["tags"])):
        result = model_result(rest, index)
        expected = scores_of(meta, index)
        if "pae_matrix_with_logits" not in result:  # The fixture stores logits for model 0 only.
            expected = {k: v for k, v in expected.items() if k not in EXTRA_PTM_KEYS}
        scores = cf_scores.scores_json(
            result,
            asym_id=batch["asym_id"],
            seq_len=batch["aatype"].shape[-1],
            is_complex=True,
            recycles=meta["models"][index]["recycles"],
            calc_extra_ptm="pae_matrix_with_logits" in result and meta["config"]["calc_extra_ptm"],
        )
        assert scores == expected, meta["tags"][index]


@pytest.mark.parametrize("name", ["cf_monomer_msa", "cf_monomer_single", *ALL_MULTIMER])
def test_ranking_matches_colabfold(name: str):
    meta, *_, rest = load_case(name)
    confidences = [model_result(rest, i)["ranking_confidence"] for i in range(len(meta["tags"]))]
    order = cf_scores.rank_models(confidences)
    assert [f"rank_{n + 1:03d}_{meta['tags'][i]}" for n, i in enumerate(order)] == meta["ranking"]
