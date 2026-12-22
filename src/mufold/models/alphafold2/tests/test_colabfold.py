import io

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists, join

from mufold import cif as pdbx
from mufold.models.alphafold2.colabfold import config as cf_config
from mufold.models.alphafold2.colabfold import features as cf_features
from mufold.models.alphafold2.colabfold import scores as cf_scores
from mufold.models.alphafold2.colabfold.model import _chains
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.config import model_config
from mufold.models.alphafold2.data.features import parse_a3m
from mufold.models.alphafold2.data.templates import template_features
from mufold.models.alphafold2.inference import load_model
from mufold.models.alphafold2.model.attention import Attention, GlobalAttention, with_softmax
from mufold.models.alphafold2.nn import bfloat16_params
from mufold.models.alphafold2.tests.parity import fixture_path, read_npz
from mufold.msa_server import ChainAlignments
from mufold.weights import repo_path

WEIGHTS = repo_path("alphafold2")
MULTIMER_CASES = ["cf_multimer_msa", "cf_multimer_genie3_msa", "cf_multimer_single"]
ALL_CASES = ["cf_monomer_msa", "cf_monomer_single", *MULTIMER_CASES, "cf_multimer_template"]
EXTRA_PTM_KEYS = ("pairwise_actifptm", "pairwise_iptm", "per_chain_ptm", "actifptm")


def load_case(name: str) -> tuple[dict, dict[str, dict]]:
    groups, meta = read_npz("colabfold", name)
    return meta, groups


def model_result(groups: dict[str, dict], index: int) -> dict:
    out: dict = {}
    for path, value in groups[f"model{index}"].items():
        node = out
        *parents, leaf = path.split("/")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def scores_of(meta: dict, index: int) -> dict:
    tag = meta["tags"][index]
    return next(v for k, v in meta["scores"].items() if k.endswith(tag))


def require_weights(name: str) -> None:
    if not exists(join(WEIGHTS, f"params_{name}.safetensors")):
        pytest.skip(f"params_{name} not converted")


def multimer_chains(meta: dict) -> tuple[list, bool]:
    query = meta["queries"][0]
    seqs = query[1]
    if "mmseqs" in meta:
        mmseqs = meta["mmseqs"]
        msas = {s: ChainAlignments(mmseqs["unpaired"][s], mmseqs["paired"][s]) for s in seqs}
        return _chains(seqs, msas, None, False)
    if query[2] is not None:
        return _chains(seqs, query[2][0], None, False)
    return _chains(seqs, None, None, False)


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
    fixture = {
        k.removeprefix(f"{preset}/{stack}/"): v
        for k, v in np.load(fixture_path("colabfold", "cf_evoformer_blocks")).items()
        if k.startswith(f"{preset}/{stack}/")
    }
    require_weights(preset)
    network = load_model(preset, profile="colabfold").result().network
    block = getattr(network.alphafold_iteration.evoformer, stack)
    block = bfloat16_params(jax.tree.map(lambda x: x[0], block))
    bf16 = {k: jnp.asarray(v, jnp.bfloat16) for k, v in fixture.items() if k.startswith(("in_", "msa_", "pair_"))}
    run = eqx.filter_jit(lambda b: b(bf16["in_msa"], bf16["in_pair"], bf16["msa_mask"], bf16["pair_mask"]))
    for actual, want in zip(run(block), (fixture["out_msa"], fixture["out_pair"]), strict=True):
        # The reference is itself up to 2.2% away from the same block in fp32.
        assert np.linalg.norm(np.asarray(actual, np.float32) - want) < 0.025 * np.linalg.norm(want)


@pytest.mark.parametrize("name", ["cf_monomer_msa", "cf_monomer_single"])
def test_monomer_features_match_colabfold(name: str):
    meta, groups = load_case(name)
    raw_ref, batch_ref = groups["raw"], groups["batch"]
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


@pytest.mark.parametrize("name", MULTIMER_CASES)
def test_multimer_features_match_colabfold(name: str):
    meta, groups = load_case(name)
    batch_ref = groups["batch"]
    chains, single = multimer_chains(meta)
    max_msa = (32, 64) if name == "cf_multimer_msa" else None
    limits = cf_config.msa_limits("model_1_multimer_v3", single_sequence=single, max_msa=max_msa)
    batch = cf_features.process_multimer_features(chains, min_num_seq=limits.pad_seq + 4)
    assert set(batch) == set(batch_ref)
    for key, value in batch.items():
        assert np.asarray(value).dtype == batch_ref[key].dtype, key
        np.testing.assert_array_equal(value, batch_ref[key], err_msg=key)


def test_unserialize_a3m_reads_genie3s_complex_msa():
    meta, _ = load_case("cf_multimer_genie3_msa")
    seqs, cards, unpaired, paired = cf_features.unserialize_a3m(meta["a3m"])
    assert seqs == meta["queries"][0][1]
    assert cards == [1, 1]
    assert unpaired[0].count(">") == 1
    assert paired is not None
    assert all(p.count(">") == 1 for p in paired)


def test_paired_only_a3m_gives_every_chain_its_query():
    a3m = "#8,5\t1,1\n>101\t102\nMKTAYIAKGGWWH\n>x\ty\nMKTAYIARGGWWC\n"
    seqs, _, unpaired, paired = cf_features.unserialize_a3m(a3m)
    chains = [cf_features.ColabFoldChain(*parts) for parts in zip(seqs, unpaired, paired, strict=True)]
    batch = cf_features.process_multimer_features(chains)
    letters = np.array(residue_constants.restypes_with_x_and_gap)
    rows = ["".join(row) for row in letters[batch["msa"][: batch["num_alignments"]]]]
    assert rows == ["MKTAYIAKGGWWH", "MKTAYIARGGWWC", "MKTAYIAK-----", "--------GGWWH"]


def template_of(meta: dict) -> dict:
    structure = pdbx.get_structure(pdbx.CIFFile.read(io.StringIO(meta["template_cif"])), model=1)
    return template_features(meta["queries"][0][1][1], structure, "A")


def test_template_features_match_colabfolds_hhsearch():
    meta, groups = load_case("cf_multimer_template")
    binder, target = meta["queries"][0][1]
    ours, ref = template_of(meta), {k.removeprefix("target:"): v for k, v in groups["template"].items()}
    np.testing.assert_array_equal(np.argmax(ours["template_aatype"], -1), np.argmax(ref["template_aatype"], -1))
    np.testing.assert_array_equal(ours["template_all_atom_masks"], ref["template_all_atom_masks"])
    np.testing.assert_array_equal(ours["template_all_atom_positions"], ref["template_all_atom_positions"])
    chains = [cf_features.ColabFoldChain(binder), cf_features.ColabFoldChain(target, templates=ours)]
    batch = cf_features.process_multimer_features(chains, min_num_seq=5 + 4)
    for key in ("template_aatype", "template_all_atom_mask", "template_all_atom_positions"):
        np.testing.assert_array_equal(batch[key], groups["batch"][key], err_msg=key)


@pytest.mark.parametrize("name", ALL_CASES)
def test_scores_and_ranking_match_colabfold(name: str):
    meta, groups = load_case(name)
    batch, is_complex = groups["batch"], "multimer" in name
    results = [model_result(groups, i) for i in range(len(meta["tags"]))]
    order = cf_scores.rank_models([result["ranking_confidence"] for result in results])
    assert [f"rank_{n + 1:03d}_{meta['tags'][i]}" for n, i in enumerate(order)] == meta["ranking"]
    for index, result in enumerate(results):
        expected = scores_of(meta, index)
        if "pae_matrix_with_logits" not in result:  # The fixture stores logits for model 0 only.
            expected = {k: v for k, v in expected.items() if k not in EXTRA_PTM_KEYS}
        scores = cf_scores.scores_json(
            result,
            asym_id=batch["asym_id"],
            chain_ids="AB",
            seq_len=batch["aatype"].shape[-1],
            is_complex=is_complex,
            recycles=meta["models"][index]["recycles"],
            calc_extra_ptm="pae_matrix_with_logits" in result and meta["config"]["calc_extra_ptm"],
        )
        assert scores == expected, meta["tags"][index]
