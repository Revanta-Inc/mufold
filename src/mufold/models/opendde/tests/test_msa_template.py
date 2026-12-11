import numpy as np
import pytest

from mufold.models.opendde.data.constants import GAP_RESTYPE
from mufold.models.opendde.data.msa import (
    Alignment,
    ChainMsa,
    alignment_from_a3m,
    assemble_msa,
    encode_alignment,
    token_columns,
)
from mufold.models.opendde.data.template import (
    MAX_TEMPLATES,
    ChainTemplates,
    EncodedTemplate,
    template_features,
    template_pair_features,
    template_slots,
)
from mufold.msa import parse_fasta, read_a3m

A3M = ">query\nACDEFGHIK\n>exact repeat\nACDEFGHIK\n>with insertions\nAC-EFghGHIK\n>gapped ends\n--DEFGHI-\n"


def test_parse_fasta_splits_records():
    sequences, descriptions = parse_fasta(A3M)
    assert len(sequences) == 4
    assert descriptions[2] == "with insertions"
    assert sequences[0] == "ACDEFGHIK"


def test_parse_fasta_joins_wrapped_lines():
    sequences, _ = parse_fasta(">a\nACD\nEFG\n>b\nHIK\n")
    assert sequences == ["ACDEFG", "HIK"]


def test_parse_fasta_tolerates_blank_lines_and_whitespace():
    sequences, _ = parse_fasta("\n>a\n  ACD  \n\n>b\nEFG\n\n")
    assert sequences == ["ACD", "EFG"]


def test_read_a3m_from_disk(tmp_path):
    path = tmp_path / "x.a3m"
    path.write_text(A3M)
    assert read_a3m(path)[0][0] == "ACDEFGHIK"


def test_unknown_alphabet_is_rejected():
    with pytest.raises(ValueError, match="no alignment alphabet"):
        encode_alignment(["AC"], "ligand")


def test_empty_alignment_is_empty_not_an_error():
    msa, deletions = encode_alignment([], "protein")
    assert msa.shape == (0, 0)
    assert deletions.shape == (0, 0)


def test_deduplication_ignores_insertions():
    text = ">a\nACDEFGHIK\n>b\nACdefDEFGHIK\n>c\nACqqqDEFGHIK\n>d\nACDEFGHIR\n"
    assert alignment_from_a3m(text, "protein", deduplicate=False).depth == 4
    assert alignment_from_a3m(text, "protein").depth == 2


def test_depth_limit_truncates():
    assert alignment_from_a3m(A3M, "protein", max_depth=2).depth == 2


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError, match="does not match"):
        Alignment(msa=np.zeros((2, 3)), deletions=np.zeros((2, 4)))


def _assemble(*chains: ChainMsa) -> dict[str, np.ndarray]:
    sequences = [c.sequence for c in chains]
    asym = np.concatenate([np.full(len(q), i) for i, q in enumerate(sequences)])
    residue = np.concatenate([np.arange(1, len(q) + 1) for q in sequences])
    return assemble_msa(list(chains), token_columns(asym, residue, sequences))


QUERY = "ACDEFGHIK"


def test_query_heads_both_blocks_when_nothing_is_paired():
    f = _assemble(ChainMsa("protein", QUERY, unpaired=A3M))
    rows = f["msa"].argmax(-1)
    assert rows.shape[0] == 4
    np.testing.assert_array_equal(rows[0], rows[1])


def test_chains_are_laid_out_side_by_side():
    f = _assemble(ChainMsa("protein", QUERY, unpaired=A3M), ChainMsa("protein", "WYVAC"))
    rows = f["msa"].argmax(-1)
    assert rows.shape == (3, len(QUERY) + 5)
    assert (rows[0, len(QUERY) :] != GAP_RESTYPE).all()
    assert (rows[1:, len(QUERY) :] == GAP_RESTYPE).all()
    assert float(f["msa_mask"].min()) == 1.0


def test_assembling_nothing_is_rejected():
    with pytest.raises(ValueError, match="no alignments"):
        assemble_msa([], np.zeros(0, np.int64))


@pytest.fixture
def one_template():
    rng = np.random.default_rng(0)
    n_res, n_dense = 6, 24
    return EncodedTemplate(
        aatype=rng.integers(0, 20, n_res).astype(np.int32),
        atom_positions=rng.normal(scale=5.0, size=(n_res, n_dense, 3)).astype(np.float32),
        atom_mask=(rng.random((n_res, n_dense)) > 0.2).astype(np.float32),
    )


def test_distogram_puts_near_pairs_in_low_bins():
    n_res, n_dense = 3, 24
    positions = np.zeros((n_res, n_dense, 3), np.float32)
    template = EncodedTemplate(
        aatype=np.zeros(n_res, np.int32),
        atom_positions=positions,
        atom_mask=np.ones((n_res, n_dense), np.float32),
    )
    f = template_pair_features(template)
    np.testing.assert_array_equal(f["template_distogram"], 0.0)


def test_unresolved_atoms_contribute_nothing(one_template):
    blanked = EncodedTemplate(
        one_template.aatype,
        one_template.atom_positions,
        np.zeros_like(one_template.atom_mask),
    )
    f = template_pair_features(blanked)
    np.testing.assert_array_equal(f["template_distogram"], 0.0)
    np.testing.assert_array_equal(f["template_unit_vector"], 0.0)
    np.testing.assert_array_equal(f["template_pseudo_beta_mask"], 0.0)


def test_template_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        EncodedTemplate(
            aatype=np.zeros(3, np.int32),
            atom_positions=np.zeros((3, 24, 3), np.float32),
            atom_mask=np.zeros((4, 24), np.float32),
        )


def test_featurizing_no_templates_is_rejected():
    with pytest.raises(ValueError, match="no templates"):
        template_features([])


def test_template_slots_match_the_reference_placeholders():
    empty = template_slots([ChainTemplates(7), ChainTemplates(4)], np.arange(11))
    assert empty["template_aatype"].shape == (MAX_TEMPLATES, 11)
    assert (empty["template_aatype"] == GAP_RESTYPE).all()
    assert not (empty["template_aatype"] == 0).any()
    for key in (
        "template_distogram",
        "template_pseudo_beta_mask",
        "template_unit_vector",
        "template_backbone_frame_mask",
    ):
        assert not empty[key].any(), key


def test_given_templates_are_gap_padded_to_the_slot_count(one_template):
    slots = template_slots([ChainTemplates(one_template.n_res, [one_template])], np.arange(one_template.n_res))
    assert slots["template_aatype"].shape[0] == MAX_TEMPLATES
    np.testing.assert_array_equal(slots["template_aatype"][0], one_template.aatype)
    assert (slots["template_aatype"][1:] == GAP_RESTYPE).all()
    assert not slots["template_pseudo_beta_mask"][1:].any()


def test_folded_template_slots_give_the_four_slot_trunk(one_template):
    import equinox as eqx
    import jax

    from mufold.models.opendde.inference import _template_block
    from mufold.nn.alphafold3.template import TemplateEmbedder, fold_template_slots

    empty_slots = template_slots([ChainTemplates(9)], np.arange(9))
    _, empty_mult = fold_template_slots(empty_slots)
    assert empty_mult.tolist() == [4.0]

    n = one_template.n_res
    slots = template_slots([ChainTemplates(n, [one_template])], np.arange(n))
    folded, multiplicity = fold_template_slots(slots)
    assert multiplicity.tolist() == [1.0, 3.0]
    embedder = TemplateEmbedder(key=jax.random.key(0), n_blocks=1, c=32, c_z=16, hidden_scale_up=True)
    leaves, tree = jax.tree.flatten(embedder)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    embedder = jax.tree.unflatten(
        tree,
        [
            0.1 * jax.random.normal(k, x.shape) if eqx.is_inexact_array(x) else x
            for x, k in zip(leaves, keys, strict=True)
        ],
    )
    z = jax.random.normal(jax.random.key(2), (n, n, 16))
    four = embedder(_template_block(slots), z, trimul_kernel="xla", triattn_kernel="xla")
    two = embedder(_template_block(folded), z, multiplicity=multiplicity, trimul_kernel="xla", triattn_kernel="xla")
    np.testing.assert_allclose(two, four, rtol=1e-5, atol=1e-6)
