import numpy as np
import pytest
from biotite.structure import AtomArray
from tensorferry import exists

from mufold import RNA, Assembly, Ligand, Modification, Protein, RoundedResidue, SoftInputs, SoftSequence
from mufold.alphabet import AMINO_ACIDS
from mufold.output import sample_summary
from mufold.prediction import make_sample
from mufold.prepared import PreparedJob
from mufold.soft import apply_af3_soft_msa, encode_soft_channels, materialize_soft_job, prepare_soft_inputs
from mufold.weights import repo_path


def _one_hot(seq: str) -> np.ndarray:
    arr = np.zeros((len(seq), len(AMINO_ACIDS)), dtype=np.float32)
    for i, ch in enumerate(seq):
        arr[i, AMINO_ACIDS.index(ch)] = 1.0
    return arr


def test_soft_sequence_dense_sparse_and_validation() -> None:
    dense = SoftSequence("A", _one_hot("AC"), positions=[1, 2])
    sparse = SoftSequence("A", [{"A": 1.0}, {"C": 1.0}], positions=[1, 2])
    np.testing.assert_allclose(dense.probabilities, sparse.probabilities)

    tied = SoftSequence("A", [{"R": 0.5002, "A": 0.5002}], positions=[1])
    np.testing.assert_allclose(tied.probabilities.sum(axis=-1), [1.0], atol=1e-6)
    job = Assembly([Protein("G", ids="A")], name="tie")
    mat, rounded, _ = materialize_soft_job(job, SoftInputs(tied))
    assert isinstance(mat.components[0], Protein)
    assert mat.components[0].sequence == "A"
    assert rounded == (RoundedResidue("A", 1, "A"),)

    with pytest.raises(ValueError, match="sum to 1"):
        SoftSequence("A", [{"A": 0.5}])
    with pytest.raises(ValueError, match="nonnegative"):
        SoftSequence("A", [{"A": 1.5, "C": -0.5}])
    with pytest.raises(ValueError, match="duplicate"):
        SoftSequence("A", [{"A": 1.0}, {"C": 1.0}], positions=[2, 2])

    mod_job = Assembly(
        [
            Protein("ACDE", ids="A", modifications=(Modification(2, "SEP"),)),
            Ligand("ATP", ids="B"),
        ],
        name="mod",
    )
    with pytest.raises(ValueError, match="modification"):
        materialize_soft_job(mod_job, SoftInputs(SoftSequence("A", [{"G": 1.0}], positions=[2])))
    with pytest.raises(ValueError, match="must be a Protein"):
        materialize_soft_job(mod_job, SoftInputs(SoftSequence("B", [{"G": 1.0}], positions=[1])))
    with pytest.raises(ValueError, match="unknown chain"):
        materialize_soft_job(mod_job, SoftInputs(SoftSequence("Z", [{"G": 1.0}], positions=[1])))
    with pytest.raises(ValueError, match="outside chain"):
        materialize_soft_job(mod_job, SoftInputs(SoftSequence("A", [{"G": 1.0}], positions=[5])))


def test_materialize_soft_job_splits_homomers_updates_a3m_and_preserves_base_topology() -> None:
    a3m = ">query\nAAA\n>homolog1\nAAG\n"
    job = Assembly([Protein("AAA", ids=("A", "B"), unpaired_msa=a3m)], name="homomer")
    soft = SoftInputs(
        [
            SoftSequence("A", [{"W": 0.8, "Y": 0.2}], positions=[2]),
            SoftSequence("B", [{"G": 0.9, "A": 0.1}], positions=[3]),
        ]
    )
    mat, rounded, probs = materialize_soft_job(job, soft)
    assert len(mat.components) == 2
    p_a, p_b = mat.components
    assert isinstance(p_a, Protein)
    assert isinstance(p_b, Protein)
    assert p_a.ids == ("A",)
    assert p_a.sequence == "AWA"
    assert p_b.ids == ("B",)
    assert p_b.sequence == "AAG"
    assert p_a.unpaired_msa == ">query\nAWA\n>homolog1\nAAG\n"
    assert p_b.unpaired_msa == ">query\nAAG\n>homolog1\nAAG\n"
    assert rounded == (RoundedResidue("A", 2, "W"), RoundedResidue("B", 3, "G"))
    assert set(probs) == {("A", 2), ("B", 3)}

    wrapped = Assembly([Protein("ACDE", ids="A", unpaired_msa=">query\nAC\nDE\n>h1\nA-DE\n")], name="wrap")
    mat_wrap, _, _ = materialize_soft_job(wrapped, SoftInputs(SoftSequence("A", [{"W": 1.0}], positions=[1])))
    assert isinstance(mat_wrap.components[0], Protein)
    assert mat_wrap.components[0].unpaired_msa == ">query\nWCDE\n>h1\nA-DE\n"

    x_job = Assembly([Protein("XXX", ids="A")], name="x")
    soft_base = SoftInputs(SoftSequence("A", [{"M": 1.0}, {"K": 1.0}, {"T": 1.0}]), atom_topology="base_sequence")
    mat_base, rounded_base, _ = materialize_soft_job(x_job, soft_base)
    assert isinstance(mat_base.components[0], Protein)
    assert mat_base.components[0].sequence == "XXX"
    assert [r.amino_acid for r in rounded_base] == ["M", "K", "T"]


def test_sample_chain_plddt_and_chain_pair_min_pae_in_summary() -> None:
    atoms = AtomArray(5)
    atoms.chain_id = np.array(["A", "A", "B", "B", "B"])
    atoms.res_id = np.array([1, 2, 1, 1, 1])
    atoms.res_name = np.array(["GLY", "ALA", "ATP", "ATP", "ATP"])
    atoms.atom_name = np.array(["CA", "CA", "PG", "O1G", "O2G"])
    atoms.element = np.array(["C", "C", "P", "O", "O"])
    pae = np.array(
        [
            [1.0, 2.0, 6.0, 5.0, 7.0],
            [2.0, 1.5, 4.0, 8.0, 9.0],
            [3.5, 5.5, 0.5, 1.0, 2.0],
            [7.0, 6.5, 1.0, 0.4, 1.5],
            [8.0, 7.5, 2.0, 1.5, 0.8],
        ],
        dtype=np.float32,
    )
    sample = make_sample(
        index=0,
        atoms=atoms,
        coords=np.zeros((5, 3), dtype=np.float32),
        atom_token=np.array([0, 1, 2, 3, 4]),
        token_mol_type=["protein", "protein", "ligand", "ligand", "ligand"],
        plddt_token=np.array([0.80, 0.90, 0.50, 0.60, 0.70], dtype=np.float32),
        pae=pae,
        ptm=0.8,
        iptm=0.7,
    )
    assert sample.chain_plddt == {"A": pytest.approx(0.85), "B": pytest.approx(0.60)}
    assert sample.chain_pair_min_pae == {
        "A": {"A": pytest.approx(1.0), "B": pytest.approx(4.0)},
        "B": {"A": pytest.approx(3.5), "B": pytest.approx(0.4)},
    }
    summary = sample_summary(sample, rank=0)
    assert summary["chain_plddt"] == {"A": pytest.approx(85.0), "B": pytest.approx(60.0)}
    assert summary["chain_pair_min_pae"] == sample.chain_pair_min_pae

    no_conf = make_sample(
        index=0,
        atoms=atoms,
        coords=np.zeros((5, 3), dtype=np.float32),
        atom_token=np.array([0, 1, 2, 3, 4]),
        token_mol_type=["protein", "protein", "ligand", "ligand", "ligand"],
    )
    assert no_conf.chain_plddt is None
    assert no_conf.chain_pair_min_pae is None


def test_prepared_job_residue_atom_names_and_prebuilt_argmax_rejection() -> None:
    atoms = AtomArray(5)
    atoms.chain_id = np.array(["A", "A", "B", "B", "B"])
    atoms.res_id = np.array([1, 1, 1, 1, 1])
    atoms.res_name = np.array(["ALA", "ALA", "LIG1", "LIG1", "LIG1"])
    atoms.atom_name = np.array(["N", "CA", "C1", "C2", "O1"])
    atoms.element = np.array(["N", "C", "C", "C", "O"])
    atoms.hetero = np.array([False, False, True, True, True])

    class _DummyPrepared(PreparedJob):
        @property
        def token_mask(self) -> np.ndarray:
            return np.array([False, True, True, True, True], dtype=bool)

        @property
        def atom_mask(self) -> np.ndarray:
            return np.ones(5, dtype=bool)

        @property
        def atom_token(self) -> np.ndarray:
            return np.array([1, 1, 2, 3, 4])

        @property
        def token_mol_type(self) -> np.ndarray:
            return np.array(["protein", "ligand", "ligand", "ligand"])

    prep = _DummyPrepared(name="dummy", features={"token_index": np.arange(5)}, atom_array=atoms)
    assert prep.residue_atom_names() == {("A", 1): ("N", "CA"), ("B", 1): ("C1", "C2", "O1")}
    assert prep.residue_atom_names(ligands_and_modified_only=True) == {("B", 1): ("C1", "C2", "O1")}

    with pytest.raises(ValueError, match="atom_topology='argmax'"):
        prepare_soft_inputs(prep, SoftInputs(SoftSequence("A", [{"G": 1.0}], positions=[1])), lambda j: prep)
    with pytest.raises(ValueError, match="must be a Protein"):
        prepare_soft_inputs(
            prep,
            SoftInputs(SoftSequence("B", [{"G": 1.0}], positions=[1]), atom_topology="base_sequence"),
            lambda j: prep,
        )


def test_apply_af3_soft_msa_handles_gapped_and_conserved_homologs() -> None:
    atoms = AtomArray(3)
    atoms.chain_id = np.array(["A", "A", "A"])
    atoms.res_id = np.array([1, 2, 3])
    atoms.res_name = np.array(["ALA", "CYS", "ASP"])
    atoms.atom_name = np.array(["CA", "CA", "CA"])
    atoms.element = np.array(["C", "C", "C"])

    class _Mono(PreparedJob):
        @property
        def token_mask(self) -> np.ndarray:
            return np.ones(3, dtype=bool)

        @property
        def atom_mask(self) -> np.ndarray:
            return np.ones(3, dtype=bool)

        @property
        def atom_token(self) -> np.ndarray:
            return np.array([0, 1, 2])

        @property
        def token_mol_type(self) -> np.ndarray:
            return np.array(["protein", "protein", "protein"])

    msa_int = np.array([[0, 4, 3], [0, 4, 3], [0, 31, 3], [0, 4, 7]], dtype=np.int32)
    u_oh = np.eye(32, dtype=np.float32)[msa_int[1:]]
    profile = u_oh.mean(axis=0)
    prep = _Mono(
        name="m",
        features={"asym_id": np.zeros(3, dtype=np.int32), "entity_id": np.zeros(3, dtype=np.int32)},
        atom_array=atoms,
    )
    soft = SoftInputs(
        SoftSequence("A", [{"A": 0.6, "W": 0.4}, {"C": 0.5, "G": 0.5}], positions=[1, 2]), straight_through=()
    )
    _, aln_enc, prof_enc = encode_soft_channels(soft.sequence[0].probabilities, soft, list(range(20)), 32)
    msa_oh, new_prof = apply_af3_soft_msa(
        prep, msa_int, profile, np.array([0, 1], dtype=np.int32), aln_enc, prof_enc, n_real_msa=4
    )
    np.testing.assert_allclose(msa_oh[0, :2], aln_enc)
    np.testing.assert_allclose(msa_oh[1, :2], aln_enc)
    np.testing.assert_allclose(msa_oh[2:], np.eye(32, dtype=np.float32)[msa_int[2:]])
    expected_p0 = (prof_enc[0] + u_oh[1, 0] + u_oh[2, 0]) / 3.0
    expected_p1 = (prof_enc[1] + u_oh[1, 1] + u_oh[2, 1]) / 3.0
    assert (new_prof >= -1e-7).all()
    np.testing.assert_allclose(new_prof.sum(axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(new_prof[0], expected_p0, atol=1e-6)
    np.testing.assert_allclose(new_prof[1], expected_p1, atol=1e-6)


def test_inject_soft_sequence_query_entries_preserves_gap_row0_and_profile_range() -> None:
    import jax.numpy as jnp

    from mufold.soft import SoftChannels, inject_soft_sequence

    res = jnp.zeros((2, 32), jnp.float32).at[0, 0].set(1.0).at[1, 1].set(1.0)
    msa = jnp.zeros((2, 2, 32), jnp.float32).at[0, :, 31].set(1.0).at[1, 0, 0].set(1.0).at[1, 1, 1].set(1.0)
    prof = res.copy()
    soft = jnp.zeros((1, 32), jnp.float32).at[0, 2].set(0.6).at[0, 3].set(0.4)
    _, out_msa, out_prof = inject_soft_sequence(
        res,
        msa,
        prof,
        jnp.array([1]),
        SoftChannels(soft, soft, soft),
        query_entries=jnp.array([[False], [True]]),
        replace_profile=True,
    )
    assert out_msa is not None
    assert out_prof is not None
    np.testing.assert_array_equal(out_msa[0, 1], msa[0, 1])
    np.testing.assert_allclose(out_msa[1, 1], soft[0])
    np.testing.assert_allclose(out_prof[1], soft[0])


def test_rna_msa_auto_enabled_across_supported_ports() -> None:
    rna_a3m = ">q\nACGUACGU\n>h1\nACGAACGU\n>h2\nCCGUACGA\n"
    job = Assembly([RNA("ACGUACGU", ids="R", unpaired_msa=rna_a3m)], name="rna_msa")

    if exists(repo_path("protenix2", "conformers.npz")):
        from mufold.models.protenix2.data import features_for_job as px_features

        auto = px_features(job, rng=np.random.default_rng(0))
        off = px_features(job, use_rna_msa=False, rng=np.random.default_rng(0))
        assert auto.features["msa"].shape[0] > off.features["msa"].shape[0]

    if exists(repo_path("mol1", "conformers.npz")):
        from mufold.models.mol1.data import features_for_job as mol1_features

        auto = mol1_features(job, rng=np.random.default_rng(0))
        off = mol1_features(job, use_rna_msa=False, rng=np.random.default_rng(0))
        assert auto.features["msa"].shape[0] > off.features["msa"].shape[0]

    from mufold.models.opendde.data.ccd import get_component

    try:
        has_opendde = get_component("A") is not None
    except FileNotFoundError:
        has_opendde = False
    if has_opendde:
        from mufold.models.opendde.data import features_for_job as od_features

        auto = od_features(job, rng=np.random.default_rng(0))
        off = od_features(job, use_rna_msa=False, rng=np.random.default_rng(0))
        assert auto.features["msa"].shape[0] > off.features["msa"].shape[0]

    if exists(repo_path("promera", "ccd_ideal.npz")):
        from mufold.models.promera.data.features import features_for_job as pm_features

        auto = pm_features(job, rng=np.random.RandomState(0))
        off = pm_features(job, use_rna_msa=False, rng=np.random.RandomState(0))
        assert auto.features["msa"].shape[0] > off.features["msa"].shape[0]
