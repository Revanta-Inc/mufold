import numpy as np
import pytest
from biotite.structure import AtomArray

from mufold.api import sample_scores
from mufold.prediction import make_sample

# Below 27 scored residues, d0 is that of 27.
D0 = 1.24 * 12 ** (1 / 3) - 1.8


def _tm(*pae: float, d0: float = D0) -> float:
    return float(np.mean([1 / (1 + (p / d0) ** 2) for p in pae]))


def _sample(chains: list[str], res_ids: list[int], mol_types: list[str], pae: np.ndarray | None = None, **kwargs):
    n = len(chains)
    atoms = AtomArray(n)
    atoms.chain_id = np.array(chains)
    atoms.res_id = np.array(res_ids)
    atoms.res_name = np.array(["ATP" if kind == "ligand" else "ALA" for kind in mol_types])
    atoms.atom_name = np.array([f"X{i}" for i in range(n)])
    atoms.element = np.array(["C"] * n)
    return make_sample(
        index=0,
        atoms=atoms,
        coords=np.zeros((n, 3), np.float32),
        atom_token=np.arange(n),
        token_mol_type=mol_types,
        pae=pae,
        **kwargs,
    )


def test_ipsae_is_directed_over_one_token_per_polymer_residue():
    # Tokens: A1, A2 | B1, B2, B2 again (a residue tokenized per atom) | ligand C.
    pae = np.full((6, 6), 30.0, np.float32)
    pae[0, 2:5] = [2.0, 20.0, 0.1]  # A1 scores B1 only; B2's second token must not count.
    pae[1, 2:5] = [4.0, 6.0, 0.1]
    pae[2, 0:2] = [1.0, 30.0]
    pae[3, 0:2] = [3.0, 3.0]
    pae[4, 0:2] = [0.1, 0.1]  # B2's second token must not align either.
    pae[0:2, 5] = pae[5, 0:2] = 0.1
    sample = _sample(
        ["A", "A", "B", "B", "B", "C"],
        [1, 2, 1, 2, 2, 1],
        ["protein"] * 5 + ["ligand"],
        pae,
    )

    a_to_b = max(_tm(2.0), _tm(4.0, 6.0))
    b_to_a = max(_tm(1.0), _tm(3.0, 3.0))
    assert sample.chain_pair_ipsae == {"A": {"B": pytest.approx(a_to_b)}, "B": {"A": pytest.approx(b_to_a)}}
    assert a_to_b < b_to_a
    # The ligand chain takes no part, so the two protein chains still give min ipSAE.
    assert sample.min_ipsae == pytest.approx(a_to_b)


def test_min_ipsae_needs_exactly_two_polymer_chains_and_nucleic_acids_raise_d0():
    pae = np.full((3, 3), 2.0, np.float32)
    three = _sample(["A", "B", "C"], [1, 1, 1], ["protein"] * 3, pae)
    assert sorted((a, b) for a, row in three.chain_pair_ipsae.items() for b in row) == [
        ("A", "B"),
        ("A", "C"),
        ("B", "A"),
        ("B", "C"),
        ("C", "A"),
        ("C", "B"),
    ]
    assert three.min_ipsae is None
    assert _sample(["A"], [1], ["protein"], np.zeros((1, 1), np.float32)).min_ipsae is None
    assert _sample(["A", "B"], [1, 1], ["protein"] * 2).chain_pair_ipsae is None

    rna = _sample(["A", "B"], [1, 1], ["protein", "rna"], np.full((2, 2), 2.0, np.float32))
    assert rna.min_ipsae == pytest.approx(0.5)  # d0 = 2 Å with a nucleic acid.


def test_chain_tables_are_keyed_by_chain_id_or_by_the_model_chain_numbers():
    chains, res_ids, kinds = ["A", "A", "B", "C"], [1, 2, 1, 1], ["protein"] * 3 + ["ligand"]
    by_index = _sample(
        chains,
        res_ids,
        kinds,
        token_chain_index=np.array([0, 0, 1, 2]),
        chain_ptm=np.array([0.9, 0.8, 0.7]),
        chain_pair_iptm=np.array([[0.0, 0.6, 0.5], [0.55, 0.0, np.nan], [0.4, 0.3, 0.0]]),
    )
    assert by_index.chain_ptm == {"A": pytest.approx(0.9), "B": pytest.approx(0.8), "C": pytest.approx(0.7)}
    assert by_index.chain_pair_iptm == {
        "A": {"B": pytest.approx(0.6), "C": pytest.approx(0.5)},
        "B": {"A": pytest.approx(0.55)},
        "C": {"A": pytest.approx(0.4), "B": pytest.approx(0.3)},
    }
    by_number = _sample(
        chains,
        res_ids,
        kinds,
        token_chain_index=np.array([7, 7, 3, 5]),
        chain_ptm={7: 0.9, 3: 0.8},
        chain_pair_iptm={7: {3: 0.6}},
    )
    assert by_number.chain_ptm == {"A": pytest.approx(0.9), "B": pytest.approx(0.8)}
    assert by_number.chain_pair_iptm == {"A": {"B": pytest.approx(0.6)}, "B": {}, "C": {}}
    by_id = _sample(chains, res_ids, kinds, chain_ptm={"A": 0.9, "Z": 0.1})
    assert by_id.chain_ptm == {"A": pytest.approx(0.9)}

    with pytest.raises(ValueError, match="covers the chains"):
        _sample(chains, res_ids, kinds, token_chain_index=np.array([0, 0, 0, 1]), chain_ptm=[0.9, 0.8])
    with pytest.raises(ValueError, match="chain numbers for 4 tokens"):
        _sample(chains, res_ids, kinds, token_chain_index=np.array([0, 1]), chain_ptm=[0.9, 0.8])


def test_sample_scores_group_chains_and_directed_chain_pairs():
    pae = np.array([[0.3, 2.0, 5.0], [4.0, 0.3, 6.0], [7.0, 8.0, 0.2]], np.float32)
    sample = _sample(
        ["A", "B", "C"],
        [1, 1, 1],
        ["protein", "protein", "ligand"],
        pae,
        plddt_token=np.array([0.8, 0.9, 0.7], np.float32),
        ptm=0.8,
        iptm=0.7,
        ranking_score=-99.3,
        chain_ptm={"A": 0.9, "B": 1.2},
        chain_pair_iptm={"A": {"B": 0.6, "C": 0.5}, "B": {"A": 0.55}},
    )
    scores = sample_scores(sample)
    assert scores == {
        "mean_plddt": pytest.approx(80.0),
        "ptm": pytest.approx(0.8),
        "iptm": pytest.approx(0.7),
        "chain_plddt": {"A": pytest.approx(80.0), "B": pytest.approx(90.0), "C": pytest.approx(70.0)},
        "chain_pair_min_pae": {
            "A": {"A": pytest.approx(0.3), "B": 2.0, "C": 5.0},
            "B": {"A": 4.0, "B": pytest.approx(0.3), "C": 6.0},
            "C": {"A": 7.0, "B": 8.0, "C": pytest.approx(0.2)},
        },
    }
    assert sample_scores(sample, include_local=True) == {
        **scores,
        "ranking_score": pytest.approx(-99.3),
        "min_ipsae": pytest.approx(_tm(4.0)),
        "chains": {"A": {"ptm": pytest.approx(0.9)}, "B": {"ptm": 1.0}},
        "chain_pairs": {
            "A": {
                "B": {"ipsae": pytest.approx(_tm(2.0)), "iptm": pytest.approx(0.6)},
                "C": {"iptm": pytest.approx(0.5)},
            },
            "B": {"A": {"ipsae": pytest.approx(_tm(4.0)), "iptm": pytest.approx(0.55)}},
        },
    }
    assert sample_scores(_sample(["A"], [1], ["protein"])) == {}
