import jax.numpy as jnp
import numpy as np
import pytest

from mufold.models.nesso1.model.crop import (
    LIGAND,
    PROTEIN,
    affinity_pocket_mask,
    crop_index,
    crop_pairs,
    crop_tokens,
    merge_distogram,
    refine_crop_size,
    refine_pocket_mask,
    uncrop_pairs,
    uncrop_tokens,
)
from mufold.models.nesso1.tests._fixtures import load_fixture, needs
from mufold.tests._fixtures import highest_precision as highest_precision

SELECT_CASES = (
    "fits",
    "budget",
    "expand",
    "expand_full",
    "cluster_gap",
    "two_chains",
    "multi_token_residue",
    "multi_token_overshoot",
    "tie",
    "ligand_over_budget",
    "nothing_near",
)


def _assert_selects(
    d_exp: np.ndarray, feats: dict[str, np.ndarray], cutoff: float, max_tokens: int, keep: np.ndarray
) -> None:
    got = refine_pocket_mask(
        jnp.asarray(d_exp), {k: jnp.asarray(v) for k, v in feats.items()}, cutoff=cutoff, max_tokens=max_tokens
    )
    np.testing.assert_array_equal(np.asarray(got), keep)
    assert keep.sum() <= refine_crop_size(feats, max_tokens=max_tokens) <= len(keep)


@needs("affinity")
@pytest.mark.parametrize("case", SELECT_CASES)
def test_refine_selection_matches_the_reference(case: str) -> None:
    prefix = f"in.{case}."
    fixture = load_fixture("affinity", "affinity_refine_select")
    inp = {k.removeprefix(prefix): v for k, v in fixture.items() if k.startswith(prefix)}
    d_exp, cutoff, max_tokens = inp.pop("d_exp"), float(inp.pop("cutoff")), int(inp.pop("max_tokens"))
    _assert_selects(d_exp, inp, cutoff, max_tokens, fixture[f"out.{case}.keep"])


@needs("pipeline")
@pytest.mark.parametrize("case", range(12))
def test_random_refine_selection_matches_the_reference(case: int) -> None:
    fixture = load_fixture("pipeline", "pipeline_crop")
    inp = {k.removeprefix(f"in.{case}."): v for k, v in fixture.items() if k.startswith(f"in.{case}.")}
    protein, ligand = inp["protein_token_indices"], inp["ligand_token_indices"]
    n = len(protein) + len(ligand)
    feats = {k: np.zeros(n, np.int64) for k in ("asym_id", "residue_index")} | {"token_pad_mask": np.ones(n)}
    feats["mol_type"] = np.where(np.isin(np.arange(n), ligand), LIGAND, PROTEIN)
    feats["asym_id"][protein], feats["residue_index"][protein] = inp["protein_asym_ids"], inp["protein_res_idxs"]
    d_exp = np.zeros((n, n), np.float32)
    d_exp[protein] = inp["dists_to_ligand"][:, None]
    start, end = fixture["out.offsets"][case : case + 2]
    keep = np.isin(np.arange(n), fixture["out.kept"][start:end])
    _assert_selects(d_exp, feats, float(inp["threshold_distance"]), int(inp["max_tokens"]), keep)


@needs("affinity")
@pytest.mark.parametrize("case", ["with_ligand", "no_ligand"])
def test_affinity_pocket_mask_matches_the_reference(case: str) -> None:
    fixture = load_fixture("affinity", "affinity_pocket")
    feats = {k: jnp.asarray(fixture[f"in.{case}.{k}"]) for k in ("mol_type", "token_pad_mask")}
    got = affinity_pocket_mask(jnp.asarray(fixture[f"in.{case}.z_exp"]), feats, cutoff=15.0)
    np.testing.assert_array_equal(np.asarray(got), fixture[f"out.{case}.pocket"])


def test_gathered_and_masked_crops_write_back_only_kept_tokens() -> None:
    kept, n = [0, 2, 3], 5
    keep = jnp.zeros(n, bool).at[jnp.asarray(kept)].set(True)
    index = crop_index(keep, 4)
    np.testing.assert_array_equal(index, [*kept, n])

    x = jnp.arange(1.0, n + 1)
    np.testing.assert_array_equal(crop_tokens(x, index), [1, 3, 4, 0])
    np.testing.assert_array_equal(uncrop_tokens(crop_tokens(x, index), index, n), [1, 0, 3, 4, 0])

    full, refined = jnp.zeros((n, n, 2)), jnp.arange(1.0, 2 * n * n + 1).reshape(n, n, 2)
    expected = np.zeros((n, n, 2))
    expected[np.ix_(kept, kept)] = np.asarray(refined)[np.ix_(kept, kept)]
    np.testing.assert_array_equal(merge_distogram(full, refined, keep), expected)
    np.testing.assert_array_equal(uncrop_pairs(full, crop_pairs(refined, index), index), expected)
