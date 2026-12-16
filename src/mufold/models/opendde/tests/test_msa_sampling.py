import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Assembly, Protein
from mufold.models.opendde.config import ModelConfig, StageConfig, opendde_v1, opendde_v2
from mufold.models.opendde.data.ccd import get_component
from mufold.models.opendde.data.constants import GAP_RESTYPE
from mufold.models.opendde.data.pipeline import features_for_job
from mufold.models.opendde.inference import predict
from mufold.models.opendde.model.opendde import OpenDDE, subsample_msa
from mufold.nn.alphafold3.sampler import SamplerConfig


def _store_available() -> bool:
    try:
        return get_component("ALA") is not None
    except FileNotFoundError:
        return False


def test_subsample_msa_pins_query_at_row_zero_valid_first():
    # Row 0 is the query; rows 1..3 have non-gap tokens, rows 4..7 are all-gap.
    rows = jnp.full((8, 4), GAP_RESTYPE, jnp.int8).at[:4].set(jnp.arange(4, dtype=jnp.int8)[:, None])
    msa = {
        "msa": rows,
        "has_deletion": jnp.zeros((8, 4, 1), jnp.float32),
        "deletion_value": jnp.zeros((8, 4, 1), jnp.float32),
    }

    # With all-ones mask (the unpadded OpenDDE default), query stays at row 0 and non-gap hits fill 1..depth-1.
    all_ones = jnp.ones((8, 4), jnp.float32)
    for seed in range(5):
        sub, sub_mask = subsample_msa(msa, all_ones, jax.random.key(seed), depth=4)
        assert sub["msa"].shape == (4, 4)
        assert sub_mask is not None
        assert sub_mask.shape == (4, 4)
        assert int(sub["msa"][0, 0]) == 0
        assert set(np.asarray(sub["msa"][:, 0]).tolist()) == {0, 1, 2, 3}

    # Depth 1 keeps only the query row.
    only_q, _ = subsample_msa(msa, all_ones, jax.random.key(0), depth=1)
    assert only_q["msa"].shape == (1, 4)
    assert int(only_q["msa"][0, 0]) == 0

    # Asking for 6 rows pins query at 0, takes all 3 remaining valid rows, then 2 all-gap rows.
    sub6, _ = subsample_msa(msa, all_ones, jax.random.key(1), depth=6)
    first_col = np.asarray(sub6["msa"][:, 0]).tolist()
    assert first_col[0] == 0
    assert set(first_col[:4]) == {0, 1, 2, 3}
    assert first_col[4:] == [GAP_RESTYPE, GAP_RESTYPE]

    # With padded msa_mask (rows 0..2 valid, rows 3..7 zero-masked), mask takes precedence.
    pad_mask = jnp.zeros((8, 4), jnp.float32).at[:3].set(1.0)
    sub_pad, sub_pad_mask = subsample_msa(msa, pad_mask, jax.random.key(2), depth=3)
    assert int(sub_pad["msa"][0, 0]) == 0
    assert set(np.asarray(sub_pad["msa"][:, 0]).tolist()) == {0, 1, 2}
    assert sub_pad_mask is not None
    assert bool(jnp.all(sub_pad_mask == 1.0))

    # One-hot [S, N, 32] input works identically.
    msa_oh = {**msa, "msa": jax.nn.one_hot(rows, 32)}
    sub_oh, _ = subsample_msa(msa_oh, None, jax.random.key(3), depth=4)
    oh_col = np.asarray(jnp.argmax(sub_oh["msa"][:, 0], axis=-1)).tolist()
    assert oh_col[0] == 0
    assert set(oh_col) == {0, 1, 2, 3}

    # When n_msa <= depth, returns unchanged without permuting.
    same, same_mask = subsample_msa(msa, all_ones, jax.random.key(4), depth=8)
    assert same is msa
    assert same_mask is all_ones


@pytest.mark.skipif(not _store_available(), reason="no converted conformer store")
@pytest.mark.parametrize("constraint_embedder", [False, True])
def test_predict_subsamples_msa_for_v1_and_v2(constraint_embedder: bool):
    assert opendde_v1().msa_depth == 1280
    assert opendde_v2().msa_depth == 1280

    config = ModelConfig(
        c_s=32,
        c_z=32,
        c_s_inputs=73,
        c_atom=8,
        c_atompair=4,
        c_token=8,
        n_blocks=1,
        n_heads=4,
        c_m=8,
        msa_n_blocks=1,
        msa_depth=3,
        template_c=32,
        template_n_blocks=1,
        refiner_n_blocks=1,
        confidence_n_blocks=1,
        diffusion_c_token=32,
        c_z_pair_diffusion=8,
        constraint_embedder=constraint_embedder,
        atom_encoder=StageConfig(1, 2),
        atom_decoder=StageConfig(1, 2),
        diffusion_transformer=StageConfig(1, 4),
    )
    shape = eqx.filter_eval_shape(OpenDDE, config, key=jax.random.key(0))
    rng = np.random.default_rng(7)
    model = jax.tree.map(
        lambda x: jnp.asarray(rng.normal(0, 0.1, x.shape), x.dtype) if isinstance(x, jax.ShapeDtypeStruct) else x,
        shape,
    )
    a3m = "".join(
        f">s{i}\n{seq}\n"
        for i, seq in enumerate(
            ("ACDEF", "ACDEG", "ACDEH", "ACDEI", "ACDEK", "ACDEL", "ACDEM", "ACDEN", "ACDEP", "ACDEQ")
        )
    )
    job = features_for_job(
        Assembly((Protein("ACDEF", unpaired_msa=a3m),), name="msa_sub"), rng=np.random.default_rng(0)
    )
    assert job.features["msa"].shape[0] == 11

    def run(key: int, msa_sampling: bool):
        return predict(
            model,
            job,
            key=key,
            sampler=SamplerConfig(num_steps=2, num_samples=1),
            recycling_steps=1,
            precision="fp32",
            kernel="xla",
            msa_sampling=msa_sampling,
            msa_depth=3,
        )

    sub_a = run(0, True)
    sub_b = run(1, True)
    full_a = run(0, False)
    full_b = run(1, False)

    # Disabling msa_sampling keeps the trunk distogram deterministic across keys.
    np.testing.assert_allclose(np.asarray(full_a.distogram_logits), np.asarray(full_b.distogram_logits), atol=1e-6)
    # Enabling msa_sampling draws different 3-row subsets per key and differs from the full 10-row MSA.
    assert np.abs(np.asarray(sub_a.distogram_logits) - np.asarray(sub_b.distogram_logits)).max() > 1e-5
    assert np.abs(np.asarray(sub_a.distogram_logits) - np.asarray(full_a.distogram_logits)).max() > 1e-5
