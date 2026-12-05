from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mufold import Job, Ligand, Protein
from mufold.models.esmfold2 import inference as predict_module
from mufold.models.esmfold2.data import features_for_job, pad_features
from mufold.models.esmfold2.inference import FoldOptions, PadTo, SamplerConfig, precompile, predict
from mufold.models.esmfold2.model.common import TrunkDraws
from mufold.models.esmfold2.model.heads import intra_token_index
from mufold.models.esmfold2.model.sampler import draw_sampler_noise
from mufold.models.esmfold2.tests._fixtures import CCD_STORE, needs_ccd_store, random_lm_states, tiny_model

pytestmark = needs_ccd_store

MODEL_KEYS = [
    "token_index",
    "residue_index",
    "asym_id",
    "sym_id",
    "entity_id",
    "res_type",
    "token_bonds",
    "token_attention_mask",
    "ref_pos",
    "ref_element",
    "ref_charge",
    "ref_atom_name_chars",
    "ref_space_uid",
    "atom_attention_mask",
    "atom_to_token",
    "distogram_atom_idx",
    "msa",
    "has_deletion",
    "deletion_value",
    "msa_attention_mask",
    "deletion_mean",
]


@pytest.fixture(scope="module")
def small():
    return features_for_job(Job("small", [Protein("MKTAYIAKQR"), Ligand("ATP")]), ccd=CCD_STORE)


@pytest.fixture(scope="module")
def large():
    return features_for_job(
        Job("large", [Protein("MKTAYIAKQRQISF"), Protein("GSHMKTAYIAK"), Ligand("ATP")]), ccd=CCD_STORE
    )


def awake(model):
    counter = iter(range(10_000))

    def wake(x):
        if eqx.is_inexact_array(x) and x.size > 1 and not bool(jnp.any(x != 0)):
            return 0.05 * jax.random.normal(jax.random.key(100 + next(counter)), x.shape, x.dtype)
        return x

    return jax.tree.map(wake, model)


def run_stages(model, features, lm, *, real_tokens, real_atoms, rows):
    f = {k: jnp.asarray(v) for k, v in features.items() if k in MODEL_KEYS}
    n, a = f["token_index"].shape[0], f["ref_pos"].shape[0]
    inputs = model.embed_inputs(f)
    width = inputs.z_init.shape[-1]
    start = jax.random.normal(jax.random.key(7), (real_tokens, real_tokens, width))
    parcae = jax.random.normal(jax.random.key(8), (n, n, width)).at[:real_tokens, :real_tokens].set(start)
    draws = TrunkDraws(
        parcae_init=parcae if hasattr(model, "draw_parcae_init") else None,
        msa_row_indices=jnp.tile(jnp.arange(rows), (3, 1)),
    )
    z = model.trunk(f, inputs, lm, draws, num_loops=2, lm_dropout=0.0, kernel="xla")
    schedule = model.structure_head.schedule(4)
    real = draw_sampler_noise(jax.random.key(3), schedule.num_steps, real_atoms, 1)
    noise = real._replace(
        init_noise=jnp.pad(real.init_noise, ((0, 0), (0, a - real_atoms), (0, 0))),
        noise=jnp.pad(real.noise, ((0, 0), (0, 0), (0, a - real_atoms), (0, 0))),
    )
    coords = model.sample_structures(f, inputs, z, schedule, noise)
    intra = jnp.asarray(intra_token_index(np.asarray(f["atom_to_token"])))
    scores = model.score(f, inputs, z, coords, intra, kernel="xla")
    return {"z": z, "distogram": model.distogram(z), "coords": coords, **scores}


def deviation(got: dict, want: dict) -> dict[str, float]:
    out = {}
    for name, w in want.items():
        w, g = np.asarray(w), np.asarray(got[name])[tuple(slice(0, n) for n in np.asarray(w).shape)]
        out[name] = float(np.max(np.abs(g - w)) / max(float(np.max(np.abs(w))), 1e-6))
    return out


def junk(features, tokens, atoms, rows):
    padded = pad_features(features, tokens=tokens, atoms=atoms, msa_rows=rows)
    rng = np.random.default_rng(0)
    n, a = len(features["token_index"]), len(features["ref_pos"])
    for name, value in padded.items():
        if name in ("token_bonds", "token_attention_mask", "atom_attention_mask", "msa_attention_mask"):
            continue
        outside = np.ones(value.shape, bool)
        if name in ("msa", "has_deletion", "deletion_value"):
            outside[: features[name].shape[0], :n] = False
        elif value.shape[0] == tokens:
            outside[:n] = False
        else:
            outside[:a] = False
        noise = rng.integers(1, 4, value.shape) if value.dtype.kind in "iu" else rng.normal(size=value.shape)
        if name in ("atom_to_token", "distogram_atom_idx"):
            continue
        padded[name] = np.where(outside, noise.astype(value.dtype), value)
    return padded


@pytest.mark.parametrize("kind", ["experimental", "release"])
@pytest.mark.parametrize("fill", ["zeros", "junk"])
def test_padding_changes_nothing_the_model_returns_for_the_real_tokens_and_atoms(kind, fill, small):
    model = awake(tiny_model(kind))
    n, a, rows = small.n_token, small.n_allocated_atom, small.features["msa"].shape[0]
    lm = random_lm_states(n)
    want = run_stages(model, small.features, lm, real_tokens=n, real_atoms=a, rows=rows)
    tokens, atoms, depth = n + 9, a + 96, rows + 4
    padded = (
        pad_features(small.features, tokens=tokens, atoms=atoms, msa_rows=depth)
        if fill == "zeros"
        else junk(small.features, tokens, atoms, depth)
    )
    got = run_stages(
        model,
        padded,
        jnp.zeros((tokens, *lm.shape[1:])).at[:n].set(lm),
        real_tokens=n,
        real_atoms=a,
        rows=rows,
    )
    worst = deviation(got, want)
    assert max(worst.values()) < 1e-4, worst
    assert min(float(np.std(np.asarray(v))) for v in want.values()) > 0


def test_pad_features_grows_every_axis_with_masked_zeros(small):
    f = small.features
    n, a, rows = small.n_token, small.n_allocated_atom, f["msa"].shape[0]
    padded = pad_features(f, tokens=n + 3, atoms=a + 32, msa_rows=rows + 2)
    assert padded["token_index"].shape == (n + 3,)
    assert padded["token_bonds"].shape == (n + 3, n + 3, 1)
    assert padded["ref_pos"].shape == (a + 32, 3)
    assert padded["msa"].shape == (rows + 2, n + 3)
    assert padded["deletion_mean"].shape == (n + 3,)
    for name, value in f.items():
        assert padded[name].dtype == value.dtype
        np.testing.assert_array_equal(padded[name][tuple(slice(0, s) for s in value.shape)], value)
    assert not padded["token_attention_mask"][n:].any()
    assert not padded["atom_attention_mask"][a:].any()
    assert not padded["msa_attention_mask"][rows:].any()
    assert not padded["msa_attention_mask"][:, n:].any()
    assert padded["token_attention_mask"][:n].all()


def test_pad_features_refuses_to_shrink_or_to_guess(small):
    n, a = small.n_token, small.n_allocated_atom
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(small.features, tokens=n - 1, atoms=a)
    with pytest.raises(ValueError, match="cannot pad"):
        pad_features(small.features, tokens=n, atoms=a - 32)
    with pytest.raises(ValueError, match="classify it"):
        pad_features(small.features | {"new_feature": np.zeros(n)}, tokens=n, atoms=a)


def quick(**changes: Any) -> FoldOptions:
    return {"sampler": SamplerConfig(num_steps=3, num_samples=1), "recycling_steps": 1, **changes}


@pytest.mark.parametrize("kind", ["experimental", "release"])
def test_predict_pads_and_returns_the_jobs_own_shapes(kind, small):
    model = tiny_model(kind)
    n, a = small.n_token, small.n_allocated_atom
    sampler = SamplerConfig(num_steps=3, num_samples=2)
    lm = random_lm_states(n)
    plain = predict(model, small, key=jax.random.key(1), **quick(sampler=sampler, lm_hidden_states=lm))
    padded = predict(
        model,
        small,
        key=jax.random.key(1),
        **quick(sampler=sampler, lm_hidden_states=lm, pad_to=PadTo(n + 7, a + 64, 1)),
    )
    assert padded.coords.shape == plain.coords.shape == (2, a, 3)
    assert padded.distogram.shape == plain.distogram.shape
    for name in ("plddt", "pae", "plddt_per_atom", "pde", "resolved"):
        got, want = getattr(padded.confidence, name), getattr(plain.confidence, name)
        assert (got is None) == (want is None)
        if got is not None:
            assert got.shape == want.shape, name
    assert np.isfinite(np.asarray(padded.coords)).all()
    assert len(padded.summaries) == 2
    assert np.isfinite([s.plddt for s in padded.summaries]).all()
    assert padded.plddt().shape == (2, a)


def test_jobs_of_different_sizes_share_the_compiled_stages(small, large):
    model = tiny_model("experimental")
    pad = PadTo.fit([small, large])
    precompile(
        eqx.filter_eval_shape(lambda: model),
        small,
        **quick(pad_to=pad, lm_hidden_states=random_lm_states(small.n_token)),
    )
    before = len(predict_module.compilation_cache)
    for job in (small, large):
        options = quick(pad_to=pad, lm_hidden_states=random_lm_states(job.n_token))
        result = predict(model, job, key=jax.random.key(1), **options)
        assert result.coords.shape == (1, job.n_allocated_atom, 3)
        assert result.distogram.shape[0] == job.n_token
    assert len(predict_module.compilation_cache) == before


def test_the_esmc_input_is_padded_with_the_tokens(small):
    model = tiny_model("experimental", esmc=True)
    pad = PadTo(small.n_token + 5, small.n_allocated_atom + 32, 1, lm_length=128)
    result = predict(model, small, key=jax.random.key(1), **quick(pad_to=pad))
    assert result.coords.shape == (1, small.n_allocated_atom, 3)
    assert np.isfinite(np.asarray(result.coords)).all()
    too_short = PadTo(small.n_token, small.n_allocated_atom, 1, lm_length=8)
    with pytest.raises(ValueError, match="cannot pad"):
        predict(model, small, key=jax.random.key(1), **quick(pad_to=too_short))


def test_what_does_not_fit_is_refused_and_padded_deep_msa_subsamples_real_rows(small):
    model = tiny_model("experimental")
    lm = random_lm_states(small.n_token)
    too_few_tokens = PadTo(small.n_token - 1, small.n_allocated_atom)
    with pytest.raises(ValueError, match="cannot pad"):
        predict(model, small, key=jax.random.key(1), **quick(pad_to=too_few_tokens, lm_hidden_states=lm))
    with pytest.raises(ValueError, match="multiple of 32"):
        predict(model, small, key=jax.random.key(1), **quick(pad_to=PadTo(small.n_token, 100), lm_hidden_states=lm))
    padded_deep = PadTo(small.n_token, small.n_allocated_atom, msa_rows=32)
    result = predict(model, small, key=jax.random.key(1), **quick(pad_to=padded_deep, lm_hidden_states=lm))
    assert result.coords.shape == (1, small.n_allocated_atom, 3)
    assert np.isfinite(np.asarray(result.coords)).all()
