import jax
import jax.numpy as jnp
import numpy as np
import pytest
from highpairformer import jax as hpf_jax
from tensorferry import exists, join

from mufold import Assembly, Protein
from mufold.models.boltz2.config import InferenceConfig
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.features import ATOMS_PER_WINDOW, features_for_job, pad_features
from mufold.models.boltz2.data.mols import default_store_path
from mufold.models.boltz2.inference import PadTo, _device_feats, load_model, predict
from mufold.models.boltz2.metrics import confidence_features
from mufold.models.boltz2.model.encoders import token_atom_features
from mufold.models.boltz2.sampler import sample
from mufold.weights import repo_path

WEIGHTS = repo_path("boltz2")

needs_store = pytest.mark.skipif(
    not exists(default_store_path()),
    reason="no converted molecule store (python -m mufold.models.boltz2.data.mols ~/.boltz/mols ...)",
)
needs_weights = pytest.mark.skipif(
    not exists(join(WEIGHTS, "boltz2_conf.safetensors.index.json")),
    reason=f"no converted weights in {WEIGHTS} (python -m mufold.models.boltz2.convert ...)",
)
pytestmark = needs_store

JOB = Assembly(
    [
        Protein("MKTAYIAKQRQISFVK", ids=("A",)),
        Protein("AEKLAQEAIRLVKE", ids=("B",)),
    ],
    name="pad",
)


@pytest.fixture(scope="module")
def base() -> dict:
    return features_for_job(JOB).features


@pytest.fixture(scope="module")
def model():
    # Padding changes reduction shapes, so only fp32 rounds alike (MLX defaults to bf16).
    return load_model(WEIGHTS, precision="fp32").result()


def _sizes(feats: dict) -> tuple[int, int]:
    return len(np.asarray(feats["token_pad_mask"])), len(np.asarray(feats["atom_pad_mask"]))


def _prepare(feats: dict, *, width: int | None = None, chains: int | None = None) -> dict:
    merged = feats | confidence_features(feats, num_chains=chains) | token_atom_features(feats, width=width)
    return _device_feats(merged)


def test_pad_features_keeps_the_real_entries(base: dict) -> None:
    n_tok, n_atom = _sizes(base)
    padded = pad_features(base, max_tokens=n_tok + 37, max_atoms=n_atom + 128)
    for key, value in base.items():
        before = np.asarray(value)
        after = np.asarray(padded[key])
        real = after[tuple(slice(0, s) for s in before.shape)]
        assert np.array_equal(before, real), key
        assert after.dtype == before.dtype, key


def test_pad_features_zeroes_the_pad_masks(base: dict) -> None:
    n_tok, n_atom = _sizes(base)
    padded = pad_features(base, max_tokens=n_tok + 37, max_atoms=n_atom + 128)
    assert _sizes(padded) == (n_tok + 37, n_atom + 128)
    assert np.all(np.asarray(padded["token_pad_mask"])[:n_tok] == 1)
    assert np.all(np.asarray(padded["token_pad_mask"])[n_tok:] == 0)
    # Only the mask distinguishes real atoms from reference window padding.
    assert np.array_equal(np.asarray(padded["atom_pad_mask"])[:n_atom], np.asarray(base["atom_pad_mask"]))
    assert np.all(np.asarray(padded["atom_pad_mask"])[n_atom:] == 0)


def test_pad_features_pads_with_zero_except_the_msa(base: dict) -> None:
    n_tok, n_atom = _sizes(base)
    padded = pad_features(base, max_tokens=n_tok + 37, max_atoms=n_atom + 128)
    assert np.all(np.asarray(padded["msa"])[:, n_tok:] == const.token_ids["-"])
    assert np.all(np.asarray(padded["msa_mask"])[:, n_tok:] == 0)
    for key in ("asym_id", "res_type", "token_bonds", "profile", "frames_idx"):
        after = np.asarray(padded[key])
        axis = next(a for a, s in enumerate(after.shape) if s in (n_tok + 37,))
        assert np.all(np.take(after, range(n_tok, n_tok + 37), axis=axis) == 0), key
    for key in ("ref_pos", "ref_element", "atom_to_token", "ref_space_uid"):
        after = np.asarray(padded[key])
        assert np.all(after[n_atom:] == 0), key


def test_pad_features_rejects_a_bad_target(base: dict) -> None:
    n_tok, n_atom = _sizes(base)
    with pytest.raises(ValueError, match="does not fit"):
        pad_features(base, max_tokens=n_tok - 1, max_atoms=n_atom)
    with pytest.raises(ValueError, match=f"multiple of {ATOMS_PER_WINDOW}"):
        pad_features(base, max_tokens=n_tok, max_atoms=n_atom + 1)


def test_pad_features_is_a_no_op_without_a_target(base: dict) -> None:
    same = pad_features(base)
    assert set(same) == set(base)
    assert all(np.array_equal(np.asarray(same[k]), np.asarray(v)) for k, v in base.items())


def test_fit_covers_every_job() -> None:
    small = Assembly([Protein("MKTAYIAKQR", ids=("A",))], name="small")
    pad = PadTo.fit([small, JOB], featurize=features_for_job)
    assert pad.atoms % ATOMS_PER_WINDOW == 0
    assert pad.chains == 2
    for job in (small, JOB):
        feats = features_for_job(job, max_tokens=pad.tokens, max_atoms=pad.atoms).features
        assert _sizes(feats) == (pad.tokens, pad.atoms)
    assert pad.tokens == features_for_job(JOB).n_token


def test_token_atom_width_is_pinnable(base: dict) -> None:
    natural = token_atom_features(base)["token_atom_index"].shape[1]
    wider = token_atom_features(base, width=natural + 5)
    assert wider["token_atom_index"].shape[1] == natural + 5
    assert np.all(wider["token_atom_mask"][:, natural:] == 0)
    assert np.array_equal(wider["token_atom_mask"][:, :natural], token_atom_features(base)["token_atom_mask"])
    with pytest.raises(ValueError, match="below the largest"):
        token_atom_features(base, width=natural - 1)


def test_device_feats_abstract_matches_concrete_and_compacts_maps(base: dict) -> None:
    n_tok, n_atom = _sizes(base)
    padded = pad_features(base, max_tokens=n_tok + 16, max_atoms=n_atom + 64)
    merged = padded | confidence_features(padded, num_chains=2) | token_atom_features(padded, width=14)
    concrete = _device_feats(merged)
    abstract = _device_feats(merged, abstract=True)
    assert set(abstract) == set(concrete)
    for k in concrete:
        assert (abstract[k].shape, abstract[k].dtype) == (concrete[k].shape, concrete[k].dtype), k
    assert concrete["atom_to_token"].ndim == 1
    assert concrete["token_to_rep_atom"].ndim == 1
    assert concrete["msa"].dtype == jnp.int8
    assert concrete["msa_mask"].dtype == jnp.uint8


@needs_weights
@pytest.mark.parametrize(("grow_tokens", "grow_atoms"), [(10, 64), (250, 1024)])
def test_trunk_and_confidence_ignore_padding(base: dict, model, grow_tokens: int, grow_atoms: int) -> None:
    n_tok, n_atom = _sizes(base)
    coords = np.asarray(np.random.default_rng(0).normal(size=(1, n_atom, 3)), np.float32) * 10.0

    @hpf_jax.filter_jit
    def run(m, feats, x):
        trunk = m.trunk(feats, recycling_steps=0, templates=False, kernel="auto")
        return trunk, m.confidence(feats, trunk, x, kernel="auto")

    width = token_atom_features(base)["token_atom_index"].shape[1]
    trunk, conf = run(model, _prepare(base, width=width, chains=2), jnp.asarray(coords))
    padded_feats = pad_features(base, max_tokens=n_tok + grow_tokens, max_atoms=n_atom + grow_atoms)
    padded_coords = np.concatenate([coords, np.zeros((1, grow_atoms, 3), np.float32)], axis=1)
    trunk_p, conf_p = run(model, _prepare(padded_feats, width=width, chains=2), jnp.asarray(padded_coords))

    trunk, conf, trunk_p, conf_p = jax.device_get((trunk, conf, trunk_p, conf_p))
    assert np.abs(np.asarray(trunk.s) - np.asarray(trunk_p.s)[:n_tok]).max() < 5e-3
    assert np.abs(np.asarray(trunk.z) - np.asarray(trunk_p.z)[:n_tok, :n_tok]).max() < 5e-3
    assert set(conf) == set(conf_p)
    for key, value in conf.items():
        want = np.asarray(value, np.float64)
        got = np.asarray(conf_p[key], np.float64)[tuple(slice(0, s) for s in want.shape)]
        assert np.abs(want - got).max() < 1e-4, key


@needs_weights
def test_masked_centering_is_padding_invariant(base: dict, model) -> None:
    n_tok, n_atom = _sizes(base)
    grow, steps = 64, 12
    cfg = InferenceConfig().diffusion
    key = jax.random.key(7)

    def rollout(feats: dict, *, masked: bool) -> np.ndarray:
        @hpf_jax.filter_jit
        def run(m, f, k):
            trunk = m.trunk(f, recycling_steps=0, templates=False, kernel="auto")
            ctx = m.score_context(f, trunk)
            return sample(m.structure_module, ctx, cfg, num_samples=1, num_steps=steps, key=k, masked_centering=masked)

        return np.asarray(jax.device_get(run(model, _prepare(feats), key)))[:, :n_atom]

    padded = pad_features(base, max_tokens=n_tok, max_atoms=n_atom + grow)
    assert np.abs(rollout(base, masked=True) - rollout(padded, masked=True)).max() < 1e-2
    assert np.abs(rollout(base, masked=False) - rollout(padded, masked=False)).max() > 1e-1


@needs_weights
def test_predict_is_padding_invariant(model) -> None:
    cfg = InferenceConfig(recycling_steps=0, sampling_steps=8)
    key = jax.random.key(3)
    small = predict(model, JOB, key=key, cfg=cfg, precision="fp32", pad_to=PadTo(50, 512, chains=2, token_atoms=14))
    large = predict(model, JOB, key=key, cfg=cfg, precision="fp32", pad_to=PadTo(180, 1280, chains=2, token_atoms=14))

    assert small.coords.shape == large.coords.shape
    assert np.abs(small.coords - large.coords).max() < 1e-2
    for field in ("plddt_token", "pae", "pde", "ptm", "iptm", "ranking_score", "chain_pair_iptm"):
        a, b = getattr(small.confidence, field), getattr(large.confidence, field)
        assert a.shape == b.shape, field
        assert np.abs(a.astype(np.float64) - b.astype(np.float64)).max() < 1e-4, field
    for key_name, value in small.confidence.extra.items():
        other = large.confidence.extra[key_name]
        assert value.shape == other.shape, key_name
        assert np.abs(value.astype(np.float64) - other.astype(np.float64)).max() < 1e-4, key_name
