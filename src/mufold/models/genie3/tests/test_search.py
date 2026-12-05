from types import SimpleNamespace
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorferry import exists

from mufold.design import BatchLoss, InverseFolding
from mufold.design.conditions import Range
from mufold.design.search import Refolded, beam_search
from mufold.models.genie3.config import SamplerConfig
from mufold.models.genie3.diffusion import ddim_step, ddim_table
from mufold.models.genie3.generate import generate
from mufold.models.genie3.model.denoiser import V1Denoiser
from mufold.models.genie3.search import Genie3Trajectory, MPNNAdapter, trajectory
from mufold.models.genie3.tests.test_generate import _binder_condition
from mufold.models.mpnn import MPNNSequenceSampler
from mufold.models.mpnn.model import DEFAULT_WEIGHTS, MPNN
from mufold.weights import repo_path

CFG = SamplerConfig(n_sample_step=4)


def _denoise(features, xl, t):
    return (0.25 * xl + (1 - t) * features["gt_atom_positions"]) * features["token_mask"][:, None]


DENOISE = cast(V1Denoiser, _denoise)


def _run(conditional: bool, pad_to: int | None = None, key=None) -> Genie3Trajectory:
    target = _binder_condition(Range(6, 6)) if conditional else 6
    representation = "atom14" if conditional else "calpha"
    key = jax.random.key(0) if key is None else key
    return trajectory(DENOISE, target, key=key, cfg=CFG, representation=representation, pad_to=pad_to)


@eqx.filter_jit
def _advance(run, state, start, stop, key):
    return run.advance(state, jnp.int32(start), jnp.int32(stop), key=key)


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("pad_to", [None, 20])
def test_a_full_advance_is_generate(conditional, pad_to):
    key = jax.random.key(7)
    target = _binder_condition(Range(6, 6)) if conditional else 6
    representation = "atom14" if conditional else "calpha"
    coords = generate(DENOISE, target, key=key, cfg=CFG, representation=representation, pad_to=pad_to)
    run = _run(conditional, pad_to, key)
    init_key, loop_key = jax.random.split(key)
    state = _advance(run, run.init(key=init_key), 0, run.num_steps, loop_key)
    np.testing.assert_allclose(np.asarray(state)[: len(coords)], coords, rtol=1e-6, atol=1e-6)


def test_advance_composes_across_ranges():
    run = _run(True)
    state, key = run.init(key=jax.random.key(1)), jax.random.key(2)
    whole = _advance(run, state, 0, 4, key)
    pieces = _advance(run, _advance(run, _advance(run, state, 0, 1, key), 1, 3, key), 3, 4, key)
    np.testing.assert_allclose(pieces, whole, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("conditional", [False, True])
def test_the_last_step_returns_the_denoised_estimate(conditional):
    run = _run(conditional)
    state = _advance(run, run.init(key=jax.random.key(1)), 0, 3, jax.random.key(2))
    last = run.output(_advance(run, state, 3, 4, jax.random.key(3)))
    estimate = run.denoised(state, jnp.int32(3))
    np.testing.assert_allclose(last.coordinates, estimate.coordinates, rtol=1e-5, atol=1e-5)


def test_rows_split_residues_by_chain_and_skip_sidechain_tokens_and_padding():
    run = _run(True, pad_to=20)
    atom_type = np.asarray(run.features["atom_type"]).argmax(-1)
    np.testing.assert_array_equal(run.design_rows, range(6))
    assert len(run.target_rows) == 3
    assert (atom_type[run.target_rows] == 1).all()
    assert max(run.target_rows) < int(np.asarray(run.features["token_mask"]).sum())
    assert run.groups == (1,)
    assert _run(False).groups == ()


def test_output_superposes_onto_the_conditioned_target():
    run = _run(True, pad_to=20)
    reference = np.asarray(run.features["gt_atom_positions"])
    mask = np.asarray(run.features["gt_atom_mask"])
    angle = 0.7
    rotation = np.asarray([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = (reference @ rotation.T + np.asarray([5.0, -2.0, 1.0])) * mask[:, None]
    sample = run.output(jnp.asarray(moved, jnp.float32))
    conditioned = np.asarray(run.features["cond_struct_mask"]) > 0
    np.testing.assert_allclose(np.asarray(sample.coordinates)[conditioned], reference[conditioned], atol=1e-4)
    assert sample.conditioned_rmsd.shape == (1,)
    assert float(sample.conditioned_rmsd[0]) < 1e-4
    assert not np.asarray(sample.coordinates)[mask == 0].any()

    free = _run(False)
    state = jnp.ones((6, 3))
    assert free.output(state).conditioned_rmsd.shape == (0,)
    np.testing.assert_array_equal(free.output(state).coordinates, state)


def test_inverse_folding_designs_the_binder_against_the_fixed_target():
    run = _run(True, pad_to=20)
    adapter = MPNNAdapter(run)
    np.testing.assert_array_equal(adapter.rows, [*range(6), *run.target_rows])
    np.testing.assert_array_equal(adapter.designed, [True] * 6 + [False] * 3)
    np.testing.assert_array_equal(adapter.chain, [0] * 6 + [1] * 3)
    np.testing.assert_array_equal(adapter.design_rows, range(6))
    np.testing.assert_array_equal(adapter.sequence, [20] * 6 + [0] * 3)
    with pytest.raises(ValueError, match="ca_protein_mpnn"):
        MPNNSequenceSampler(MPNN("protein_mpnn", {}), adapter)


def test_beam_search_runs_on_a_padded_condition():
    class Compact(BatchLoss):
        def __call__(self, x, *, key):
            binder = x.coordinates[:, :6]
            values = jnp.square(binder - binder.mean(1, keepdims=True)).sum((-2, -1))
            return values + x.conditioned_rmsd.sum(-1), {"spread": values}

    run = _run(True, pad_to=20)
    result = beam_search(run, Compact(), key=jax.random.key(0), checkpoints=(2, 4), beam_width=2, n_branch=2)
    assert result.samples.coordinates.shape == (2, 4, 20, 3)
    assert result.samples.conditioned_rmsd.shape == (2, 4, 1)
    assert np.isfinite(result.values).all()

    free = beam_search(_run(False), Compact(), key=jax.random.key(0), checkpoints=(2, 4), beam_width=2, n_branch=2)
    assert free.best(3).samples.conditioned_rmsd.shape == (3, 0)


def _ca_mpnn() -> MPNN:
    if not exists(repo_path("mpnn", DEFAULT_WEIGHTS["ca_protein_mpnn"])):
        pytest.skip("converted CA-only checkpoint not present")
    return MPNN.from_checkpoint("ca_protein_mpnn")


def test_refolded_search_scores_mpnn_designed_binders():
    class Alanines(BatchLoss):
        def __call__(self, x, *, key):
            assert x.shape[1:] == (6, 20)
            return -x[..., 0].sum(-1), {}

    run = _run(True, pad_to=20)
    sampler = MPNNSequenceSampler(_ca_mpnn(), MPNNAdapter(run))
    oracle = Refolded(InverseFolding(sampler, num_sequences=2), Alanines())
    result = beam_search(run, oracle, key=jax.random.key(0), checkpoints=(2, 4), beam_width=2, n_branch=2)
    sequences = result.aux["sequence"]
    assert sequences.shape == (2, 4, 6)
    assert ((sequences >= 0) & (sequences < 20)).all()
    np.testing.assert_array_equal(result.values, -(sequences == 0).sum(-1))
    for metric in ("log_probability", "mean_log_probability"):
        assert result.aux["designer"][metric].shape == (2, 4)
        assert np.isfinite(result.aux["designer"][metric]).all()


def test_binder_lengths_share_one_padded_compilation():
    shapes = []

    def denoise(features, xl, t):
        shapes.append(xl.shape)
        return _denoise(features, xl, t)

    for length in (6, 7, 8):
        run = trajectory(
            cast(V1Denoiser, denoise),
            _binder_condition(Range(length, length)),
            key=jax.random.key(0),
            cfg=CFG,
            representation="atom14",
            pad_to=20,
        )
        assert len(run.design_rows) == length
        _advance(run, run.init(key=jax.random.key(1)), 0, run.num_steps, jax.random.key(2))
    assert shapes == [(20, 3)]


def _without_c_alpha(run: Genie3Trajectory, row: int) -> Genie3Trajectory:
    mask = run.features["gt_atom_mask"].at[row].set(0.0)
    return eqx.tree_at(lambda r: r.features, run, {**run.features, "gt_atom_mask": mask})


def test_an_unresolved_residue_reaches_mpnn_as_the_reference_featurizes_one():
    run = _run(True, pad_to=20)
    missing = int(run.target_rows[1])
    masked = _without_c_alpha(run, missing)
    adapter = MPNNAdapter(masked)
    np.testing.assert_array_equal(adapter.present, [True] * 7 + [False] + [True])

    sample = masked.output(jax.random.normal(jax.random.key(0), (20, 3)))
    inp = adapter(sample)
    position = int(np.flatnonzero(np.asarray(adapter.rows) == missing)[0])
    np.testing.assert_array_equal(inp.xyz[position], 0.0)
    assert not inp.residue_mask[position]
    assert not inp.atom_mask[position]
    assert np.asarray(inp.residue_mask).sum() == 8


@eqx.filter_jit
def _lookahead(run, state, start, key, budget):
    return run.lookahead(state, jnp.int32(start), key=key, num_steps=budget)


@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize("start", [0, 1, 3])
def test_lookahead_covering_the_remaining_schedule_is_an_ordinary_completion(conditional, start):
    run = _run(conditional, pad_to=20)
    state = _advance(run, run.init(key=jax.random.key(20)), 0, start, jax.random.key(21))
    key = jax.random.key(22)
    expected = run.output(_advance(run, state, start, run.num_steps, key))
    actual = _lookahead(run, state, start, key, 10)
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual.conditioned_rmsd, expected.conditioned_rmsd, rtol=1e-5, atol=1e-5)


def test_a_single_lookahead_step_is_the_current_denoised_estimate():
    run = _run(False)
    state = _advance(run, run.init(key=jax.random.key(23)), 0, 1, jax.random.key(24))
    actual = _lookahead(run, state, 1, jax.random.key(25), 1)
    expected = run.denoised(state, jnp.int32(1))
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, rtol=1e-6, atol=1e-6)


def test_coarse_lookahead_starts_at_the_exact_current_noise_level_and_recomputes_jumps():
    run = _run(False)
    state = _advance(run, run.init(key=jax.random.key(26)), 0, 1, jax.random.key(27))
    key = jax.random.key(28)
    table = ddim_table(CFG, steps=np.array([501, 251], np.int32))
    keys = jax.random.split(key, run.num_steps)
    expected = state
    for row, original in enumerate((1, 2)):
        coefficients = {name: jnp.asarray(column[row], jnp.float32) for name, column in table.items()}
        expected = ddim_step(run._denoise, expected, coefficients, keys[original], run.features["gt_atom_mask"], CFG)
    actual = _lookahead(run, state, 1, key, 2)
    np.testing.assert_allclose(actual.coordinates, expected, rtol=1e-6, atol=1e-6)


def test_coarse_lookahead_leaves_the_carried_trajectory_on_its_original_schedule():
    class Compact(BatchLoss):
        def __call__(self, x, *, key):
            return jnp.square(x.coordinates).sum((-2, -1)), {}

    kwargs: dict[str, Any] = {"key": jax.random.key(29), "checkpoints": (1, 3, 4), "beam_width": 1, "n_branch": 1}
    run = _run(False)
    full = beam_search(run, Compact(), **kwargs)
    coarse = beam_search(run, Compact(), lookahead_steps=2, **kwargs)
    np.testing.assert_array_equal(coarse.samples.coordinates[-1], full.samples.coordinates[-1])
    np.testing.assert_array_equal(coarse.values[-1], full.values[-1])
    assert not np.allclose(coarse.samples.coordinates[0], full.samples.coordinates[0])


def test_inverse_folding_exposes_log_probability_without_an_extra_sampling_call(monkeypatch):
    calls = []

    def sample(model, inp, key, *, num_sequences):
        calls.append(inp)
        sequence = jnp.where(inp.designed_mask, 1, inp.sequence)
        lp = -jnp.arange(1, len(sequence) + 1, dtype=jnp.float32)
        return SimpleNamespace(
            sequence=jnp.broadcast_to(sequence, (num_sequences, len(sequence))),
            log_probs=jnp.broadcast_to(lp[None, :, None], (num_sequences, len(lp), 21)),
        )

    monkeypatch.setattr("mufold.models.mpnn.search.mpnn_sample", sample)
    run = _run(True)
    features = {**run.features, "cond_seq_mask": run.features["cond_seq_mask"].at[0].set(1)}
    features["gt_restype"] = features["gt_restype"].at[0, 0].set(1)
    run = eqx.tree_at(lambda r: r.features, run, features)
    sampler = MPNNSequenceSampler(MPNN("ca_protein_mpnn", {}), MPNNAdapter(run))
    designer = InverseFolding(sampler, num_sequences=2)
    designed = designer(run.output(run.features["gt_atom_positions"]), key=jax.random.key(30))
    assert len(calls) == 1
    assert designed.sequence.shape == (2, 6, 20)
    np.testing.assert_array_equal(designed.sequence.argmax(-1), [[0, 4, 4, 4, 4, 4]] * 2)
    np.testing.assert_array_equal(designed.aux["log_probability"], [-20.0] * 2)
    np.testing.assert_array_equal(designed.aux["mean_log_probability"], [-4.0] * 2)


@pytest.mark.parametrize("steps", [np.array([]), np.array([1, 2]), np.array([1001]), np.array([0]), np.array([1.5])])
def test_custom_ddim_steps_must_be_valid_descending_diffusion_timesteps(steps):
    with pytest.raises(ValueError, match="strictly decreasing integer"):
        ddim_table(CFG, steps=steps)


def test_unsigned_ddim_steps_match_signed_steps():
    signed = ddim_table(CFG, steps=np.array([501, 1], np.int64))
    unsigned = ddim_table(CFG, steps=np.array([501, 1], np.uint32))
    for name in signed:
        np.testing.assert_array_equal(signed[name], unsigned[name])


def test_lookahead_uses_a_custom_trajectory_table_and_numpy_budget():
    run = _run(False)
    custom = ddim_table(CFG, steps=np.array([901, 601, 301, 51]))
    run = eqx.tree_at(lambda r: r.table, run, jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), custom))
    state = run.init(key=jax.random.key(50))
    key = jax.random.key(51)
    reference = ddim_table(CFG, steps=np.array([901, 301]))
    keys = jax.random.split(key, run.num_steps)
    expected = state
    for row, original in enumerate((0, 2)):
        coefficients = {name: jnp.asarray(column[row], jnp.float32) for name, column in reference.items()}
        expected = ddim_step(run._denoise, expected, coefficients, keys[original], run.features["gt_atom_mask"], CFG)
    actual = _lookahead(run, state, 0, key, 2)
    np.testing.assert_allclose(actual.coordinates, expected, rtol=2e-6, atol=2e-6)

    class Compact(BatchLoss):
        def __call__(self, x, *, key):
            return jnp.square(x.coordinates).sum((-2, -1)), {}

    result = beam_search(
        run,
        Compact(),
        key=key,
        checkpoints=(1, 4),
        lookahead_steps=cast(int, np.int64(2)),
        reward_batch_size=cast(int, np.int64(2)),
    )
    assert np.isfinite(result.values).all()


def test_truncated_table_lookahead_uses_its_own_row_count_and_keys():
    run = _run(False)
    run = eqx.tree_at(lambda r: r.table, run, {name: column[1:] for name, column in run.table.items()})
    state, key = run.init(key=jax.random.key(52)), jax.random.key(53)
    actual = _lookahead(run, state, 0, key, 10)
    expected = run.output(_advance(run, state, 0, run.num_steps, key))
    np.testing.assert_array_equal(actual.coordinates, expected.coordinates)


@pytest.mark.parametrize("loop", ["scan", "unrolled"])
def test_uneven_sampling_steps_share_the_full_and_partial_rollout(monkeypatch, loop):
    monkeypatch.setenv("GENIE3_JAX_SAMPLER_LOOP", loop)

    def denoise(features, xl, t):
        return _denoise(features, xl, t)

    cfg, key = SamplerConfig(n_sample_step=7), jax.random.key(55)
    model = cast(V1Denoiser, denoise)
    run = trajectory(model, 6, key=key, cfg=cfg)
    assert run.num_steps == 8
    init, draws = jax.random.split(key)
    actual = _advance(run, run.init(key=init), 0, run.num_steps, draws)
    expected = generate(model, 6, key=key, cfg=cfg)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
