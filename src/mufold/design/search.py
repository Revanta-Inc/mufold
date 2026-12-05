from collections.abc import Callable, Iterable, Sequence
from itertools import pairwise
from operator import index as integer_index
from typing import Any, Literal, NamedTuple, Protocol, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int, PRNGKeyArray

from .losses import BatchLoss

__all__ = [
    "BeamSearchResult",
    "Candidates",
    "DesignedSequence",
    "LookaheadTrajectory",
    "Refolded",
    "SearchRound",
    "Trajectory",
    "beam_search",
    "sample_sequence",
]

type Lookahead = Literal["rollout", "denoised"]


class Trajectory[S, X](Protocol):
    """Each method receives one unbatched particle. The search batches particles with vmap."""

    @property
    def num_steps(self) -> int: ...

    def init(self, *, key: PRNGKeyArray) -> S:
        ...

    def advance(self, state: S, start: Int[Array, ""], stop: Int[Array, ""], *, key: PRNGKeyArray) -> S:
        ...

    def denoised(self, state: S, step: Int[Array, ""]) -> X:
        """A one-call estimate of the clean sample from a state at ``step < num_steps``."""
        ...

    def output(self, state: S) -> X:
        ...


class LookaheadTrajectory[S, X](Trajectory[S, X], Protocol):
    """An optional cheaper completion, without changing the carried trajectory's schedule."""

    def lookahead(self, state: S, step: Int[Array, ""], *, key: PRNGKeyArray, num_steps: int) -> X:
        ...


class DesignedSequence(NamedTuple):
    """Shared-alphabet sequences and designer metrics."""

    sequence: Float[Array, "... l 20"]
    aux: Any


def sample_sequence(sample: Any, *, key: PRNGKeyArray) -> Float[Array, "l 20"]:
    """Pass through a sequence-bearing sample's `sequence[L,20]` in the shared alphabet."""
    sequence = sample.sequence
    if sequence.ndim != 2 or sequence.shape[-1] != 20:
        raise ValueError("sample.sequence must have shape [L,20] in the shared alphabet")
    return sequence


class Refolded(BatchLoss):
    """Scores the sequence designed for each sample. Auxiliary data includes that sequence in the shared residue
    alphabet.
    """

    designer: Callable[..., Array | DesignedSequence]
    loss: BatchLoss

    def __call__(self, x: Any, *, key: Array) -> tuple:
        keys = jax.vmap(jax.random.split)(key)
        designed = jax.vmap(lambda sample, k: self.designer(sample, key=k))(x, keys[:, 0])
        sequences, metrics = designed if isinstance(designed, DesignedSequence) else (designed, {})
        if sequences.ndim == 4:
            return self._pool(sequences, metrics, keys[:, 1])
        if sequences.ndim != 3 or sequences.shape[-1] != 20:
            raise ValueError("designer must return [L,20] or a nonempty pool [K,L,20]")
        values, aux = self.loss(sequences, key=keys[:, 1])
        sequence = jnp.where(jnp.any(sequences != 0, axis=-1), sequences.argmax(-1), 20)
        return values, {"sequence": sequence, "loss": aux, "designer": metrics}

    def _pool(self, sequences: Array, metrics: Any, keys: Array) -> tuple:
        batch, count, _, alphabet = sequences.shape
        if count < 1 or alphabet != 20:
            raise ValueError("designer must return [L,20] or a nonempty pool [K,L,20]")

        def evaluate(sequence: Array) -> tuple:
            values, aux = self.loss(sequence, key=keys)
            if values.shape != (batch,):
                raise ValueError("sequence loss must return one value per sequence")

            def broadcast(leaf: Any) -> Array:
                array = jnp.asarray(leaf)
                return array if array.shape[:1] == (batch,) else jnp.broadcast_to(array, (batch, *array.shape))

            return values, jax.tree.map(broadcast, aux)

        values, aux = evaluate(sequences[:, 0])

        def update(index: Array, best: tuple) -> tuple:
            best_values, winners, best_aux = best
            values, aux = evaluate(sequences[:, index])
            better = jnp.isfinite(values) & (~jnp.isfinite(best_values) | (values < best_values))

            def choose(new: Array, old: Array) -> Array:
                return jnp.where(better.reshape(batch, *(1,) * (new.ndim - 1)), new, old)

            return (
                jnp.where(better, values, best_values),
                jnp.where(better, index, winners),
                jax.tree.map(choose, aux, best_aux),
            )

        # Keep only the best auxiliary data without materializing a K-sized stack.
        values, winners, loss_aux = jax.lax.fori_loop(
            1, count, update, (values, jnp.zeros(batch, jnp.int32), aux)
        )
        rows = jnp.arange(batch)
        selected = sequences[rows, winners]
        sequence = jnp.where(jnp.any(selected != 0, axis=-1), selected.argmax(-1), 20)
        designer_aux = jax.tree.map(lambda leaf: leaf[rows, winners] if leaf.shape[1:2] == (count,) else leaf, metrics)
        return values, {"sequence": sequence, "sequence_index": winners, "loss": loss_aux, "designer": designer_aux}

    def resample(
        self, candidates: "Candidates", n: int, *, key: PRNGKeyArray, batch_size: int | None = None
    ) -> "Candidates":
        n = _positive_integer(n, "n")
        batch_size = _batch_size(batch_size, "batch_size")
        count = len(candidates.values)
        if count == 0:
            raise ValueError("resample needs at least one candidate")
        samples = jax.tree.map(lambda leaf: jnp.repeat(jnp.asarray(leaf), n, axis=0), candidates.samples)
        values, aux = _score(self, samples, jax.random.split(key, count * n), batch_size)
        values = np.asarray(values).reshape(count, n)
        winners = np.asarray([_ranking(row)[0] for row in values], dtype=np.intp)
        kept = np.arange(count) * n + winners
        order = _ranking(values[np.arange(count), winners])
        return Candidates(
            jax.tree.map(lambda leaf: np.asarray(leaf)[order], candidates.samples),
            values[np.arange(count), winners][order],
            jax.tree.map(lambda leaf: leaf[kept[order]], jax.device_get(aux)),
            candidates.round[order],
            candidates.index[order],
            None if candidates.finished is None else candidates.finished[order],
        )


class Candidates(NamedTuple):
    samples: Any
    values: np.ndarray
    aux: Any
    round: np.ndarray
    index: np.ndarray
    finished: np.ndarray | None = None


class SearchRound(NamedTuple):
    round: int
    step: int
    samples: Any
    values: np.ndarray
    aux: Any
    parents: np.ndarray
    finished: bool = True


class BeamSearchResult(NamedTuple):
    steps: np.ndarray
    samples: Any
    values: np.ndarray
    aux: Any
    parents: np.ndarray
    finished: np.ndarray | None = None

    @classmethod
    def from_rounds(cls, rounds: Iterable[SearchRound]) -> "BeamSearchResult":
        """Assemble complete or partial results from scored rounds in order."""
        rounds = tuple(rounds)
        if not rounds:
            raise ValueError("a search result needs at least one scored round")

        def stack(name: str) -> Any:
            return jax.tree.map(lambda *leaves: np.stack(leaves), *(getattr(record, name) for record in rounds))

        return cls(
            np.asarray([record.step for record in rounds]),
            stack("samples"),
            stack("values"),
            stack("aux"),
            stack("parents"),
            np.asarray([record.finished for record in rounds]),
        )

    def best(self, k: int = 1, *, include_estimates: bool = False) -> Candidates:
        """Rank completed samples; opt into intermediate x0 estimates with `include_estimates=True`."""
        k = _positive_integer(k, "k")
        n = self.values.shape[1]
        flat = self.values.reshape(-1)
        finished = np.ones(flat.shape, bool) if self.finished is None else np.repeat(self.finished, n)
        eligible = np.flatnonzero(finished | include_estimates)
        order = eligible[_ranking(flat[eligible])[:k]]

        def take(leaf: np.ndarray) -> np.ndarray:
            # Explicit sizes: -1 is ambiguous for a leaf with a zero-length trailing axis.
            return leaf.reshape(flat.size, *leaf.shape[2:])[order]

        def take_aux(leaf: Any) -> np.ndarray:
            array = np.asarray(leaf)
            if array.shape[:2] == self.values.shape:
                return take(array)
            if array.shape[:1] == (len(self.steps),):
                return array[order // n]  # Shared metrics in saved or externally assembled rounds.
            return np.broadcast_to(array, (len(order), *array.shape))

        return Candidates(
            jax.tree.map(take, self.samples),
            flat[order],
            jax.tree.map(take_aux, self.aux),
            order // n,
            order % n,
            finished[order],
        )


def beam_search(
    trajectory: Trajectory,
    reward: Callable[..., tuple],
    *,
    key: PRNGKeyArray,
    start_key: PRNGKeyArray | None = None,
    checkpoints: Sequence[int],
    beam_width: int = 4,
    n_branch: int = 4,
    lookahead: Lookahead = "rollout",
    lookahead_steps: int | None = None,
    batch_size: int | None = None,
    reward_batch_size: int | None = None,
    on_round: Callable[[SearchRound], None] | None = None,
) -> BeamSearchResult:
    """Lower reward values survive. Look-ahead samples determine rank, but survivors resume from their pre-look-ahead
    state. Set start_key to hold initial noise fixed across searches.
    """
    steps = _checkpoints(checkpoints, trajectory.num_steps)
    beam_width = _positive_integer(beam_width, "beam_width")
    n_branch = _positive_integer(n_branch, "n_branch")
    if lookahead not in ("rollout", "denoised"):
        raise ValueError(f"lookahead must be 'rollout' or 'denoised', not {lookahead!r}")
    batch_size = _batch_size(batch_size, "batch_size")
    reward_batch_size = _batch_size(reward_batch_size, "reward_batch_size")
    if lookahead_steps is not None:
        lookahead_steps = _positive_integer(lookahead_steps, "lookahead_steps")
        if lookahead != "rollout":
            raise ValueError("lookahead_steps must be positive and requires lookahead='rollout'")
        if not callable(getattr(trajectory, "lookahead", None)):
            raise ValueError("lookahead_steps requires a trajectory with a lookahead method")
    n = beam_width * n_branch
    end = jnp.int32(trajectory.num_steps)

    init_key, key = jax.random.split(key)
    if start_key is not None:
        init_key = start_key
    states = _init(trajectory, jax.random.split(init_key, beam_width))
    survivors = np.full(beam_width, -1)
    start = 0
    rounds = []
    for index, stop in enumerate(steps):
        advance_key, lookahead_key, reward_key = jax.random.split(jax.random.fold_in(key, index), 3)
        candidates = jax.tree.map(lambda leaf: jnp.repeat(leaf, n_branch, axis=0), states)
        candidates = _advance(
            trajectory, candidates, jnp.int32(start), jnp.int32(stop), jax.random.split(advance_key, n), batch_size
        )
        if stop == trajectory.num_steps:
            samples = _output(trajectory, candidates, batch_size)
        elif lookahead == "denoised":
            samples = _denoised(trajectory, candidates, jnp.int32(stop), batch_size)
        elif lookahead_steps is not None:
            samples = _lookahead(
                cast(LookaheadTrajectory, trajectory),
                candidates,
                jnp.int32(stop),
                jax.random.split(lookahead_key, n),
                lookahead_steps,
                batch_size,
            )
        else:
            finished = _advance(
                trajectory, candidates, jnp.int32(stop), end, jax.random.split(lookahead_key, n), batch_size
            )
            samples = _output(trajectory, finished, batch_size)
        values, aux = _score(reward, samples, jax.random.split(reward_key, n), reward_batch_size)
        values = np.asarray(values)
        if values.shape != (n,):
            raise ValueError(f"reward must return one value per candidate, shape ({n},), got {values.shape}")
        record = SearchRound(
            index,
            stop,
            jax.device_get(samples),
            values,
            jax.device_get(aux),
            np.repeat(survivors, n_branch),
            stop == trajectory.num_steps or lookahead == "rollout",
        )
        rounds.append(record)
        if on_round is not None:
            on_round(record)

        survivors = _ranking(values)[:beam_width]
        states = jax.tree.map(lambda leaf, kept=survivors: leaf[kept], candidates)
        start = stop

    return BeamSearchResult.from_rounds(rounds)


def _checkpoints(checkpoints: Sequence[int], num_steps: int) -> tuple[int, ...]:
    try:
        steps = tuple(_integer(step, "checkpoint") for step in checkpoints)
    except ValueError as error:
        raise ValueError("checkpoints must contain integer step indices") from error
    if not steps or steps[0] < 1 or any(b <= a for a, b in pairwise(steps)) or steps[-1] != num_steps:
        raise ValueError(
            f"checkpoints must increase strictly from 1 and end at the trajectory's {num_steps} steps, got {steps}"
        )
    return steps


def _ranking(values: np.ndarray) -> np.ndarray:
    """Indices from lowest to highest value; NaN and infinities last, so they never survive a finite rival."""
    return np.argsort(np.where(np.isfinite(values), values, np.inf), kind="stable")


def _integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return integer_index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


def _positive_integer(value: Any, name: str) -> int:
    result = _integer(value, name)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _batch_size(value: int | None, name: str) -> int | None:
    return None if value is None else _positive_integer(value, name)


def _map(fn: Callable, inputs: tuple, batch_size: int | None) -> Any:
    return _chunks(jax.vmap(fn), inputs, batch_size)


def _chunks(fn: Callable, inputs: tuple, batch_size: int | None) -> Any:
    """Call a batched function on real chunks, padding the tail to trace only once."""
    if batch_size is None:
        return fn(*inputs)
    size = jax.tree.leaves(inputs)[0].shape[0]
    width = min(batch_size, size)
    count = (size + width - 1) // width
    indices = jnp.minimum(jnp.arange(count * width), size - 1)
    grouped = jax.tree.map(lambda leaf: leaf[indices].reshape(count, width, *leaf.shape[1:]), inputs)
    mapped = jax.lax.map(lambda args: fn(*args), grouped)
    # Explicit dimensions support empty trailing axes as well.
    return jax.tree.map(lambda leaf: leaf.reshape(count * width, *leaf.shape[2:])[:size], mapped)


@eqx.filter_jit
def _init(trajectory: Trajectory, keys: Array) -> Any:
    return jax.vmap(lambda k: trajectory.init(key=k))(keys)


# Each model-bearing search boundary compiles separately from reward scoring.
@eqx.filter_jit(compiler_options={"xla_gpu_enable_triton_gemm": False})  # ty: ignore[no-matching-overload]
def _advance(
    trajectory: Trajectory, states: Any, start: Array, stop: Array, keys: Array, batch_size: int | None
) -> Any:
    return _map(lambda state, k: trajectory.advance(state, start, stop, key=k), (states, keys), batch_size)


@eqx.filter_jit(compiler_options={"xla_gpu_enable_triton_gemm": False})  # ty: ignore[no-matching-overload]
def _denoised(trajectory: Trajectory, states: Any, step: Array, batch_size: int | None) -> Any:
    return _map(lambda state: trajectory.denoised(state, step), (states,), batch_size)


@eqx.filter_jit
def _output(trajectory: Trajectory, states: Any, batch_size: int | None) -> Any:
    return _map(trajectory.output, (states,), batch_size)


@eqx.filter_jit(compiler_options={"xla_gpu_enable_triton_gemm": False})  # ty: ignore[no-matching-overload]
def _lookahead(
    trajectory: LookaheadTrajectory, states: Any, step: Array, keys: Array, num_steps: int, batch_size: int | None
) -> Any:
    return _map(
        lambda state, k: trajectory.lookahead(state, step, key=k, num_steps=num_steps), (states, keys), batch_size
    )


# This top-level executable includes the reward's model forwards, so disable
# costly Triton GEMM autotuning here as in design optimization.
@eqx.filter_jit(compiler_options={"xla_gpu_enable_triton_gemm": False})  # ty: ignore[no-matching-overload]
def _score(reward: Callable[..., tuple], samples: Any, keys: Array, batch_size: int | None) -> tuple:
    def evaluate(x: Any, key: Array) -> tuple:
        count = key.shape[0]
        values, aux = reward(x, key=key)
        if values.shape != (count,):
            raise ValueError(f"reward must return one value per candidate, shape ({count},), got {values.shape}")

        def broadcast(leaf: Any) -> Array:
            array = jnp.asarray(leaf)
            return array if array.shape[:1] == (count,) else jnp.broadcast_to(array, (count, *array.shape))

        return values, jax.tree.map(broadcast, aux)

    return _chunks(evaluate, (samples, keys), batch_size)
