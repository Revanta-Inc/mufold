from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mufold.geometry import rotations_from_normals
from mufold.models.esmfold2.model.common import TrunkDraws
from mufold.models.esmfold2.model.heads import intra_token_index
from mufold.sampling import SamplerDraws


def features(fx: dict[str, np.ndarray]) -> dict[str, jax.Array]:
    return {k.removeprefix("in.feat."): jnp.asarray(v) for k, v in fx.items() if k.startswith("in.feat.")}


def forward(
    model: Any,
    fx: dict[str, np.ndarray],
    *,
    n_loops: int,
    n_steps: int,
    lm_dropout: float | None = None,
) -> dict[str, jax.Array]:
    f = features(fx)
    steps = n_loops + 1
    n_rows = f["msa"].shape[0]
    draws = TrunkDraws(
        parcae_init=jnp.asarray(fx["in.parcae_init"]) if "in.parcae_init" in fx else None,
        lm_dropout_keep=jnp.asarray(fx["in.lm_dropout_keep"]),
        msa_row_indices=jnp.tile(jnp.arange(n_rows), (steps, 1)),
    )
    lm = jnp.asarray(fx["in.lm_hidden_states"])
    inputs = eqx.filter_jit(lambda m: m.embed_inputs(f))(model)
    z = eqx.filter_jit(lambda m: m.trunk(f, inputs, lm, draws, num_loops=n_loops, lm_dropout=lm_dropout, kernel="xla"))(
        model
    )
    schedule = model.structure_head.schedule(n_steps)
    sampler_draws = SamplerDraws(
        jnp.asarray(fx["in.sampler.init_noise"]),
        jnp.asarray(fx["in.sampler.noise"]),
        rotations_from_normals(jnp.asarray(fx["in.sampler.rotation_normals"])),
        jnp.asarray(fx["in.sampler.translations"]),
    )
    assert schedule.num_steps == sampler_draws.noise.shape[1], "the schedule is not the one the reference ran"
    coords = eqx.filter_jit(lambda m: m.sample_structures(f, inputs, z, schedule, sampler_draws))(model)
    ref_coords = jnp.asarray(fx["out.sample_atom_coords"])
    intra = jnp.asarray(intra_token_index(np.asarray(f["atom_to_token"])))
    scores = eqx.filter_jit(lambda m: m.score(f, inputs, z, ref_coords, intra, kernel="xla"))(model)
    return {
        "distogram_logits": model.distogram(z),
        "output_embedding_pair_pooled": z.mean(axis=0),
        "sample_atom_coords": coords,
        **scores,
    }


def deviation(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.max(np.abs(got - want)) / max(float(np.max(np.abs(want))), 1e-6))


def compare_forward(
    name: str,
    out: dict[str, jax.Array],
    fx: dict[str, np.ndarray],
    *,
    rel: float,
    coordinates: tuple[float, float] | None = None,
) -> None:
    checked = 0
    for key, value in out.items():
        reference = fx.get(f"out.{key}")
        if reference is None:
            continue
        got = np.asarray(value).reshape(np.shape(reference))
        assert np.isfinite(got).all(), key
        if coordinates is not None and key == "sample_atom_coords":
            real = fx["in.feat.atom_attention_mask"].astype(bool)
            error = np.linalg.norm(got - reference, axis=-1)[:, real]
            print(f"{name}/{key}: worst {error.max():.3f} A, RMS {np.sqrt((error**2).mean()):.3f} A")
            assert error.max() < coordinates[0], f"{name}: {error.max():.3f} A"
            assert np.sqrt((error**2).mean()) < coordinates[1]
        else:
            dev = deviation(got, reference)
            print(f"{name}/{key}: worst abs deviation / max |ref| = {dev:.2e}")
            assert dev < rel, f"{name}/{key}: {dev:.2e}"
        checked += 1
    assert checked >= 5, "the comparison is vacuous"
