from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly, Protein
from mufold.models.esm2 import embed_sequence, embed_soft_sequence, load_esm2_async
from mufold.models.nesso1.config import NessoConfig, nesso1
from mufold.models.nesso1.data import features_for_job
from mufold.models.nesso1.distogram import compute_distogram_entropy, distogram_bin_centers
from mufold.models.nesso1.model.crop import refine_crop_size
from mufold.models.nesso1.model.nesso1 import Nesso1
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import (
    Precision,
    autocast,
    default_precision,
    precision_dtype,
    precision_jit,
    resolve_precision,
)
from mufold.nn.stages import (
    CompilationRecord,
    StageArgs,
    StageCache,
    partition_params,
    stage_compiler_options,
    staged_executables,
    widen_float32,
)
from mufold.options import RandomKey, random_seed
from mufold.progress import run_stage
from mufold.weights import checkpoint_path, combine_pending, resolve_model

__all__ = [
    "CompilationRecord",
    "Model",
    "Precision",
    "Prediction",
    "affinity_of_sequence",
    "compilation_cache",
    "compilation_history",
    "compiler_options",
    "crop_size",
    "featurize",
    "load_model",
    "predict",
    "prepare",
    "res_type_probabilities",
]


@dataclass(frozen=True)
class Model:
    network: Nesso1
    esm: Any
    config: NessoConfig


def prepare(network: Nesso1, *, dtype: Any = None) -> Nesso1:
    """Stack pairformer block lists and pack SwiGLU transition weights once for runtime scans."""
    return prepare_model(
        network,
        lambda m: (
            m.pairformer_module.layers,
            m.affinity_module.pairformer_stack.layers,
            m.affinity_module2.pairformer_stack.layers,
        ),
        pack=True,
        dtype=dtype,
    )


def load_model(
    weights: str | Path | None = None,
    *,
    config: NessoConfig | None = None,
    esm: Any = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Model]:
    config = config or nesso1()
    shaped = eqx.filter_eval_shape(lambda k: Nesso1(config, key=k), jax.random.key(0))
    default_prec = default_precision(non_mlx="fp32")
    prep = load_prepare(prepare, stacked=stacked, precision=precision, default=default_prec)
    with ExitStack() as stack:
        network = stack.enter_context(
            load_weights_async(
                shaped, checkpoint_path(weights, "nesso", "nesso1.safetensors"), prepare=prep, cache=cache
            )
        )
        owned: list[Pending[Any]] = [network]
        if esm is None:
            esm = stack.enter_context(load_esm2_async(cache=cache))
            owned.append(esm)
        shape = Model(network.shape, esm.shape if isinstance(esm, Pending) else esm, config)
        stack.pop_all()
    return combine_pending(lambda _: Model(network.result(), resolve_model(esm), config), shape=shape, owned=owned)


def _sequences(job: Assembly) -> list[str]:
    return [entry.sequence for entry in job.components if isinstance(entry, Protein)]


def featurize(
    model: Model | Pending[Model],
    job: Assembly | None,
    *,
    precision: Precision | None = None,
    affinity_binder: str | None = None,
    **kwargs: Any,
) -> dict[str, np.ndarray]:
    if job is None:
        raise ValueError("provide a job or prebuilt features")
    resolved = resolve_model(model)
    embeddings = {
        sequence: np.asarray(embed_sequence(resolved.esm, sequence, precision=precision)[0])
        for sequence in dict.fromkeys(_sequences(job))
    }
    return features_for_job(job, esm=embeddings, affinity_binder=affinity_binder, **kwargs)


@dataclass
class Prediction:
    affinity_pred_value: float
    affinity_probability_binary: float
    affinity_logits_binary: float
    affinity_pred_value1: float
    affinity_pred_value2: float
    pdistogram: np.ndarray
    entropy: dict[str, float]
    token_mask: np.ndarray
    affinity_pocket_mask: np.ndarray
    raw: dict[str, Array]
    compilation: "CompilationRecord | None" = None
    distogram_distribution: DistanceDistribution | None = None

    @property
    def ic50_micromolar(self) -> float:
        return float(10.0**self.affinity_pred_value)


def compilation_history() -> tuple[CompilationRecord, ...]:
    """Cold compiles in this process; durations follow trunk, affinity stage order."""
    return compilation_cache.history()


def compiler_options() -> dict[str, Any] | None:
    return stage_compiler_options(1)[0]


def crop_size(config: NessoConfig, feats: dict[str, Any]) -> int | None:
    """The static size to gather the refine crop into, or None when it does not run."""
    inference = config.inference
    if not inference.refine_protein_inference or inference.recycling_steps < 1:
        return None
    return refine_crop_size(feats, max_tokens=inference.refine_protein_tokens_budget)


def _run(
    network: Nesso1,
    feats: dict[str, Array],
    kernel: TriangleKernel,
    reference_gradients: bool,
    precision: Precision,
    size: int | None,
) -> dict[str, Array]:
    with autocast(precision_dtype(precision)):
        out = network(feats, crop_size=size, kernel=kernel, reference_gradients=reference_gradients)
    return widen_float32(out)


compilation_cache = StageCache()


def _compiled(
    network: Nesso1,
    feats: dict[str, Array],
    kernel: TriangleKernel,
    reference_gradients: bool,
    precision: Precision = "fp32",
    size: int | None = None,
) -> tuple[Any, Any, Any, CompilationRecord | None]:
    check_weight_precision(network, precision)
    if size is None:
        size = crop_size(network.config, feats)
    stages = staged_executables(
        compilation_cache,
        network,
        (feats,),
        {"kernel": kernel, "reference_gradients": reference_gradients, "precision": precision, "size": size},
        bind=_stages,
        options=(compiler_options(),) * 2,
        plan=_stage_args,
        token_count=feats["token_pad_mask"].shape[0],
    )
    return partition_params(network)[0], *stages, compilation_cache.record(stages)


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    (feats,) = arrays
    return lambda outs: (params, feats), lambda outs: (params, outs[0])


def _stages(static: Nesso1, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    compute_dtype = precision_dtype(statics["precision"])
    kernel = statics["kernel"]

    def trunk(params: Any, feats: dict[str, Array]) -> Any:
        with autocast(compute_dtype):
            return widen_float32(
                eqx.combine(params, static).trunk_forward(feats, crop_size=statics["size"], kernel=kernel)
            )

    def affinity(params: Any, trunk_result: Any) -> dict[str, Array]:
        s_inputs, masked_feats, out = trunk_result
        with autocast(compute_dtype):
            return widen_float32(
                eqx.combine(params, static).affinity_forward(
                    s_inputs,
                    masked_feats,
                    out["z"],
                    out["pdistogram_crop"],
                    crop_index=out.get("crop_index"),
                    num_tokens=out["token_mask"].shape[0],
                    kernel=kernel,
                    reference_gradients=statics["reference_gradients"],
                )
            )

    return trunk, affinity


def predict(
    model: Model | Pending[Model],
    job: Assembly | None,
    *,
    feats: dict[str, np.ndarray] | None = None,
    affinity_binder: str | None = None,
    key: RandomKey | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    reference_gradients: bool = False,
    jit: bool = True,
    **featurize_kwargs: Any,
) -> Prediction:
    """Supplied features bypass featurization. The optional key controls conformer augmentation."""
    default_prec = default_precision(non_mlx="fp32")
    precision = resolve_precision(precision, default=default_prec)
    kernel = check_kernel(kernel)
    if feats is not None and (affinity_binder is not None or featurize_kwargs):
        raise TypeError("featurization options (affinity_binder, ...) cannot be passed alongside prebuilt feats")
    if key is not None:
        if "augment_rng" in featurize_kwargs:
            raise TypeError("provide key or augment_rng, not both")
        featurize_kwargs["augment_rng"] = np.random.default_rng(random_seed(key))
    resolved = resolve_model(model)
    built = (
        feats
        if feats is not None
        else featurize(
            resolved,
            job,
            precision=precision if default_prec == "bf16" else None,
            affinity_binder=affinity_binder,
            **featurize_kwargs,
        )
    )
    arrays = {k: jnp.asarray(v) for k, v in built.items()}
    size = crop_size(resolved.network.config, built)
    record = None
    total_recycles = resolved.network.config.inference.recycling_steps + 1
    if jit:
        params, trunk, affinity, record = _compiled(
            resolved.network, arrays, kernel, reference_gradients, precision, size
        )
        trunk_result = run_stage("trunk", trunk, params, arrays, total=total_recycles, unit="recycles")
        s_inputs, masked_feats, out = trunk_result
        if resolved.network.config.affinity_prediction:
            out = {**out, **run_stage("affinity", affinity, params, (s_inputs, masked_feats, out))}
    else:
        check_weight_precision(resolved.network, precision)
        out = run_stage(
            "trunk",
            _run,
            resolved.network,
            arrays,
            kernel,
            reference_gradients,
            precision,
            size,
            total=total_recycles,
            unit="recycles",
        )
    out = jax.device_get(out)
    entropy = compute_distogram_entropy(jnp.asarray(out["pdistogram"]), arrays)
    distogram = np.asarray(out["pdistogram"])
    max_dist = resolved.network.config.dims.max_dist

    def scalar(name: str) -> float:
        return float(np.asarray(out[name]).ravel()[0])

    atom_mask = np.asarray(built["atom_pad_mask"], bool)
    atom_to_token = np.asarray(built["atom_to_token"])
    if atom_to_token.ndim == 2:
        atom_to_token = atom_to_token.argmax(-1)

    return Prediction(
        affinity_pred_value=scalar("affinity_pred_value"),
        affinity_probability_binary=scalar("affinity_probability_binary"),
        affinity_logits_binary=scalar("affinity_logits_binary"),
        affinity_pred_value1=scalar("affinity_pred_value1"),
        affinity_pred_value2=scalar("affinity_pred_value2"),
        pdistogram=distogram,
        entropy={k: float(np.asarray(v)) for k, v in entropy.items() if np.ndim(v) == 0},
        token_mask=np.asarray(out["token_mask"]),
        affinity_pocket_mask=np.asarray(out.get("affinity_pocket_mask", out["token_mask"])),
        raw=out,
        compilation=record,
        distogram_distribution=DistanceDistribution(
            distogram,
            bins=np.asarray(distogram_bin_centers(distogram.shape[-1], max_dist=max_dist)),
            boundaries=np.linspace(2.0, max_dist, distogram.shape[-1] - 1, dtype=np.float32),
            token_mask=np.asarray(built["token_pad_mask"], bool) & np.asarray(built["token_disto_mask"], bool),
            token_index=built.get("token_index"),
            atom_token=atom_to_token[atom_mask],
            asym_id=built.get("asym_id"),
        ),
    )


def _sequence_affinity(
    probabilities: Float[Array, "l 20"],
    network: Nesso1,
    esm: Any,
    feats: dict[str, Array],
    rows: Int[Array, " l"],
    *,
    size: int | None,
    kernel: TriangleKernel,
    reference_gradients: bool,
) -> Float[Array, ""]:
    embedding = embed_soft_sequence(esm, probabilities, remat=True)[0][1:-1]
    res_type = res_type_probabilities(probabilities)
    feats = feats | {
        "s_esm": feats["s_esm"].at[rows].set(embedding),
        "res_type": feats["res_type"].astype(res_type.dtype).at[rows].set(res_type),
    }
    out = network(feats, crop_size=size, kernel=kernel, reference_gradients=reference_gradients, remat=True)
    return out["affinity_pred_value"].reshape(())


_affinity = precision_jit(_sequence_affinity)
_affinity_and_gradient = precision_jit(jax.value_and_grad(_sequence_affinity))


def affinity_of_sequence(
    probabilities: Float[Array, "l 20"],
    model: Model | Pending[Model],
    job: Assembly | None,
    *,
    feats: dict[str, np.ndarray] | None = None,
    affinity_binder: str | None = None,
    chain: int = 0,
    kernel: TriangleKernel = "auto",
    reference_gradients: bool = False,
    precision: Precision | None = None,
) -> Float[Array, ""]:
    """Probabilities follow the shared 20-residue alphabet. Sequence gradients flow through both input embeddings while
    atom geometry stays fixed. Supports reverse mode only.
    """
    resolved = resolve_model(model)
    check_weight_precision(resolved.network, resolve_precision(precision, default=default_precision(non_mlx="fp32")))
    if feats is not None and affinity_binder is not None:
        raise TypeError("affinity_binder cannot be passed alongside prebuilt feats")
    built = feats if feats is not None else featurize(resolved, job, affinity_binder=affinity_binder)
    arrays = {k: jnp.asarray(v) for k, v in built.items()}
    args = (resolved.network, resolved.esm, arrays, _protein_token_rows(built, chain))
    options: dict[str, Any] = {
        "size": crop_size(resolved.network.config, built),
        "kernel": kernel,
        "reference_gradients": reference_gradients,
        "precision": precision,
    }

    # Differentiates inside the compiled call, so `jax.grad` runs on the active backend.
    @jax.custom_vjp
    def affinity(p: Array) -> Array:
        return _affinity(p, *args, **options)

    affinity.defvjp(
        lambda p: _affinity_and_gradient(p, *args, **options),
        lambda gradient, cotangent: (cotangent * gradient,),
    )
    return affinity(probabilities)


def res_type_probabilities(probabilities: Float[Array, "l 20"], *, alphabet: str = AMINO_ACIDS) -> Float[Array, "l 33"]:
    from mufold.models.nesso1.data import const

    columns = jnp.asarray([const.token_ids[const.prot_letter_to_token[letter]] for letter in alphabet])
    out = jnp.zeros((probabilities.shape[0], const.num_tokens), probabilities.dtype)
    return out.at[:, columns].set(probabilities)


def _protein_token_rows(feats: dict[str, np.ndarray], chain: int) -> np.ndarray:
    """Token rows of protein chain `chain`, in residue order (host-side, static)."""
    from mufold.models.nesso1.data.const import chain_type_ids

    asym = np.asarray(feats["asym_id"])
    is_protein = np.asarray(feats["mol_type"]) == chain_type_ids["PROTEIN"]
    chains = sorted(set(asym[is_protein].tolist()))
    if chain >= len(chains):
        raise IndexError(f"job has {len(chains)} protein chains; asked for {chain}")
    rows = np.flatnonzero(is_protein & (asym == chains[chain]))
    return rows[np.argsort(np.asarray(feats["residue_index"])[rows], kind="stable")]
