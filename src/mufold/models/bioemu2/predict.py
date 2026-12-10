from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.distributions import DistanceDistribution
from mufold.geometry import weighted_rigid_align
from mufold.job import Job as MuFoldJob
from mufold.models.bioemu2.config import PREVIEW_CONFIG, BioEmu2Config
from mufold.models.bioemu2.data import Job, JobFeatures, features_for_job, pad_features, to_mufold_job
from mufold.models.bioemu2.data.pipeline import TOKEN_IDS
from mufold.models.bioemu2.distogram import DISTOGRAM_GRID, distogram_bin_centers, distogram_boundaries
from mufold.models.bioemu2.model import BioEmu2, TrunkEmbeddings
from mufold.models.bioemu2.potentials import Potential, get_default_potentials
from mufold.models.bioemu2.sampler import SamplerConfig, sample_structures, sampler_from_preset
from mufold.nn.kernels import TriangleKernel, stage_backend_available
from mufold.nn.precision import Precision, autocast, bf16_pair_carry, env_threshold, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import StageCache, partition_params, stage_compiler_options, staged_executables, to_host_numpy
from mufold.options import (
    PredictionOptions,
    RandomKey,
    random_key,
    resolve_triangle_kernels,
    validate_fold_options,
)
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    inject_soft_sequence,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
)
from mufold.weights import checkpoint_path

_AA_COLUMNS = tuple(TOKEN_IDS[a] for a in AMINO_ACIDS)

OFFLOAD_DISTOGRAM_ABOVE = 1536


def _offload_distogram(n_tokens: int) -> bool:
    return n_tokens > env_threshold("MUFOLD_OFFLOAD_DISTOGRAM_ABOVE", OFFLOAD_DISTOGRAM_ABOVE)


compilation_cache = StageCache()


def _bind_stages(static: Any, options: Mapping[str, Any]) -> tuple:
    def combined(params: Any) -> tuple:
        bundle = eqx.combine(params, static)
        return bundle if isinstance(bundle, tuple) else (bundle, ())

    def trunk(params: Any, features: dict) -> Any:
        model, _ = combined(params)
        prec = options.get("precision", "fp32")
        n_tokens = len(features["token_pad_mask"])
        keep_pair = bf16_pair_carry(n_tokens, precision=prec)
        with autocast(precision_dtype(prec)):
            result = model.trunk(
                features,
                recycling_steps=options["recycling_steps"],
                kernel=options["kernel"],
            )
        return result.float32(keep_pair_dtype=keep_pair)

    def sample(params: Any, features: dict, embeddings: Any, key: Any) -> Any:
        model, potentials = combined(params)
        with autocast(precision_dtype(options.get("sampler_precision", "fp32"))):
            coordinates = sample_structures(
                model,
                features,
                embeddings,
                key=key,
                num_samples=options["num_samples"],
                sampling_steps=options["sampling_steps"],
                sampler=options["sampler"],
                potentials=potentials,
                remat=options["sampler"].algorithm == "edm_fkc",
            )
        if options["propagate"]:
            references = features["coords"]
            if references.ndim == 2:
                references = jnp.broadcast_to(references, coordinates.shape)
            coordinates = jax.vmap(
                lambda xyz, reference: weighted_rigid_align(
                    xyz[None],
                    reference[None],
                    features["atom_mask"][None],
                    features["atom_mask"][None],
                )[0]
            )(coordinates, references)
        return coordinates

    return trunk, sample


def _stage_args(params: Any, arrays: tuple, *, offload_distogram: bool = False) -> tuple:
    features, key = arrays

    def sample_embeddings(outs: Any) -> Any:
        emb = outs[0]
        if offload_distogram:
            return eqx.tree_at(lambda t: t.distogram, emb, jax.ShapeDtypeStruct((0,), emb.distogram.dtype))
        return emb

    return lambda outs: (params, features), lambda outs: (params, features, sample_embeddings(outs), key)


def _executables(model: BioEmu2, features: dict, key: Any, options: dict[str, Any]) -> tuple:
    check_weight_precision(model.sequence_embedder, options.get("precision", "fp32"))
    check_weight_precision(model.structure_module, options.get("sampler_precision", "fp32"))
    n_tokens = len(features["token_pad_mask"])
    offload_disto = _offload_distogram(n_tokens)
    statics = {name: value for name, value in options.items() if name != "potentials"}
    statics["offload_distogram"] = offload_disto
    return staged_executables(
        compilation_cache,
        _model_bundle(model, options),
        (features, key),
        statics,
        bind=_bind_stages,
        plan=lambda params, arrays: _stage_args(params, arrays, offload_distogram=offload_disto),
        options=stage_compiler_options(2),
        token_count=n_tokens,
    )


def _model_bundle(model: BioEmu2, options: Mapping[str, Any]) -> Any:
    potentials = options.get("potentials", ())
    return (model, potentials) if potentials else model


def _sample_executable(model: BioEmu2, features: dict, embeddings: TrunkEmbeddings, key: Any, options: dict) -> Any:
    check_weight_precision(model.structure_module, options.get("sampler_precision", "fp32"))
    return staged_executables(
        compilation_cache,
        _model_bundle(model, options),
        (features, embeddings, key),
        {name: value for name, value in options.items() if name != "potentials"},
        bind=lambda static, settings: (_bind_stages(static, settings)[1],),
        plan=lambda params, arrays: (lambda outs: (params, *arrays),),
        options=stage_compiler_options(1),
        token_count=len(features["token_pad_mask"]),
    )[0]


@dataclass(frozen=True, slots=True)
class EmbeddedSystem:
    prepared: JobFeatures
    features: dict
    trunk: TrunkEmbeddings
    mode: str
    config: BioEmu2Config
    padded: JobFeatures | None = None

    @property
    def padded_prepared(self) -> JobFeatures:
        return self.prepared if self.padded is None else self.padded


def embed(
    model: BioEmu2 | Pending[BioEmu2],
    job: Job | MuFoldJob | JobFeatures,
    *,
    recycling_steps: int | None = None,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    mode: str | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> EmbeddedSystem:
    """Run the sequence trunk once for repeated sampling or propagation calls."""
    shape = model.shape if isinstance(model, Pending) else model
    prepared, padded, features, _, settings, mode, _, _ = _inputs(
        shape,
        job,
        recycling_steps=recycling_steps,
        kernel=kernel,
        precision=precision,
        mode=mode,
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    statics = {name: settings[name] for name in ("recycling_steps", "kernel", "precision")}
    check_weight_precision(shape.sequence_embedder, settings["precision"])
    executable = staged_executables(
        compilation_cache,
        shape,
        (features,),
        statics,
        bind=lambda static, options: (_bind_stages(static, options)[0],),
        plan=lambda params, arrays: (lambda outs: (params, *arrays),),
        options=stage_compiler_options(1),
        token_count=len(features["token_pad_mask"]),
    )[0]
    loaded = model.result() if isinstance(model, Pending) else model
    params, _ = partition_params(loaded)
    trunk = run_stage("trunk", executable, params, features, total=settings["recycling_steps"] + 1, unit="recycles")
    return EmbeddedSystem(prepared, features, trunk, mode, shape.config, padded=padded)


def prepare(
    model: BioEmu2,
    *,
    dtype: Any = None,
    skip: Callable[[Any], bool] | None = None,
) -> BioEmu2:
    return prepare_model(
        model,
        lambda m: (
            m.input_embedder.atom_attention_encoder.atom_encoder_layers,
            m.sequence_embedder.msa_module.layers,
            m.sequence_embedder.pairmixer_module.layers,
            m.structure_module.single_conditioner.transitions,
            m.structure_module.pairwise_conditioner.transitions,
            m.structure_module.layers,
        ),
        pack=True,
        dtype=dtype,
        skip=skip,
    )


def load_model(
    weights: str | Path | None = None,
    *,
    config: BioEmu2Config = PREVIEW_CONFIG,
    stacked: bool = True,
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[BioEmu2]:
    """Return TensorFerry Pending[BioEmu2], as the other folding ports do."""
    shape = eqx.filter_eval_shape(BioEmu2, config, key=jax.random.key(0))
    default_prec: Precision | None = None if stage_backend_available() else "fp32"
    sampler_prec = resolve_precision(sampler_precision, default=default_prec)
    skip = (lambda node: isinstance(node, type(shape.structure_module))) if sampler_prec != "bf16" else None
    prep = load_prepare(prepare, stacked=stacked, precision=precision, default=default_prec, skip=skip)
    return load_weights_async(
        shape,
        checkpoint_path(weights, "bioemu2", "bioemu2-preview.safetensors.index.json"),
        prepare=prep,
        cache=cache,
    )


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    job: JobFeatures
    coordinates: Any
    distogram_logits: Any
    mode: str
    lag_time_ns: float | None = None
    confidence: ConfidenceOutputs | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def ranking(self) -> np.ndarray:
        """Sampling order: BioEmu2 supplies no learned confidence ranking."""
        return np.arange(len(self.coordinates), dtype=np.int64)

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(
            self.rounded_residues,
            {
                "model": "bioemu2-preview",
                "mode": self.mode,
                "lag_time_ns": self.lag_time_ns,
                "ranking_policy": "sampling_order",
                "confidence_available": False,
                "distogram_grid": DISTOGRAM_GRID,
                "distogram_grid_provisional": True,
            },
        )

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        return DistanceDistribution(
            self.distogram_logits,
            bins=distogram_bin_centers(self.distogram_logits.shape[-1]),
            boundaries=distogram_boundaries(self.distogram_logits.shape[-1]),
            token_mask=self.job.token_mask[: self.job.n_token],
            token_index=self.job.token_index,
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.asym_id,
        )

    def samples(self) -> list[Sample]:
        p = self.job
        return [
            make_sample(
                index=i,
                atoms=p.atom_array,
                coords=np.asarray(xyz)[p.atom_mask],
                atom_token=p.atom_token[p.atom_mask],
                token_mol_type=p.token_mol_type,
                summary={"mode": self.mode, "lag_time_ns": self.lag_time_ns},
            )
            for i, xyz in enumerate(self.coordinates)
        ]


class FoldOptions(PredictionOptions, total=False):
    sampler_precision: Precision | None
    mode: str | None
    sampler: SamplerConfig | str | None
    potentials: tuple[Potential, ...] | None
    starting_coordinates: np.ndarray | None
    lag_time_ns: float | None


def _apply_soft_features(
    feats: dict[str, Any], rows: np.ndarray, probs: np.ndarray, soft: SoftInputs, *, n_real_msa: int
) -> dict[str, Any]:
    channels = encode_soft_channels(probs, soft, _AA_COLUMNS, 33)
    msa_mask = feats.get("msa_mask")
    denom: Any = (
        jnp.maximum(msa_mask[:, jnp.asarray(rows, dtype=jnp.int32)].astype(jnp.float32).sum(axis=0), 1.0)
        if msa_mask is not None
        else n_real_msa
    )
    res_type, msa, profile = inject_soft_sequence(
        feats["res_type"], feats["msa"], feats["profile"], rows, channels, denom=denom
    )
    return feats | {"res_type": res_type, "msa": msa, "profile": profile}


def _inputs(
    model: BioEmu2,
    job: Job | MuFoldJob | JobFeatures,
    *,
    key: RandomKey = 0,
    recycling_steps: int | None = None,
    sampling_steps: int | None = None,
    num_samples: int | None = None,
    kernel: TriangleKernel | None = None,
    trimul_kernel: TriangleKernel | None = None,
    triattn_kernel: TriangleKernel | None = None,
    precision: Precision | None = None,
    sampler_precision: Precision | None = None,
    keep_confidence_logits: bool | None = None,
    mode: str | None = None,
    sampler: SamplerConfig | str | None = None,
    potentials: tuple[Potential, ...] | None = None,
    starting_coordinates: np.ndarray | None = None,
    lag_time_ns: float | None = None,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[JobFeatures, JobFeatures, dict, jax.Array, dict, str, float | None, tuple[RoundedResidue, ...]]:
    del keep_confidence_logits
    resolved_trimul, _ = resolve_triangle_kernels(
        {"kernel": kernel, "trimul_kernel": trimul_kernel, "triattn_kernel": triattn_kernel}
    )
    precision = resolve_precision(precision, default=None if stage_backend_available() else "fp32")
    sampler_precision = resolve_precision(sampler_precision, default=precision if stage_backend_available() else "fp32")
    steps_val = 200 if sampling_steps is None else sampling_steps
    samples_val = 1 if num_samples is None else num_samples
    if not isinstance(steps_val, int) or isinstance(steps_val, bool) or steps_val < 2:
        raise ValueError("BioEmu2 sampling_steps must be at least 2")
    if not isinstance(samples_val, int) or isinstance(samples_val, bool) or samples_val < 1:
        raise ValueError("num_samples must be positive")
    if mode is None:
        mode = (
            "structure"
            if isinstance(job, JobFeatures) and np.all(job.features["method_feature"] == 7)
            else "equilibrium"
        )
    if mode not in ("structure", "equilibrium"):
        raise ValueError("mode must be structure or equilibrium")
    steps = resolve_recycling_steps(recycling_steps, default=3)

    rounded: tuple[RoundedResidue, ...] = ()
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None = None
    if soft_inputs is not None:
        source: MuFoldJob | JobFeatures = job if isinstance(job, JobFeatures) else to_mufold_job(job)
        unpadded, rounded, probs_by_pos = prepare_soft_inputs(
            source,
            soft_inputs,
            lambda j: features_for_job(j, mode=mode, window_size=model.config.atoms_per_window_queries),
        )
    else:
        unpadded = (
            features_for_job(job, mode=mode, window_size=model.config.atoms_per_window_queries)
            if isinstance(job, (Job, MuFoldJob))
            else job
        )

    if unpadded.n_allocated_atom % model.config.atoms_per_window_queries:
        raise ValueError("prepared atom padding must match the model's query windows")
    padded = (
        pad_features(unpadded, pad_to, window_size=model.config.atoms_per_window_queries)
        if pad_to is not None
        else unpadded
    )
    raw_feats = dict(padded.features)
    cc_raw = raw_feats.get("contact_conditioning")
    if cc_raw is not None and (jnp.issubdtype(cc_raw.dtype, jnp.integer) or cc_raw.dtype == jnp.bool_):
        raw_feats["contact_conditioning"] = (
            cc_raw.astype(jnp.uint8)
            if isinstance(cc_raw, jax.Array)
            else np.asarray(cc_raw).astype(np.uint8, copy=False)
        )
    feats = jax.tree.map(jnp.asarray, raw_feats)
    feats["method_feature"] = jnp.full_like(feats["method_feature"], 4 if mode == "equilibrium" else 7)
    if soft_inputs is not None and probs_by_pos is not None:
        rows, probs = resolve_soft_rows(unpadded, probs_by_pos)
        n_real_msa = int(unpadded.features["msa"].shape[0])
        feats = _apply_soft_features(feats, rows, probs, soft_inputs, n_real_msa=n_real_msa)
    if (starting_coordinates is None) != (lag_time_ns is None):
        raise ValueError("propagation needs both starting_coordinates and lag_time_ns")
    if starting_coordinates is not None:
        if mode != "equilibrium" or not model.config.use_dynamics_conditioning:
            raise ValueError("propagation needs equilibrium mode and a dynamics-conditioned checkpoint")
        if lag_time_ns is None or not np.isfinite(lag_time_ns) or lag_time_ns <= 0:
            raise ValueError("lag_time_ns must be finite and positive")
        lag_ps = float(lag_time_ns) * 1000
        if not float(np.finfo(np.float32).tiny) <= lag_ps <= float(np.finfo(np.float32).max):
            raise ValueError("lag_time_ns cannot be represented as a positive float32 picosecond lag")
        coords = np.asarray(starting_coordinates, np.float32)
        if coords.shape != (unpadded.n_atom, 3) or not np.isfinite(coords).all():
            raise ValueError("starting_coordinates must contain every real atom in prepared order")
        cond = np.zeros_like(padded.features["template_coords"])
        cond[padded.atom_mask] = coords - coords.mean(0)
        native_coords = np.zeros_like(cond)
        native_coords[padded.atom_mask] = coords
        feats.update(
            coords_cond=jnp.asarray(cond),
            coords=jnp.asarray(native_coords),
            dt=jnp.asarray(lag_ps, jnp.float32),
            is_dynamics_conditioned=jnp.asarray(True),
        )
    resolved_key = random_key(key)
    settings = sampler if isinstance(sampler, SamplerConfig) else sampler_from_preset(sampler or "edm", mode=mode)
    if potentials is not None and settings.algorithm == "edm":
        raise ValueError("potentials require a steering sampler")
    options = {
        "recycling_steps": steps,
        "sampling_steps": steps_val,
        "num_samples": samples_val,
        "sampler": settings,
        "kernel": resolved_trimul,
        "propagate": starting_coordinates is not None,
        "precision": precision,
        "sampler_precision": sampler_precision,
    }
    if settings.algorithm != "edm":
        options["potentials"] = get_default_potentials(padded) if potentials is None else tuple(potentials)
    return unpadded, padded, feats, resolved_key, options, mode, lag_time_ns, rounded


def predict(
    model: BioEmu2 | Pending[BioEmu2],
    job: Job | MuFoldJob | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """Predict independent structures or fixed-sequence future endpoints in Angstroms."""
    validate_fold_options(options, FoldOptions)
    shape = model.shape if isinstance(model, Pending) else model
    unpadded, _, feats, resolved_key, settings, mode, lag, rounded = _inputs(shape, job, key=key, **options)
    trunk_stage, sample_stage = _executables(shape, feats, resolved_key, settings)
    loaded = model.result() if isinstance(model, Pending) else model
    params, _ = partition_params(_model_bundle(loaded, settings))
    trunk = run_stage("trunk", trunk_stage, params, feats, total=settings["recycling_steps"] + 1, unit="recycles")
    n_tokens = len(feats["token_pad_mask"])
    distogram: Any
    if _offload_distogram(n_tokens):
        disto_raw = trunk.distogram
        if isinstance(disto_raw, jax.Array):
            disto_host = np.asarray(to_host_numpy(disto_raw[: unpadded.n_token, : unpadded.n_token]))
        else:
            disto_host = np.asarray(to_host_numpy(disto_raw))[: unpadded.n_token, : unpadded.n_token].copy()
        cpus = jax.devices("cpu")
        distogram = jax.device_put(disto_host, cpus[0]) if cpus else jnp.asarray(disto_host)
        trunk = eqx.tree_at(lambda t: t.distogram, trunk, jnp.empty((0,), trunk.distogram.dtype))
    else:
        distogram = trunk.distogram[: unpadded.n_token, : unpadded.n_token]
    sampler_cfg: SamplerConfig = settings["sampler"]
    batch_size = min(sampler_cfg.sample_batch_size, settings["num_samples"])
    n_batches = 1 if sampler_cfg.algorithm != "edm" else -(-settings["num_samples"] // max(batch_size, 1))

    def _run_sample() -> Any:
        nonlocal trunk, feats
        consume = getattr(sample_stage, "call_consuming", None)
        if consume is not None:
            sample_args = [params, feats, trunk, resolved_key]
            trunk = None
            feats = None
            return consume(sample_args)
        out = sample_stage(params, feats, trunk, resolved_key)
        trunk = None
        feats = None
        return out

    coords = run_stage(
        "diffusion",
        _run_sample,
        total=settings["sampling_steps"] * n_batches,
        unit="steps",
    )
    coords = coords[:, : unpadded.n_allocated_atom]
    return Prediction(unpadded, coords, distogram, mode, lag, rounded_residues=rounded)


def precompile(
    model: BioEmu2 | Pending[BioEmu2],
    job: Job | MuFoldJob | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the same stages as predict, without needing weight values or running inference."""
    validate_fold_options(options, FoldOptions)
    shape = model.shape if isinstance(model, Pending) else model
    _, _, features, resolved_key, settings, _, _, _ = _inputs(shape, job, key=key, **options)
    _executables(shape, features, resolved_key, settings)
