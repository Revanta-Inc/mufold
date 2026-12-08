from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray
from tensorferry import Pending, exists
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.protenix2.catalog import CATALOG, DEFAULT_WEIGHTS
from mufold.models.protenix2.config import ModelConfig, protenix_v2
from mufold.models.protenix2.data.constants import PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.protenix2.data.features import pad_features
from mufold.models.protenix2.data.pipeline import JobFeatures, features_for_job
from mufold.models.protenix2.inputs import model_inputs
from mufold.models.protenix2.model.protenix import Protenix, TrunkOutputs, draw_trunk
from mufold.models.protenix2.summary import (
    CONTACT_THRESHOLD,
    DISTOGRAM_BINS,
    BinSpec,
    SummaryConfidence,
    rank_samples,
    summarize_sample,
)
from mufold.nn.alphafold3.confidence import prepare_summary_inputs
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, autocast, precision_dtype, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import StageArgs, StageCache, partition_params, stage_compiler_options, staged_executables
from mufold.options import PredictionOptions, RandomKey, random_key, random_seed, sampling_config
from mufold.padding import PadTo
from mufold.prediction import RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    apply_af3_soft_msa,
    encode_soft_channels,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
)
from mufold.steering import (
    DEFAULT_STEERING_CONFIG,
    SteeringConfig,
    SteeringReport,
    bypass_report,
    sampled_report,
    steer,
)
from mufold.weights import DEFAULT_ROOT, checkpoint_path, root

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


def load_model(
    weights: str | Path = DEFAULT_WEIGHTS,
    *,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Protenix]:
    """Start loading a converted checkpoint. The default catalog entry is `protenix-v2`."""
    entry = CATALOG.get(str(weights))
    if entry is not None:
        if root().rstrip("/") in {DEFAULT_ROOT.rstrip("/"), "s3://mu-fold/v1/weights"}:
            raise ValueError("Protenix-v2 requires a private MUFOLD_WEIGHTS root or an explicit checkpoint path")
        config = config or entry.config()
    source = None if entry is not None else weights
    filename = (entry or CATALOG[DEFAULT_WEIGHTS]).file
    weights = checkpoint_path(source, "protenix2", filename)
    if (source is None or str(source) != str(weights)) and not exists(weights):
        weights = checkpoint_path(source, "protenix2", filename.removesuffix(".index.json"))
    shape = eqx.filter_eval_shape(Protenix, config or protenix_v2(), key=jax.random.key(0))
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    return load_weights_async(shape, weights, prepare=prep, cache=cache)


def prepare(model: Protenix, *, dtype: Any = None) -> Protenix:
    """Hold each pairformer block list, and the diffusion transformer's, as one stacked runtime view."""
    return prepare_model(
        model,
        lambda m: (
            m.pairformer_stack.blocks,
            m.template_embedder.pairformer_stack.blocks,
            m.confidence_head.pairformer_stack.blocks,
            m.diffusion_module.diffusion_transformer.blocks,
        ),
        dtype=dtype,
    )


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    name: str
    coords: Float[Array, "n_sample n_atom 3"]
    confidence: ConfidencePredictions
    distogram: Float[Array, "n_token n_token 64"]
    summaries: tuple[SummaryConfidence, ...]
    job: JobFeatures | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        if self.job is None:
            return _distogram_distribution(self.distogram)
        n_tok = self.job.n_token
        return _distogram_distribution(
            self.distogram,
            token_mask=self.job.token_mask[:n_tok],
            token_index=self.job.features["token_index"][:n_tok],
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.features["asym_id"][:n_tok],
        )

    @property
    def ranking(self) -> np.ndarray:
        """Sample indices from best to worst ranking score."""
        return rank_samples(list(self.summaries))

    def plddt(self) -> Float[Array, "n_sample n_atom"]:
        """Per-atom pLDDT of every sample, 0-100."""
        if self.confidence.plddt is None:
            raise ValueError("this prediction did not compute pLDDT")
        n_bins = self.confidence.plddt.shape[-1]
        centers = (jnp.arange(n_bins) + 0.5) * (100.0 / n_bins)
        return jax.nn.softmax(self.confidence.plddt, axis=-1) @ centers

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        from mufold.models.protenix2.postprocess import fix_cterminal_carboxyl_oxygens

        if self.job is None:
            raise ValueError("this prediction carries no job: samples() needs the one `predict` was given")
        if self.confidence.plddt is None:
            raise ValueError("samples() needs the pLDDT head, which this prediction did not compute")
        coords = fix_cterminal_carboxyl_oxygens(np.asarray(self.coords, np.float32), self.job.atom_array)
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=coords[i],
                atom_token=self.job.atom_token[self.job.atom_mask],
                token_mol_type=self.job.token_mol_type,
                atom_plddt=100 * summary.plddt_per_atom,
                pae=None if self.confidence.pae is None else summary.pae,
                ptm=summary.ptm,
                iptm=summary.iptm,
                pde=None if self.confidence.pde is None else summary.pde,
                ranking_score=summary.ranking_score,
                summary=summary.to_json(),
                components=self.job.components,
            )
            for i, summary in enumerate(self.summaries)
        ]


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    spec = BinSpec(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, values.shape[-1])
    return DistanceDistribution(
        values,
        representation="logits",
        bins=spec.centers(),
        boundaries=np.linspace(spec.min_bin, spec.max_bin, spec.no_bins - 1, dtype=np.float32),
        **metadata,
    )


_AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
_MSA_GAP = 31
_NUM_RESTYPES = 32


class FoldOptions(PredictionOptions, total=False):
    """The keyword options `predict` and `precompile` share; an absent one takes the default `predict` documents."""

    sampler: SamplerConfig | None
    mc_dropout: bool | None
    msa_sampling: bool
    trimul_kernel: TriangleKernel
    triatt_kernel: TriangleKernel
    autotune_gemms: bool
    pad_to: PadTo | None
    soft_inputs: SoftInputs | None


def _resolve_job(
    job: Job | JobFeatures,
    key: RandomKey,
    soft_inputs: SoftInputs | None = None,
    *,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> tuple[JobFeatures, PRNGKeyArray, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    resolved = random_key(key)
    if soft_inputs is not None:
        if isinstance(job, Job):
            k_feat, k_run = jax.random.split(resolved)
            rng = np.random.default_rng(random_seed(k_feat))
            prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, lambda j: featurize(j, rng=rng))
            return prepared, k_run, rounded, probs_by_pos
        prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, featurize)
        return prepared, resolved, rounded, probs_by_pos
    if isinstance(job, Job):
        k_feat, k_run = jax.random.split(resolved)
        return featurize(job, rng=np.random.default_rng(random_seed(k_feat))), k_run, (), None
    return job, resolved, (), None


def _apply_soft_batch(
    job: JobFeatures,
    batch: dict[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
    *,
    abstract: bool = False,
) -> dict[str, Any]:
    rows, probs = resolve_soft_rows(job, probs_by_pos)
    out = dict(batch)
    if abstract:
        out["msa"] = jax.ShapeDtypeStruct((*out["msa"].shape, _NUM_RESTYPES), jnp.float32)
        return out
    res_enc, aln_enc, prof_enc = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, _NUM_RESTYPES)
    restype = np.asarray(out["restype"], dtype=np.float32).copy()
    restype[rows] = res_enc
    msa_oh, profile = apply_af3_soft_msa(
        job,
        np.asarray(out["msa"], dtype=np.int32),
        np.asarray(out["profile"], dtype=np.float32),
        rows,
        aln_enc,
        prof_enc,
        n_real_msa=max(int(job.features["msa"].shape[0]), 1),
        gap_token=_MSA_GAP,
        vocab_size=_NUM_RESTYPES,
    )
    out["restype"] = jnp.asarray(restype)
    out["msa"] = jnp.asarray(msa_oh)
    out["profile"] = jnp.asarray(profile)
    return out


def predict[M: Protenix](
    model: M | Pending[M], job: Job | JobFeatures, *, key: RandomKey = 0, **options: Unpack[FoldOptions]
) -> Prediction:
    """Input preparation and stage compilation can overlap a pending model load."""
    return _run_predict(model, job, key=key, options=options)


def _run_predict[M: Protenix](
    model: M | Pending[M],
    job: Job | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> Prediction:
    prepared, run_key, rounded, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
    return _predict(model, prepared, key=run_key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]


def _run_steered_predict[M: Protenix](
    model: M | Pending[M],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey,
    config: SteeringConfig,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> tuple[Prediction, SteeringReport]:
    prepared, run_key, rounded, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
    if config.steps == 0:
        result = _predict(model, prepared, key=run_key, options=options, rounded=rounded, probs_by_pos=probs_by_pos)[0]
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(
        model,
        prepared,
        key=run_key,
        options=options,
        objective=objective,
        config=config,
        rounded=rounded,
        probs_by_pos=probs_by_pos,
    )
    assert report is not None
    return result, sampled_report(result, report)


def _run_precompile[M: Protenix](
    model: M | Pending[M],
    job: Job | JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    featurize: Callable[..., JobFeatures] = features_for_job,
) -> None:
    prepared, run_key, _, probs_by_pos = _resolve_job(job, key, options.get("soft_inputs"), featurize=featurize)
    shape = model.shape if isinstance(model, Pending) else model
    arrays, statics = _prepare(shape, prepared, run_key, options, abstract=True, probs_by_pos=probs_by_pos)
    _executables(shape, arrays, statics)


def steered_predict[M: Protenix](
    model: M | Pending[M],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    return _run_steered_predict(model, job, objective=objective, key=key, config=config, options=options)


def _predict[M: Protenix](
    model: M | Pending[M],
    job: JobFeatures,
    *,
    key: RandomKey,
    options: FoldOptions,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    rounded: tuple[RoundedResidue, ...] = (),
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
) -> tuple[Prediction, SteeringReport | None]:
    loading = isinstance(model, Pending)
    shape = model.shape if loading else model
    arrays, statics = _prepare(shape, job, key, options, probs_by_pos=probs_by_pos)
    if loading:
        _executables(shape, arrays, statics)  # while the weights arrive
    network = model.result() if loading else model
    coords, confidence, distogram, report = _forward(
        network,
        arrays,
        statics,
        n_token=job.n_token,
        n_atom=job.n_atom,
        objective=objective,
        config=config,
    )
    coords, confidence, distogram = _cut(coords, confidence, distogram, job.n_token, job.n_atom)
    return Prediction(
        name=job.name,
        coords=coords,
        confidence=confidence,
        distogram=distogram,
        summaries=_summarize(job, coords, confidence, distogram, statics["n_cycle"]),
        job=job,
        rounded_residues=rounded,
    ), report


def precompile[M: Protenix](
    model: M | Pending[M],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile everything `predict` will need for `job`, without running it."""
    _run_precompile(model, job, key=key, options=options)


def _prepare(
    model: Protenix,
    job: JobFeatures,
    key: RandomKey,
    options: FoldOptions,
    *,
    abstract: bool = False,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The stages' array arguments and static arguments for one job (shared by `predict` and `precompile`)."""
    unknown = options.keys() - FoldOptions.__annotations__.keys()
    if unknown:
        raise TypeError(f"unexpected prediction options: {', '.join(sorted(unknown))}")
    key = random_key(key)
    sampler = sampling_config(
        options.get("sampler") or SamplerConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
    )
    kernel = check_kernel(options.get("kernel", "auto"))
    recycling_steps = resolve_recycling_steps(options.get("recycling_steps"), default=model.config.n_cycle - 1)
    features = job.features
    pad_to = options.get("pad_to")
    pre_padded = any(
        k in features and not bool(np.asarray(features[k], dtype=bool).all())
        for k in ("token_mask", "atom_mask", "msa_row_mask")
    )
    padded = pad_to is not None or pre_padded
    if pad_to is not None:
        features = pad_features(features, tokens=pad_to.tokens, atoms=pad_to.atoms, msa_rows=pad_to.msa_rows)
    # Identical template slots are folded into one, except under PadTo: how many remain depends on the job.
    config = model.config
    batch = model_inputs(
        features,
        n_queries=config.n_queries,
        n_keys=config.n_keys,
        fold_templates=not padded,
        token_atom_width=config.max_atoms_per_token if padded else None,
        abstract=abstract,
    )
    soft_inputs = options.get("soft_inputs")
    if soft_inputs is not None and probs_by_pos is not None:
        batch = _apply_soft_batch(job, batch, soft_inputs, probs_by_pos, abstract=abstract)
    precision = resolve_precision(options.get("precision"))
    k_trunk, k_sample = jax.random.split(key)
    statics = {
        "n_cycle": recycling_steps + 1,
        "mc_dropout": options.get("mc_dropout"),
        "msa_sampling": options.get("msa_sampling", True),
        "sampler": sampler,
        "trimul_kernel": check_kernel(options.get("trimul_kernel", kernel)),
        "triatt_kernel": check_kernel(options.get("triatt_kernel", kernel)),
        "precision": precision,
        "autotune_gemms": options.get("autotune_gemms", False),
        "padded": padded,
    }
    return (batch, k_trunk, k_sample), statics


def _cut_confidence(confidence: ConfidencePredictions, n_token: int, n_atom: int) -> ConfidencePredictions:
    """Trim confidence outputs to ``(n_token, n_atom)``, skipping already-trimmed arrays."""

    def pairs(x: Array | None) -> Array | None:
        if x is None or (x.shape[1] == n_token and x.shape[2] == n_token):
            return x
        return x[:, :n_token, :n_token]

    def atoms(x: Array | None) -> Array | None:
        if x is None or x.shape[1] == n_atom:
            return x
        return x[:, :n_atom]

    return ConfidencePredictions(
        plddt=atoms(confidence.plddt),
        pae=pairs(confidence.pae),
        pde=pairs(confidence.pde),
        resolved=atoms(confidence.resolved),
    )


def _cut(
    coords: Array, confidence: ConfidencePredictions, distogram: Array, n_token: int, n_atom: int
) -> tuple[Array, ConfidencePredictions, Array]:
    return (
        coords if coords.shape[1] == n_atom else coords[:, :n_atom],
        _cut_confidence(confidence, n_token, n_atom),
        distogram
        if (distogram.shape[0] == n_token and distogram.shape[1] == n_token)
        else distogram[:n_token, :n_token],
    )


def _summarize(
    job: JobFeatures, coords: Array, confidence: ConfidencePredictions, distogram: Array, n_cycle: int
) -> tuple[SummaryConfidence, ...]:
    """Score each sample on the host, where the chain layout is plain data."""
    if confidence.plddt is None or confidence.pae is None or confidence.pde is None:
        raise ValueError("summaries need the pLDDT, PAE and PDE heads")
    f = job.features
    n_tok, n_atom = job.n_token, job.n_atom
    contact, coords_host, sample_scores = prepare_summary_inputs(
        distogram=distogram,
        plddt=confidence.plddt,
        pae=confidence.pae,
        pde=confidence.pde,
        coords=coords,
        asym_id=f["asym_id"][:n_tok],
        contact_mask=DISTOGRAM_BINS.centers() < CONTACT_THRESHOLD,
    )
    return tuple(
        summarize_sample(
            **sample_scores[i],
            contact_probs=contact,
            coords=coords_host[i],
            asym_id=f["asym_id"][:n_tok],
            has_frame=f["has_frame"][:n_tok],
            atom_to_token_idx=f["atom_to_token_idx"][:n_atom],
            is_ligand=f["is_ligand"][:n_atom],
            num_recycles=n_cycle,
        )
        for i in range(coords_host.shape[0])
    )


def _forward(
    model: Protenix,
    arrays: tuple[Any, ...],
    statics: dict[str, Any],
    *,
    n_token: int | None = None,
    n_atom: int | None = None,
    objective: OutputLoss | None = None,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[Any, Any, Any, SteeringReport | None]:
    """Trunk, sampler and confidence, as three compiled graphs run in order."""
    batch, k_trunk, k_sample = arrays
    params, _ = partition_params(model)
    trunk_stage, sample_stage, confidence_stage = _executables(model, arrays, statics)
    trunk, distogram = run_stage(
        "trunk", lambda: trunk_stage(params, batch, k_trunk), total=statics["n_cycle"], unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.protenix2.steering import SteeringAdapter, embed_inputs

        distribution = _distogram_distribution(distogram, token_mask=batch["token_mask"], asym_id=batch["asym_id"])
        embedded = embed_inputs(model, batch)
        adapter = SteeringAdapter(
            model,
            batch,
            distribution,
            statics["trimul_kernel"],
            statics["triatt_kernel"],
            statics["mc_dropout"],
            statics["msa_sampling"],
            statics["precision"],
            statics["padded"],
            embedded=embedded,
        )
        released, report = steer(adapter, adapter.state(trunk, distogram), objective, key=k_trunk, config=config)
        trunk, distogram = released.sampling_output_like(trunk), released.distribution.values
        if config.confidence_trunk == "steered":
            conf_trunk = trunk
        del adapter, embedded, released, distribution
    coords = run_stage(
        "diffusion",
        lambda: sample_stage(params, batch, trunk, k_sample),
        total=statics["sampler"].num_steps,
        unit="steps",
    )
    n_out = int(coords.shape[0])
    if _stream_confidence(int(batch["asym_id"].shape[0]), n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                part = confidence_stage(params, batch, conf_trunk, coords[i : i + 1])
                if n_token is not None and n_atom is not None:
                    part = _cut_confidence(part, n_token, n_atom)
                parts.append(jax.device_get(part))
                step(i + 1)

        def _cat_host(name: str) -> Array | None:
            vals = [getattr(p, name) for p in parts]
            if vals[0] is None:
                return None
            cat = np.concatenate([np.asarray(v) for v in vals], axis=0)
            cpus = jax.devices("cpu")
            return jax.device_put(cat, cpus[0]) if cpus else jnp.asarray(cat)

        confidence = ConfidencePredictions(
            plddt=_cat_host("plddt"),
            pae=_cat_host("pae"),
            pde=_cat_host("pde"),
            resolved=_cat_host("resolved"),
        )
    else:
        confidence = run_stage(
            "confidence", lambda: confidence_stage(params, batch, conf_trunk, coords), total=n_out, unit="samples"
        )
    return coords, confidence, distogram, report


# Above this token count, score multi-sample confidence one sample per call and move each sample's
# [N, N, 64] PAE/PDE logits off GPU before scoring the next sample.
STREAM_CONFIDENCE_ABOVE = 1536


def _stream_confidence(n_tokens: int, num_samples: int) -> bool:
    return num_samples > 1 and n_tokens > STREAM_CONFIDENCE_ABOVE


# Compiled stages by input signature. Shapes are job-specific, so a new job compiles; a repeat reuses these.
compilation_cache = StageCache()


def _executables(model: Protenix, arrays: tuple[Any, ...], statics: dict[str, Any]) -> tuple[Any, ...]:
    """The three stages for these inputs, compiled once per signature (the bound bodies under a trace)."""
    check_weight_precision(model, statics["precision"])
    return staged_executables(
        compilation_cache,
        model,
        arrays,
        statics,
        bind=_bind_stages,
        options=stage_compiler_options(3, autotune_all=statics["autotune_gemms"]),
        plan=_stage_args,
        token_count=arrays[0]["asym_id"].shape[0],
    )


def _stage_args(params: Any, arrays: tuple[Any, ...]) -> tuple[StageArgs, ...]:
    """Each stage's arguments from the output shapes of the stages before it."""
    batch, k_trunk, k_sample = arrays
    n_tokens = int(batch["asym_id"].shape[0])

    def conf_args(outs: Sequence[Any]) -> tuple[Any, ...]:
        coords_s = outs[1]
        if _stream_confidence(n_tokens, int(coords_s.shape[0])):
            coords_s = jax.ShapeDtypeStruct((1, *coords_s.shape[1:]), coords_s.dtype)
        return (params, batch, outs[0][0], coords_s)

    return (
        lambda outs: (params, batch, k_trunk),
        lambda outs: (params, batch, outs[0][0], k_sample),
        conf_args,
    )


def _bind_stages(static: Protenix, statics: Mapping[str, Any]) -> tuple[Callable[..., Any], ...]:
    sampler: SamplerConfig = statics["sampler"]
    kernels = {"trimul_kernel": statics["trimul_kernel"], "triatt_kernel": statics["triatt_kernel"]}
    dtype = precision_dtype(statics["precision"])

    padded: bool = statics["padded"]

    def trunk(params: Any, batch: Any, key: Any) -> tuple[TrunkOutputs, Array]:
        model = eqx.combine(params, static)
        draws = draw_trunk(
            key,
            model.config,
            batch["msa_row_mask"],
            n_cycle=statics["n_cycle"],
            mc_dropout=statics["mc_dropout"],
            msa_sampling=statics["msa_sampling"],
        )
        with autocast(dtype):
            out = model.embed_trunk(batch, draws, n_cycle=statics["n_cycle"], padded=padded, **kernels)
            # Return bfloat16 logits as float32 without losing precision.
            return out, model.distogram(out).astype(jnp.float32)

    def sample(params: Any, batch: Any, trunk: TrunkOutputs, key: Any) -> Array:
        model = eqx.combine(params, static)
        trunk = jax.tree.map(lambda a: a.astype(jnp.float32), trunk)
        with autocast(dtype):
            return model.sample_coordinates(batch, trunk, key=key, config=sampler, padded=padded)

    def confidence(params: Any, batch: Any, trunk: TrunkOutputs, coords: Array) -> ConfidencePredictions:
        model = eqx.combine(params, static)
        with autocast(dtype):
            return model.confidence(batch, trunk, coords, padded=padded, **kernels)

    return trunk, sample, confidence
