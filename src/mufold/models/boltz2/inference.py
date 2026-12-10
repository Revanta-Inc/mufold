from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from tensorferry import Pending, join
from tensorferry.cache import CacheLike

from mufold.alphabet import AMINO_ACIDS
from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.design.structure import OutputLoss
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.boltz2._inference_stages import (
    OFFLOAD_DISTOGRAM_ABOVE as OFFLOAD_DISTOGRAM_ABOVE,
)
from mufold.models.boltz2._inference_stages import (
    OFFLOAD_TRUNK_Z_ABOVE as OFFLOAD_TRUNK_Z_ABOVE,
)
from mufold.models.boltz2._inference_stages import (
    STREAM_CONFIDENCE_ABOVE as STREAM_CONFIDENCE_ABOVE,
)
from mufold.models.boltz2._inference_stages import (
    STREAM_SINGLE_CONFIDENCE_ABOVE as STREAM_SINGLE_CONFIDENCE_ABOVE,
)
from mufold.models.boltz2._inference_stages import (
    _bfactor,
    _compact_index_matrices,
    _compiled,
    _device_feats,
    _offload_distogram,
    _offload_trunk_z,
    _Plan,
    _stream_confidence,
    _trim,
    compilation_cache,
)
from mufold.models.boltz2.config import (
    AFFINITY_INFERENCE,
    InferenceConfig,
    boltz2_affinity,
    boltz2_conf,
)
from mufold.models.boltz2.data import const
from mufold.models.boltz2.data.constraints import Affinity, Constraint
from mufold.models.boltz2.data.features import JobFeatures, affinity_features, features_for_job, pad_features
from mufold.models.boltz2.data.templates import Template as BoltzTemplate
from mufold.models.boltz2.metrics import (
    confidence_features,
    confidence_score,
    confidence_summary,
    distogram_contact_probs,
    rank_samples,
)
from mufold.models.boltz2.model.boltz2 import Boltz2, block_lists
from mufold.models.boltz2.model.encoders import token_atom_features
from mufold.models.boltz2.model.trunk import has_templates
from mufold.models.boltz2.potentials.steering import build_steering
from mufold.nn.kernels import TriangleKernelSpec
from mufold.nn.precision import Precision, resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import partition_params, to_host_numpy, to_jax_arrays
from mufold.options import (
    PredictionOptions,
    RandomKey,
    pack_triangle_kernel,
    random_key,
    random_seed,
    sampling_config,
    should_keep_confidence_logits,
    validate_fold_options,
)
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage, stage_scope
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    inject_soft_sequence,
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
from mufold.weights import checkpoint_path
from mufold.weights import path as weights_path

if TYPE_CHECKING:
    from mufold.models.boltz2.data.msa import ChainMSA

__all__ = [
    "FoldOptions",
    "PadTo",
    "Prediction",
    "compilation_cache",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "steered_predict",
]


class FoldOptions(PredictionOptions, total=False):
    """Shared prediction options plus Boltz-2 configuration, constraints, templates, MSAs, and affinity."""

    cfg: InferenceConfig | None
    constraints: Sequence[Constraint]
    templates: Sequence[BoltzTemplate]
    affinity: Affinity | str | None
    method: str | None
    msas: "Mapping[str, ChainMSA] | None"
    use_potentials: bool
    affinity_model: Boltz2 | Pending[Boltz2] | None
    affinity_cfg: InferenceConfig | None
    zero_deletions: bool
    reference_gradients: bool


@dataclass
class Prediction(RankedPrediction):
    job: JobFeatures
    coords: np.ndarray  # [samples, n_atoms, 3], padding atoms removed
    confidence: ConfidenceOutputs  # per-sample, real tokens only
    ranking: np.ndarray  # sample indices, best first
    distogram_logits: np.ndarray  # [n_tokens, n_tokens, 64], float32
    pbfactor: np.ndarray | None = None
    affinity: dict[str, float] | None = None
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def distogram_distribution(self) -> DistanceDistribution:
        return _distogram_distribution(
            self.distogram_logits,
            token_mask=self.job.token_mask[self.job.token_mask],
            token_index=self.job.token_index,
            atom_token=self.job.atom_token[self.job.atom_mask],
            asym_id=self.job.asym_id,
        )

    def samples(self) -> list[Sample]:
        """Every sample in the form all ports share (`mufold.prediction`), in sampling order."""
        conf = self.confidence
        chain_ids = np.unique(self.job.asym_id)
        summary_inputs: dict[str, Any] = {
            "confidence_score": conf.ranking_score,
            "ptm": conf.ptm,
            "iptm": conf.iptm,
            "pair_chains_iptm": conf.chain_pair_iptm,
            **conf.extra,
        }
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=self.coords[i],
                atom_token=self.job.atom_token[self.job.atom_mask],
                token_mol_type=self.job.token_mol_type,
                plddt_token=np.asarray(conf.plddt_token[i], dtype=np.float32),
                pae=None if conf.pae is None else np.asarray(conf.pae[i], dtype=np.float32),
                ptm=None if conf.ptm is None else float(conf.ptm[i]),
                iptm=None if conf.iptm is None else float(conf.iptm[i]),
                pde=None if conf.pde is None else np.asarray(conf.pde[i], dtype=np.float32),
                ranking_score=None if conf.ranking_score is None else float(conf.ranking_score[i]),
                summary=confidence_summary(summary_inputs, i, chain_ids),
                components=self.job.components,
            )
            for i in range(len(self.coords))
        ]

    @property
    def metadata(self) -> dict[str, Any]:
        base = None if self.affinity is None else {"affinity": self.affinity}
        return rounded_metadata(self.rounded_residues, base)


def load_model(
    weights: str | Path | None = None,
    *,
    affinity: bool = False,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[Boltz2]:
    weights = weights if weights is not None else weights_path("boltz2")
    cfg = boltz2_affinity() if affinity else boltz2_conf()
    shape = eqx.filter_eval_shape(Boltz2, cfg, key=jax.random.key(0))
    source: Any = checkpoint_path(weights, "boltz2", "boltz2_conf.safetensors.index.json")
    ignore: Any = ()
    if affinity:
        source = [source, join(weights, "boltz2_affinity.safetensors")]
        ignore = _unused_by_affinity
    prep = load_prepare(prepare, stacked=stacked, precision=precision)
    return load_weights_async(shape, source, prepare=prep, ignore=ignore, cache=cache)


def _unused_by_affinity(key: str) -> bool:
    return key.startswith(("template_module.", "bfactor_module."))


def prepare(model: Boltz2, *, dtype: Any = None) -> Boltz2:
    """Every scanned block list held as one stacked view, optionally pre-casting bf16 projections."""
    return prepare_model(model, block_lists, pack=True, dtype=dtype)


_AA_COLUMNS = tuple(const.token_ids[const.prot_letter_to_token[a]] for a in AMINO_ACIDS)


def _apply_soft_features(
    built: JobFeatures,
    feats_np: dict[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
    *,
    rows: np.ndarray | None = None,
    probs: Any = None,
    abstract: bool = False,
) -> dict[str, Any]:
    if rows is None or probs is None:
        rows, probs = resolve_soft_rows(built, probs_by_pos)
    out = dict(feats_np)
    if abstract:
        dtype = np.dtype(probs.dtype)
        out["res_type"] = jax.ShapeDtypeStruct(feats_np["res_type"].shape, dtype)
        out["msa_probabilities"] = jax.ShapeDtypeStruct((*feats_np["msa"].shape, const.num_tokens), dtype)
        out["profile"] = jax.ShapeDtypeStruct(feats_np["profile"].shape, dtype)
        if "profile_affinity" in out:
            out["profile_affinity"] = jax.ShapeDtypeStruct(feats_np["profile_affinity"].shape, dtype)
        return out
    channels = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, const.num_tokens)
    msa_mask = feats_np.get("msa_mask")
    denom = (
        jnp.maximum(jnp.asarray(msa_mask, dtype=jnp.float32)[:, rows].sum(axis=0), 1.0)
        if msa_mask is not None
        else max(int(built.features["msa"].shape[0]), 1)
    )
    res_type, msa_probs, profile = inject_soft_sequence(
        feats_np["res_type"],
        feats_np["msa"],
        feats_np["profile"],
        rows,
        channels,
        denom=denom,
    )
    out["res_type"] = res_type
    out["msa_probabilities"] = msa_probs
    out["profile"] = profile
    if "profile_affinity" in out:
        out["profile_affinity"] = (
            jnp.asarray(out["profile_affinity"], dtype=channels.profile.dtype).at[rows].set(channels.profile)
        )
    return out


def _apply_soft_to_affinity(
    built: JobFeatures,
    aff_feats: dict[str, Any],
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> dict[str, Any]:
    chain_name = {c.asym_id: c.name for c in built.target.chains}
    asym_id = np.asarray(aff_feats["asym_id"])
    res_id = np.asarray(aff_feats["residue_index"]) + 1
    mol_type = np.asarray(aff_feats["mol_type"])
    rows_list, probs_list = [], []
    for i, (aid, rid, mt) in enumerate(zip(asym_id, res_id, mol_type, strict=True)):
        if int(mt) != const.chain_type_ids["PROTEIN"]:
            continue
        p = probs_by_pos.get((chain_name.get(int(aid), ""), int(rid)))
        if p is not None:
            rows_list.append(i)
            probs_list.append(p)
    if not rows_list:
        return aff_feats
    return _apply_soft_features(
        built,
        aff_feats,
        soft_inputs,
        probs_by_pos,
        rows=np.asarray(rows_list, dtype=np.int32),
        probs=jnp.stack(probs_list),
    )


def _prepare_job(
    job: Job | JobFeatures,
    *,
    constraints: Sequence[Constraint],
    templates: Sequence[BoltzTemplate],
    affinity: Affinity | str | None,
    method: str | None,
    msas: "Mapping[str, ChainMSA] | None",
    seed: int,
    zero_deletions: bool,
    pad_to: PadTo | None,
    soft_inputs: SoftInputs | None = None,
    abstract: bool = False,
) -> tuple[JobFeatures, dict[str, np.ndarray], tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    """Return ``(unpadded_job, pass_features, rounded_residues, probs_by_pos)`` without retaining padded buffers."""
    if isinstance(job, JobFeatures) and (
        constraints or templates or affinity is not None or method is not None or msas is not None or zero_deletions
    ):
        raise TypeError(
            "featurization options (constraints, templates, affinity, method, msas, zero_deletions) "
            "cannot be passed alongside a pre-featurized JobFeatures"
        )

    def _featurize(j: Job) -> JobFeatures:
        return features_for_job(
            j,
            constraints=constraints,
            templates=templates,
            affinity=affinity,
            method=method,
            msas=msas,
            seed=seed,
            zero_deletions=zero_deletions,
        )

    rounded: tuple[RoundedResidue, ...] = ()
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None = None
    if soft_inputs is not None:
        built, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, _featurize)
    elif isinstance(job, JobFeatures):
        built = job
    else:
        built = _featurize(job)

    if pad_to is None:
        feats_np = built.features
    else:
        compact = _compact_index_matrices(built.features)
        feats_np = pad_features(
            compact,
            max_tokens=pad_to.tokens,
            max_atoms=pad_to.atoms,
            max_msa_rows=pad_to.msa_rows,
        )
    if soft_inputs is not None and probs_by_pos is not None:
        feats_np = _apply_soft_features(built, feats_np, soft_inputs, probs_by_pos, abstract=abstract)
    return built, feats_np, rounded, probs_by_pos


def _pass_inputs(
    shape: Boltz2,
    feats_np: dict[str, Any],
    cfg: InferenceConfig,
    *,
    kernel: TriangleKernelSpec,
    precision: Precision,
    keep_confidence_logits: bool = False,
    reference_gradients: bool = False,
    masked_centering: bool = False,
    padded: bool = True,
    num_chains: int | None = None,
    token_atom_width: int | None = None,
    abstract: bool = False,
) -> tuple[dict[str, Any], Any, _Plan]:
    check_weight_precision(shape, precision)
    merged = (
        feats_np
        | confidence_features(feats_np, num_chains=num_chains)
        | token_atom_features(feats_np, width=token_atom_width)
    )
    steering = build_steering(merged, cfg.steering, cfg.sampling_steps, reference_gradients=reference_gradients)
    num_samples = cfg.diffusion_samples * steering.particles_per_sample
    plan = _Plan(
        recycling_steps=cfg.recycling_steps,
        sampling_steps=cfg.sampling_steps,
        num_samples=num_samples,
        templates=shape.template_module is not None and has_templates(merged),
        kernel=kernel,
        precision=precision,
        keep_confidence_logits=keep_confidence_logits,
        masked_centering=masked_centering,
        padded=padded,
    )
    return _device_feats(merged, abstract=abstract), steering, plan


def _run_pass(
    model: Boltz2 | Pending[Boltz2],
    feats_np: dict[str, Any],
    cfg: InferenceConfig,
    *,
    key: jax.Array,
    kernel: TriangleKernelSpec,
    precision: Precision,
    keep_confidence_logits: bool = False,
    reference_gradients: bool = False,
    with_affinity: bool = False,
    masked_centering: bool = False,
    padded: bool = True,
    num_chains: int | None = None,
    token_atom_width: int | None = None,
    n_token: int | None = None,
    n_atom: int | None = None,
    release_feats: bool = False,
    objective: OutputLoss | None = None,
    steering_config: SteeringConfig = DEFAULT_STEERING_CONFIG,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray | None, dict | None, np.ndarray, SteeringReport | None]:
    loading = isinstance(model, Pending)
    shape = model.shape if loading else model
    feats, steering, plan = _pass_inputs(
        shape,
        feats_np,
        cfg,
        kernel=kernel,
        precision=precision,
        keep_confidence_logits=keep_confidence_logits,
        reference_gradients=reference_gradients,
        masked_centering=masked_centering,
        padded=padded,
        num_chains=num_chains,
        token_atom_width=token_atom_width,
    )
    if release_feats:
        feats_np.clear()
    del feats_np
    _, s_params, stages = _compiled(shape, feats, steering, plan, cfg, key, with_affinity=with_affinity)
    network = model.result() if loading else model
    params = partition_params(network)[0]
    trunk_fn, sampler_fn, conf_fn = stages[:3]
    n_tokens = int(feats["token_pad_mask"].shape[0])
    offload_disto = _offload_distogram(n_tokens)
    trunk, pbfactor, contact_probs = run_stage(
        "trunk", lambda: trunk_fn(params, feats), total=plan.recycling_steps + 1, unit="passes"
    )
    conf_trunk = trunk
    report = None
    if objective is not None:
        from mufold.models.boltz2.steering import SteeringAdapter, embed_inputs

        trunk = to_jax_arrays(trunk)
        distribution = _distogram_distribution(
            trunk.pdistogram, token_mask=feats["token_pad_mask"], asym_id=feats["asym_id"]
        )
        embedded = embed_inputs(
            network, feats, precision, s_inputs=trunk.s_inputs, return_relpos=trunk.relpos is not None
        )
        adapter = SteeringAdapter(
            network, feats, distribution, plan.kernel, plan.templates, precision, plan.padded, embedded=embedded
        )
        released, report = steer(adapter, adapter.state(trunk), objective, key=key, config=steering_config)
        trunk = released.sampling_output_like(trunk)
        if steering_config.confidence_trunk == "steered":
            conf_trunk = trunk
            if offload_disto:
                contact_probs = distogram_contact_probs(conf_trunk.pdistogram)
        del adapter, embedded, released, distribution
        pbfactor = _bfactor(network, trunk, precision)
    distogram_host: np.ndarray | None = None
    if offload_disto:
        disto = trunk.pdistogram
        if n_token is not None:
            disto = disto[:n_token, :n_token]
        distogram_host = np.asarray(to_host_numpy(disto), dtype=np.float32)
        empty_disto = jnp.empty((0,), trunk.pdistogram.dtype)
        if conf_trunk is trunk:
            trunk = trunk._replace(pdistogram=empty_disto)
            conf_trunk = trunk
        else:
            trunk = trunk._replace(pdistogram=empty_disto)
            conf_trunk = conf_trunk._replace(pdistogram=empty_disto)
    pdistogram_ref = None if distogram_host is not None else trunk.pdistogram
    offload_z = not with_affinity and _offload_trunk_z(n_tokens)
    conf_z_host: np.ndarray | None = None
    conf_shell: Any = None
    if offload_z:
        conf_z_host = np.asarray(to_host_numpy(conf_trunk.z))
        conf_shell = conf_trunk._replace(z=jnp.empty((0,), conf_trunk.z.dtype))
        conf_trunk = None

    def _run_diffusion() -> jax.Array:
        nonlocal trunk
        consume = getattr(sampler_fn, "call_consuming", None)
        if offload_z and consume is not None:
            sampler_args = [params, feats, trunk, key, s_params]
            trunk = None
            return consume(sampler_args)
        out = sampler_fn(params, feats, trunk, key, s_params)
        if offload_z:
            trunk = None
        return out

    coords = run_stage(
        "diffusion",
        _run_diffusion,
        total=plan.sampling_steps,
        unit="steps",
    )
    if conf_z_host is not None:
        assert conf_shell is not None
        conf_trunk = conf_shell._replace(z=jnp.asarray(conf_z_host))
        conf_shell = None
        del conf_z_host
    n_out = int(coords.shape[0])
    # Trim padded axes on-device before D2H so padded host arrays are never allocated or pinned by views.
    if _stream_confidence(n_tokens, n_out):
        parts = []
        with stage_scope("confidence", total=n_out, unit="samples") as step:
            for i in range(n_out):
                coords_i = coords[i : i + 1]
                consume = getattr(conf_fn, "call_consuming", None)
                if not with_affinity and i == n_out - 1 and consume is not None:
                    conf_trunk_i = conf_trunk
                    conf_args = [params, feats, conf_trunk_i, coords_i, contact_probs]
                    trunk = conf_trunk = conf_trunk_i = None
                    part = consume(conf_args)
                else:
                    part = conf_fn(params, feats, conf_trunk, coords_i, contact_probs)
                if n_token is not None:
                    part = _trim(part, n_token)
                parts.append(to_host_numpy(part))
                step(i + 1)
        conf_np = {k: np.concatenate([np.asarray(p[k]) for p in parts], axis=0) for k in parts[0]}
        conf_iptm = jnp.asarray(conf_np["iptm"])
    else:

        def _run_confidence() -> dict[str, Any]:
            nonlocal trunk, conf_trunk
            consume = getattr(conf_fn, "call_consuming", None)
            if not with_affinity and consume is not None:
                conf_trunk_i = conf_trunk
                conf_args = [params, feats, conf_trunk_i, coords, contact_probs]
                trunk = conf_trunk = conf_trunk_i = None
                return consume(conf_args)
            return conf_fn(params, feats, conf_trunk, coords, contact_probs)

        conf = run_stage(
            "confidence",
            _run_confidence,
            total=n_out,
            unit="samples",
        )
        conf_iptm = conf["iptm"]
        if n_token is not None:
            conf = _trim(conf, n_token)
        conf_np = {k: np.asarray(v) for k, v in to_host_numpy(conf).items()}
    aff = None
    if with_affinity:
        aff = run_stage("affinity", stages[3], params, feats, trunk, coords, conf_iptm)
        aff = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in to_host_numpy(aff).items()}
    coords_out = coords if n_atom is None else coords[:, :n_atom]
    pbfactor_out = pbfactor if (pbfactor is None or n_token is None) else pbfactor[:n_token]
    if distogram_host is None:
        assert pdistogram_ref is not None
        distogram = pdistogram_ref
        if n_token is not None:
            distogram = distogram[:n_token, :n_token]
        distogram_host = np.asarray(to_host_numpy(distogram), dtype=np.float32)
    pdistogram_ref = None
    return (
        conf_np,
        np.asarray(to_host_numpy(coords_out)),
        None if pbfactor_out is None else np.asarray(to_host_numpy(pbfactor_out)),
        aff,
        distogram_host,
        report,
    )


def precompile(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the structure stages :func:`predict` will need for `job`, without running them."""
    validate_fold_options(options, FoldOptions)
    cfg = sampling_config(
        options.get("cfg") or InferenceConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
        steps="sampling_steps",
        samples="diffusion_samples",
    )
    cfg = replace(
        cfg,
        recycling_steps=resolve_recycling_steps(options.get("recycling_steps"), default=cfg.recycling_steps),
    )
    if options.get("use_potentials", False):
        cfg = replace(
            cfg,
            steering=replace(cfg.steering, fk_steering=True, physical_guidance_update=True),
        )
    resolved_key = random_key(key)
    kernel = pack_triangle_kernel(options)
    precision = resolve_precision(options.get("precision"))
    keep_logits = should_keep_confidence_logits(options)
    pad_to = options.get("pad_to")
    k_feat, k_struct, _, _ = jax.random.split(resolved_key, 4)
    built, feats_np, _, _ = _prepare_job(
        job,
        constraints=options.get("constraints") or (),
        templates=options.get("templates") or (),
        affinity=options.get("affinity"),
        method=options.get("method"),
        msas=options.get("msas"),
        seed=random_seed(k_feat),
        zero_deletions=bool(options.get("zero_deletions", False)),
        pad_to=pad_to,
        soft_inputs=options.get("soft_inputs"),
        abstract=True,
    )
    shape = model.shape if isinstance(model, Pending) else model
    feats, steering, plan = _pass_inputs(
        shape,
        feats_np,
        cfg,
        kernel=kernel,
        precision=precision,
        keep_confidence_logits=keep_logits,
        reference_gradients=bool(options.get("reference_gradients", False)),
        masked_centering=pad_to is not None and pad_to.masked_centering,
        padded=pad_to is not None or not bool(built.token_mask.all()),
        num_chains=None if pad_to is None else pad_to.chains,
        token_atom_width=None if pad_to is None else pad_to.token_atoms,
        abstract=True,
    )
    del feats_np
    _compiled(shape, feats, steering, plan, cfg, k_struct, with_affinity=False)


def predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """Featurization overlaps pending weight loads. The affinity pass uses its own fixed-size crop."""
    return _predict(model, job, key=key, **options)[0]


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    k = values.shape[-1]
    return DistanceDistribution(
        values,
        bins=np.linspace(2.0, 22.0, k, dtype=np.float32),
        boundaries=np.linspace(2.0, 22.0, k - 1, dtype=np.float32),
        **metadata,
    )


def steered_predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    objective: OutputLoss,
    key: RandomKey = 0,
    config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport]:
    if config.steps == 0:
        result = predict(model, job, key=key, **options)
        return result, sampled_report(result, bypass_report(objective, result.distogram_distribution))
    result, report = _predict(model, job, key=key, objective=objective, steering_config=config, **options)
    assert report is not None
    return result, sampled_report(result, report)


def _predict(
    model: Boltz2 | Pending[Boltz2],
    job: Job | JobFeatures,
    *,
    key: RandomKey = 0,
    objective: OutputLoss | None = None,
    steering_config: SteeringConfig = DEFAULT_STEERING_CONFIG,
    **options: Unpack[FoldOptions],
) -> tuple[Prediction, SteeringReport | None]:
    validate_fold_options(options, FoldOptions)
    cfg = sampling_config(
        options.get("cfg") or InferenceConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
        steps="sampling_steps",
        samples="diffusion_samples",
    )
    cfg = replace(
        cfg,
        recycling_steps=resolve_recycling_steps(options.get("recycling_steps"), default=cfg.recycling_steps),
    )
    resolved_key = random_key(key)
    kernel = pack_triangle_kernel(options)
    precision = resolve_precision(options.get("precision"))
    keep_logits = should_keep_confidence_logits(options)
    pad_to = options.get("pad_to")
    soft_inputs = options.get("soft_inputs")
    k_feat, k_struct, k_aff_feat, k_aff = jax.random.split(resolved_key, 4)
    seed = random_seed(k_feat)
    built, feats_np, rounded, probs_by_pos = _prepare_job(
        job,
        constraints=options.get("constraints") or (),
        templates=options.get("templates") or (),
        affinity=options.get("affinity"),
        method=options.get("method"),
        msas=options.get("msas"),
        seed=seed,
        zero_deletions=bool(options.get("zero_deletions", False)),
        pad_to=pad_to,
        soft_inputs=soft_inputs,
    )
    target = built.target
    if options.get("use_potentials", False):
        cfg = replace(
            cfg,
            steering=replace(cfg.steering, fk_steering=True, physical_guidance_update=True),
        )
    conf, coords, pbfactor, _, distogram, report = _run_pass(
        model,
        feats_np,
        cfg,
        key=k_struct,
        kernel=kernel,
        precision=precision,
        keep_confidence_logits=keep_logits,
        reference_gradients=bool(options.get("reference_gradients", False)),
        masked_centering=pad_to is not None and pad_to.masked_centering,
        padded=pad_to is not None or not bool(built.token_mask.all()),
        num_chains=None if pad_to is None else pad_to.chains,
        token_atom_width=None if pad_to is None else pad_to.token_atoms,
        n_token=built.n_token,
        n_atom=built.n_atom,
        release_feats=feats_np is not built.features,
        objective=objective,
        steering_config=steering_config,
    )
    del feats_np
    score = confidence_score(conf["complex_plddt"], conf["iptm"], conf["ptm"])
    ranking = rank_samples(score)
    n_chains = int(np.unique(built.asym_id).size)
    extra = {
        k: conf[k]
        for k in (
            "ligand_iptm",
            "protein_iptm",
            "complex_plddt",
            "complex_iplddt",
            "complex_pde",
            "complex_ipde",
        )
        if k in conf
    }
    chain_pair_iptm = np.asarray(conf["pair_chains_iptm"], dtype=np.float32)[:, :n_chains, :n_chains]
    confidence_out = ConfidenceOutputs(
        plddt_token=np.asarray(conf["plddt"], dtype=np.float32),
        plddt_atom=None,
        plddt_logits=conf.get("plddt_logits"),
        pae=np.asarray(conf["pae"], dtype=np.float32),
        pae_logits=conf.get("pae_logits"),
        pde=np.asarray(conf["pde"], dtype=np.float32),
        pde_logits=conf.get("pde_logits"),
        resolved_logits=conf.get("resolved_logits"),
        ptm=np.asarray(conf["ptm"], dtype=np.float32),
        iptm=np.asarray(conf["iptm"], dtype=np.float32),
        ranking_score=score,
        chain_ptm=np.diagonal(chain_pair_iptm, axis1=-2, axis2=-1).copy(),
        chain_pair_iptm=chain_pair_iptm,
        extra=extra,
    )
    result = Prediction(
        job=built,
        coords=coords,
        confidence=confidence_out,
        ranking=ranking,
        distogram_logits=distogram,
        pbfactor=pbfactor,
        rounded_residues=rounded,
    )
    affinity_model = options.get("affinity_model")
    if affinity_model is None or target.affinity is None:
        return result, report

    aff_cfg = options.get("affinity_cfg") or AFFINITY_INFERENCE
    aff_seed = random_seed(k_aff_feat)
    aff_feats = affinity_features(
        target,
        result.coords[ranking[0]],
        msas=built.msas,
        seed=aff_seed,
        zero_deletions=built.zero_deletions,
    )
    if soft_inputs is not None and probs_by_pos is not None:
        aff_feats = _apply_soft_to_affinity(built, aff_feats, soft_inputs, probs_by_pos)
    _, _, _, affinity_out, _, _ = _run_pass(
        affinity_model,
        aff_feats,
        aff_cfg,
        key=k_aff,
        kernel=kernel,
        precision=precision,
        with_affinity=True,
    )
    return replace(result, affinity=affinity_out), report
