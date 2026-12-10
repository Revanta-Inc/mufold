from collections.abc import Mapping
from typing import Any, Unpack

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from mufold.alphabet import AMINO_ACIDS
from mufold.distributions import DistanceDistribution
from mufold.job import Job
from mufold.models.opendde.data.constants import GAP_RESTYPE, PROTEIN_ONE_TO_CCD, STD_RESIDUES
from mufold.models.opendde.data.constraints import DistanceConstraintLike, resolve_distance_constraint
from mufold.models.opendde.data.features import pad_features
from mufold.models.opendde.data.pipeline import JobFeatures, features_for_job
from mufold.models.opendde.model.opendde import OpenDDE
from mufold.models.opendde.model.structural import present_role_pairs
from mufold.models.opendde.summary import DISTOGRAM_BINS, BinSpec
from mufold.nn.alphafold3.confidence import ReducedAf3Confidence, cut_af3_confidence
from mufold.nn.alphafold3.heads import ConfidencePredictions
from mufold.nn.alphafold3.sampler import SamplerConfig
from mufold.nn.alphafold3.template import fold_template_slots, template_pair_features
from mufold.nn.atoms import token_atom_table
from mufold.nn.precision import resolve_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.options import (
    PredictionOptions,
    RandomKey,
    random_key,
    random_seed,
    resolve_triangle_kernels,
    sampling_config,
    should_keep_confidence_logits,
    validate_fold_options,
)
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    apply_af3_soft_msa,
    encode_soft_channels,
    inject_soft_sequence,
    prepare_soft_inputs,
    resolve_soft_rows,
)

# Atom-level features the diffusion branch reads, under the names it expects.
_ATOM_KEYS = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "d_lm",
    "v_lm",
)

_AA_COLUMNS = tuple(STD_RESIDUES[PROTEIN_ONE_TO_CCD[a]] for a in AMINO_ACIDS)
_NUM_RESTYPES = 32


class FoldOptions(PredictionOptions, total=False):
    """Common prediction controls plus the native sampler, padding, constraint, and compiler settings."""

    sampler: SamplerConfig | None
    autotune_gemms: bool
    distance_constraint: DistanceConstraintLike | None
    msa_sampling: bool
    msa_depth: int | None


def _to_stage_array(value: Any, dtype: Any = None, *, abstract: bool = False) -> Any:
    """Place ``value`` on device, or return its abstract ``ShapeDtypeStruct`` for shape-only precompile."""
    if not abstract:
        return jnp.asarray(value) if dtype is None else jnp.asarray(value, dtype)
    arr = np.asarray(value)
    target = arr.dtype if dtype is None else jnp.dtype(dtype)
    return jax.ShapeDtypeStruct(arr.shape, jax.dtypes.canonicalize_dtype(target))


def _as_jax(features: dict[str, np.ndarray], keys: tuple[str, ...], *, abstract: bool = False) -> dict[str, Any]:
    return {key: _to_stage_array(features[key], abstract=abstract) for key in keys if key in features}


def _msa_block(f: dict[str, np.ndarray], *, padded: bool = False, abstract: bool = False) -> dict[str, Any] | None:
    """The alignment features the trunk reads, or None when there is no MSA."""
    if "msa" not in f:
        return None
    msa = np.asarray(f["msa"])
    if msa.ndim == 3 and msa.shape[-1] == 32:
        msa_dev = (
            jax.ShapeDtypeStruct(msa.shape[:2], jnp.int8)
            if abstract
            else jnp.asarray(msa.argmax(axis=-1).astype(np.int8))
        )
    elif np.issubdtype(msa.dtype, np.integer):
        msa_dev = _to_stage_array(msa, np.int8, abstract=abstract)
    else:
        msa_dev = _to_stage_array(msa, jnp.float32, abstract=abstract)
    out: dict[str, Any] = {"msa": msa_dev}
    for key in ("has_deletion", "deletion_value"):
        if key in f:
            out[key] = _to_stage_array(f[key], jnp.float32, abstract=abstract)
    if padded and "msa_mask" in f:
        out["msa_mask"] = _to_stage_array(f["msa_mask"], np.uint8, abstract=abstract)
    return out


def _template_raw_slots(
    f: dict[str, Any], *, fold: bool = True, abstract: bool = False
) -> tuple[tuple[dict[str, Any], Any], Any] | None:
    """Compact raw template tensors ``((raw, valid), multiplicity)`` assembled per slot inside the trunk scan."""
    if "template_distogram" not in f:
        return None
    if fold:
        template_feats = {k: np.asarray(v) for k, v in f.items() if k.startswith("template_")}
        src, multiplicity = fold_template_slots(template_feats)
        mult_dev = _to_stage_array(multiplicity, jnp.float32, abstract=abstract)
    else:
        src = f
        mult_dev = (
            jax.ShapeDtypeStruct((len(f["template_aatype"]),), jnp.float32)
            if abstract
            else jnp.ones(len(f["template_aatype"]), jnp.float32)
        )
    dgram_np = np.asarray(src["template_distogram"])
    if abstract:
        dgram_dev = jax.ShapeDtypeStruct(dgram_np.shape, jnp.uint8)
    else:
        dgram_dev = (
            jnp.zeros(dgram_np.shape, jnp.uint8)
            if not dgram_np.any()
            else jnp.asarray(dgram_np.astype(np.uint8, copy=False))
        )
    pb_dev = _to_stage_array(src["template_pseudo_beta_mask"], jnp.float32, abstract=abstract)
    raw = {
        "template_distogram": dgram_dev,
        "template_pseudo_beta_mask": pb_dev,
        "template_aatype": _to_stage_array(src["template_aatype"], jnp.int32, abstract=abstract),
        "template_unit_vector": _to_stage_array(src["template_unit_vector"], jnp.float32, abstract=abstract),
        "template_backbone_frame_mask": _to_stage_array(
            src["template_backbone_frame_mask"], jnp.float32, abstract=abstract
        ),
    }
    if abstract:
        valid = jax.ShapeDtypeStruct(pb_dev.shape, jnp.float32)
    elif "token_mask" in f:
        tm = jnp.asarray(f["token_mask"], bool)
        pair_mask = (tm[:, None] & tm[None, :]).astype(jnp.float32)
        valid = pb_dev * pair_mask[None]
    else:
        valid = pb_dev
    return (raw, valid), mult_dev


def _template_slots(f: dict[str, Any], *, fold: bool = True) -> tuple[Array, Array] | None:
    """The template block (optionally folding identical slots) and each block's slot count."""
    if "template_distogram" not in f:
        return None
    token_mask = None if "token_mask" not in f else jnp.asarray(f["token_mask"], bool)
    if fold:
        template_feats = {k: np.asarray(v) for k, v in f.items() if k.startswith("template_")}
        folded, multiplicity = fold_template_slots(template_feats)
        block = _template_block(folded, token_mask=token_mask)
        assert block is not None
        return block, jnp.asarray(multiplicity)
    block = _template_block(f, token_mask=token_mask)
    assert block is not None
    return block, jnp.ones(block.shape[0], jnp.float32)


def _template_block(f: dict[str, Any], *, token_mask: Array | None = None) -> Float[Array, "n_templ n n 108"] | None:
    """Assemble per-template arrays into the embedder's concatenated block."""
    if "template_distogram" not in f:
        return None
    pair_mask = None if token_mask is None else (token_mask[:, None] & token_mask[None, :]).astype(jnp.float32)
    blocks = []
    for i in range(len(f["template_aatype"])):
        pb = jnp.asarray(f["template_pseudo_beta_mask"][i])
        valid = pb if pair_mask is None else pb * pair_mask
        blocks.append(
            template_pair_features(
                distogram=jnp.asarray(f["template_distogram"][i]),
                pseudo_beta_mask=pb,
                aatype=jnp.asarray(f["template_aatype"][i]),
                unit_vector=jnp.asarray(f["template_unit_vector"][i]),
                backbone_frame_mask=jnp.asarray(f["template_backbone_frame_mask"][i]),
                valid=valid,
            )
        )
    return jnp.stack(blocks)


def _distogram_distribution(values: Any, **metadata: Any) -> DistanceDistribution:
    spec = BinSpec(DISTOGRAM_BINS.min_bin, DISTOGRAM_BINS.max_bin, values.shape[-1])
    return DistanceDistribution(
        values,
        bins=spec.centers(),
        boundaries=np.linspace(spec.min_bin, spec.max_bin, spec.no_bins - 1, dtype=np.float32),
        **metadata,
    )


def _resolve_job(
    job: Job | JobFeatures,
    key: RandomKey,
    soft_inputs: SoftInputs | None = None,
    distance_constraint: DistanceConstraintLike | None = None,
) -> tuple[JobFeatures, PRNGKeyArray, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    resolved = random_key(key)
    if soft_inputs is not None:
        if isinstance(job, Job):
            k_feat, k_run = jax.random.split(resolved)
            rng = np.random.default_rng(random_seed(k_feat))
            prepared, rounded, probs_by_pos = prepare_soft_inputs(
                job,
                soft_inputs,
                lambda j: features_for_job(j, rng=rng, distance_constraint=distance_constraint),
            )
            return prepared, k_run, rounded, probs_by_pos
        prepared, rounded, probs_by_pos = prepare_soft_inputs(job, soft_inputs, features_for_job)
        if distance_constraint is not None:
            prepared = _attach_distance_constraint(prepared, distance_constraint)
        return prepared, resolved, rounded, probs_by_pos
    if isinstance(job, Job):
        k_feat, k_run = jax.random.split(resolved)
        prepared = features_for_job(
            job,
            rng=np.random.default_rng(random_seed(k_feat)),
            distance_constraint=distance_constraint,
        )
        return prepared, k_run, (), None
    if distance_constraint is not None:
        job = _attach_distance_constraint(job, distance_constraint)
    return job, resolved, (), None


def _attach_distance_constraint(job: JobFeatures, distance_constraint: DistanceConstraintLike) -> JobFeatures:
    tensor = resolve_distance_constraint(
        distance_constraint,
        job.atom_array,
        job.features["atom_to_token_idx"],
        job.n_token,
    )
    return JobFeatures(
        name=job.name,
        features={**job.features, "distance_constraint": tensor},
        atom_array=job.atom_array,
        components=job.components,
    )


def _apply_soft_inputs(
    job: JobFeatures,
    residue_batch: dict[str, Any],
    msa_block: dict[str, Any] | None,
    soft_inputs: SoftInputs,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    rows, probs = resolve_soft_rows(job, probs_by_pos)
    channels = encode_soft_channels(probs, soft_inputs, _AA_COLUMNS, _NUM_RESTYPES)

    res_out = dict(residue_batch)
    restype, _, _ = inject_soft_sequence(res_out["restype"], None, None, rows, channels)
    res_out["restype"] = restype

    if msa_block is None:
        # Native OpenDDE keeps profile all-zero when no MSA is supplied (matches OpenDDEDesignFeatures).
        return res_out, None

    msa_out = dict(msa_block)
    n_real_msa = (
        int(np.asarray(job.features["msa_row_mask"], dtype=bool).sum())
        if "msa_row_mask" in job.features
        else int(job.features["msa"].shape[0])
    )
    msa_oh, profile = apply_af3_soft_msa(
        job,
        msa_out["msa"],
        res_out["profile"],
        rows,
        channels.alignment,
        channels.profile,
        n_real_msa=max(n_real_msa, 1),
        gap_token=GAP_RESTYPE,
        vocab_size=_NUM_RESTYPES,
    )
    msa_out["msa"] = msa_oh
    res_out["profile"] = profile
    return res_out, msa_out


def _cut(
    coords: Array, confidence: ConfidencePredictions | ReducedAf3Confidence, distogram: Array, n_token: int, n_atom: int
) -> tuple[Array, ConfidencePredictions | ReducedAf3Confidence, Array]:
    """Trim padded outputs back to the job's real tokens and atoms (a no-op when unpadded)."""
    return (
        coords if coords.shape[1] == n_atom else coords[:, :n_atom],
        cut_af3_confidence(confidence, n_token, n_atom),
        distogram
        if (distogram.shape[0] == n_token and distogram.shape[1] == n_token)
        else distogram[:n_token, :n_token],
    )


def _prepare(
    model: OpenDDE,
    job: JobFeatures,
    key: RandomKey,
    *,
    probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
    abstract: bool = False,
    **options: Unpack[FoldOptions],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    validate_fold_options(options, FoldOptions)
    n_cycle = resolve_recycling_steps(options.get("recycling_steps"), default=model.config.n_cycle - 1) + 1
    key_arr = random_key(key)
    sampler = sampling_config(
        options.get("sampler") or SamplerConfig(),
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
    )
    trimul_kernel, triattn_kernel = resolve_triangle_kernels(options)
    keep_logits = should_keep_confidence_logits(options)
    precision = resolve_precision(options.get("precision"))
    pad_to = options.get("pad_to")
    f = job.features
    pre_padded = any(
        k in f and not bool(np.asarray(f[k], dtype=bool).all())
        for k in ("token_mask", "structural_token_mask", "atom_mask", "msa_row_mask", "msa_mask")
    )
    padded = pad_to is not None or pre_padded
    if pad_to is not None:
        # Compact 3D one-hot [S, N, 32] msa to 2D int8 before padding (128x smaller host & GPU buffers).
        if "msa" in f and np.asarray(f["msa"]).ndim == 3 and np.asarray(f["msa"]).shape[-1] == 32:
            f = {**f, "msa": np.asarray(f["msa"]).argmax(axis=-1).astype(np.int8)}
        structural_tokens = 2 * pad_to.tokens if pad_to.structural_tokens is None else pad_to.structural_tokens
        f = pad_features(
            f,
            tokens=pad_to.tokens,
            atoms=pad_to.atoms,
            structural_tokens=structural_tokens,
            msa_rows=pad_to.msa_rows,
            n_queries=model.config.n_queries,
            n_keys=model.config.n_keys,
        )
    n_token = len(f["token_index"])
    n_atom = len(f["ref_pos"])
    n_structural = len(f["structural_token_index"])
    asym_id = _to_stage_array(f["asym_id"], abstract=abstract)
    residue_index = _to_stage_array(f["residue_index"], abstract=abstract)
    entity_id = _to_stage_array(f["entity_id"], abstract=abstract)
    sym_id = _to_stage_array(f["sym_id"], abstract=abstract)
    cyclic_period = _to_stage_array(f["cyclic_period"], jnp.int32, abstract=abstract) if "cyclic_period" in f else None
    parent_idx = _to_stage_array(f["parent_residue_idx"], abstract=abstract)
    atom_mask = np.asarray(f["atom_mask"], dtype=bool) if "atom_mask" in f else np.ones(n_atom, dtype=bool)
    width = model.config.max_atoms_per_token if padded else None
    residue_batch: dict[str, Any] = {
        **_as_jax(f, _ATOM_KEYS, abstract=abstract),
        "atom_to_token_idx": _to_stage_array(f["atom_to_token_idx"], abstract=abstract),
        "restype": _to_stage_array(f["restype"], jnp.float32, abstract=abstract),
        "profile": _to_stage_array(f["profile"], abstract=abstract),
        "deletion_mean": _to_stage_array(f["deletion_mean"], abstract=abstract),
        "token_bonds": _to_stage_array(f["token_bonds"], abstract=abstract),
        "asym_id": asym_id,
        "residue_index": residue_index,
        "entity_id": entity_id,
        "token_index": _to_stage_array(f["token_index"], abstract=abstract),
        "sym_id": sym_id,
    }
    if cyclic_period is not None:
        residue_batch["cyclic_period"] = cyclic_period
    if "distance_constraint" in f:
        if model.constraint_embedder is None:
            raise ValueError("distance_constraint needs a model with the constraint embedder (opendde_v2)")
        residue_batch["distance_constraint"] = _to_stage_array(f["distance_constraint"], jnp.float32, abstract=abstract)
    if padded:
        residue_batch["token_mask"] = (
            _to_stage_array(f["token_mask"], bool, abstract=abstract)
            if "token_mask" in f
            else (jax.ShapeDtypeStruct((n_token,), jnp.bool_) if abstract else jnp.ones(n_token, bool))
        )
        residue_batch["atom_mask"] = _to_stage_array(atom_mask, bool, abstract=abstract)
    structural = {
        "parent_residue_idx": parent_idx,
        "subtoken_role_id": _to_stage_array(f["subtoken_role_id"], abstract=abstract),
        "asym_id": asym_id,
        "structural_polymer_type": _to_stage_array(f["structural_polymer_type"], abstract=abstract),
        "prev_parent_residue_idx": _to_stage_array(f["prev_parent_residue_idx"], abstract=abstract),
        "next_parent_residue_idx": _to_stage_array(f["next_parent_residue_idx"], abstract=abstract),
    }
    if padded:
        structural["token_mask"] = (
            _to_stage_array(f["structural_token_mask"], bool, abstract=abstract)
            if "structural_token_mask" in f
            else (jax.ShapeDtypeStruct((n_structural,), jnp.bool_) if abstract else jnp.ones(n_structural, bool))
        )
    # On the structural axis the relative position encoding is indexed by each
    # subtoken's parent residue, so twins of one residue stay adjacent.
    structural_batch: dict[str, Any] = {
        **_as_jax(f, _ATOM_KEYS, abstract=abstract),
        "atom_to_token_idx": _to_stage_array(f["atom_to_structural_token_idx"], abstract=abstract),
        "asym_id": jax.ShapeDtypeStruct((n_structural,), asym_id.dtype) if abstract else asym_id[parent_idx],
        "residue_index": (
            jax.ShapeDtypeStruct((n_structural,), residue_index.dtype) if abstract else residue_index[parent_idx]
        ),
        "entity_id": jax.ShapeDtypeStruct((n_structural,), entity_id.dtype) if abstract else entity_id[parent_idx],
        "token_index": _to_stage_array(f["structural_token_index"], abstract=abstract),
        "sym_id": jax.ShapeDtypeStruct((n_structural,), sym_id.dtype) if abstract else sym_id[parent_idx],
    }
    if cyclic_period is not None:
        structural_batch["cyclic_period"] = (
            jax.ShapeDtypeStruct((n_structural,), cyclic_period.dtype) if abstract else cyclic_period[parent_idx]
        )
    if padded:
        structural_batch["atom_mask"] = _to_stage_array(atom_mask, bool, abstract=abstract)
    try:
        s_idx, s_mask = token_atom_table(
            np.asarray(f["atom_to_structural_token_idx"]), atom_mask, n_structural, width=width
        )
    except ValueError:
        pass
    else:
        structural_batch["token_atom_index"] = _to_stage_array(s_idx, abstract=abstract)
        structural_batch["token_atom_mask"] = _to_stage_array(s_mask, abstract=abstract)
    rep_atoms = np.flatnonzero(f["distogram_rep_atom_mask"])
    if len(rep_atoms) < n_token:
        rep_atoms = np.pad(rep_atoms, (0, n_token - len(rep_atoms)), constant_values=n_atom - 1)
    n_roles = model.structural_token_expander.n_roles
    role_pairs = tuple(range(n_roles * n_roles)) if padded else present_role_pairs(f["subtoken_role_id"], n_roles)
    msa_block = _msa_block(f, padded=padded, abstract=abstract)
    soft_inputs = options.get("soft_inputs")
    if soft_inputs is not None and probs_by_pos is not None:
        if abstract:
            if msa_block is not None:
                msa_block = {
                    **msa_block,
                    "msa": jax.ShapeDtypeStruct((*msa_block["msa"].shape[:2], _NUM_RESTYPES), jnp.float32),
                }
        else:
            residue_batch, msa_block = _apply_soft_inputs(job, residue_batch, msa_block, soft_inputs, probs_by_pos)
    arrays = (
        residue_batch,
        structural,
        structural_batch,
        msa_block,
        _template_raw_slots(f, fold=not padded, abstract=abstract),
        _to_stage_array(rep_atoms, abstract=abstract),
        _to_stage_array(f["atom_to_tokatom_idx"], abstract=abstract),
        jax.ShapeDtypeStruct(key_arr.shape, key_arr.dtype) if abstract else key_arr,
    )
    msa_depth = options.get("msa_depth")
    if msa_depth is not None and (not isinstance(msa_depth, int) or isinstance(msa_depth, bool) or msa_depth < 1):
        raise ValueError("msa_depth must be a positive integer")
    statics = {
        "n_token": n_token,
        "n_cycle": n_cycle,
        "sampler": sampler,
        "role_pairs": role_pairs,
        "trimul_kernel": trimul_kernel,
        "triattn_kernel": triattn_kernel,
        "precision": precision,
        "msa_sampling": options.get("msa_sampling", True),
        "msa_depth": msa_depth,
        "keep_logits": keep_logits,
    }
    return arrays, statics
