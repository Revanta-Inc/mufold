import copy
import dataclasses
import functools
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tensorferry.jax as tfj
from biotite.structure import AtomArray, get_residue_starts
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.cif import cif_file
from mufold.convert.load import default_backend
from mufold.distributions import DistanceDistribution
from mufold.job import Job, resolved_chain_ids
from mufold.models.alphafold2.common import residue_constants
from mufold.models.alphafold2.confidence import get_confidence_metrics, predicted_tm_score
from mufold.models.alphafold2.config import Config, Profile, is_multimer, model_config
from mufold.models.alphafold2.data import features as raw_features
from mufold.models.alphafold2.data.monomer import process_features
from mufold.models.alphafold2.data.multimer import (
    CAPABILITIES,
    ChainInput,
    Pairing,
    build_features,
    chains_from_alignments,
    chains_from_job,
    validate_job,
)
from mufold.models.alphafold2.data.templates import empty_template_features
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.models.alphafold2.nn import haiku_key
from mufold.models.alphafold2.output import prediction_atoms
from mufold.msa_server import ChainAlignments, fetch_alignments, run_mmseqs2
from mufold.msa_server import fetch_msas as fetch_job_msas
from mufold.nn.kernels import TriangleKernel, check_kernel
from mufold.nn.precision import Precision, with_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import partition_params
from mufold.options import RandomKey, random_seed
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.prepared import PreparedJob
from mufold.progress import run_stage, step_callbacks_enabled
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    materialize_soft_job,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
)
from mufold.weights import checkpoint_path
from mufold.weights import path as weights_path

__all__ = [
    "CAPABILITIES",
    "DEFAULT_WEIGHTS",
    "JobFeatures",
    "Model",
    "Prediction",
    "features_for_job",
    "load_model",
    "predict",
]

_AF2_AA_COLUMNS = tuple(range(20))

DEFAULT_WEIGHTS = os.environ.get("ALPHAFOLD2_JAX_WEIGHTS") or weights_path("alphafold2")

type FeatureDict = dict[str, np.ndarray]


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["network"],
    meta_fields=["name", "config", "profile", "options"],
)
@dataclass(frozen=True)
class Model:
    name: str
    config: Config
    network: AlphaFold | AlphaFoldMultimer
    profile: Profile = "deepmind"
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def multimer(self) -> bool:
        return is_multimer(self.name)


def load_model(
    name: str = "model_1_multimer_v3",
    weights: str | Path | None = None,
    *,
    recycling_steps: int | None = None,
    profile: Profile = "deepmind",
    cache: CacheLike = None,
    **colabfold_options: Any,
) -> Pending[Model]:
    """Start loading `<weights>/params_<name>.safetensors` in the background."""
    weights = checkpoint_path(
        weights if weights is not None else os.environ.get("ALPHAFOLD2_JAX_WEIGHTS"),
        "alphafold2",
        f"params_{name}.safetensors",
    )
    if profile == "colabfold":
        from mufold.models.alphafold2.colabfold.model import load_model as load_colabfold

        return load_colabfold(name, weights, recycling_steps=recycling_steps, cache=cache, **colabfold_options)
    if colabfold_options:
        raise TypeError(f"options {sorted(colabfold_options)} need profile='colabfold'")
    cfg = model_config(name)
    if recycling_steps is not None:
        recycling_steps = resolve_recycling_steps(recycling_steps, default=cfg.model.num_recycle)
        updates = {"model.num_recycle": recycling_steps}
        if not is_multimer(name):
            updates["data.common.num_recycle"] = recycling_steps
        cfg = cfg.replace(updates)
    cls = AlphaFoldMultimer if is_multimer(name) else AlphaFold
    shaped = eqx.filter_eval_shape(lambda k: cls(cfg.model, key=k), jax.random.key(0))
    return tfj.load(
        Model(name, cfg, shaped),
        weights,
        keys=lambda p, _: haiku_key(tuple(p[1:])),
        prefix="alphafold",
        backend=default_backend(),
        cache=cache,
    )


@dataclass(frozen=True, slots=True)
class JobFeatures(PreparedJob):
    sequences: tuple[str, ...] = ()
    chain_ids: tuple[str, ...] = ()
    multimer: bool = False
    msa_depth: int = 1
    _atom_token_key = "atom_to_token"
    _atom_mask_key = "atom_mask"
    _token_mask_key = "seq_mask"

    @property
    def n_allocated_atom(self) -> int:
        return len(self.atom_array)

    @property
    def n_allocated_token(self) -> int:
        aatype = self.features["aatype"]
        return int(aatype.shape[1] if aatype.ndim == 2 else aatype.shape[0])

    @property
    def token_mask(self) -> np.ndarray:
        mask = self.features["seq_mask"]
        return np.asarray(mask[0] if mask.ndim == 2 else mask, bool)


def _af2_atom_array(sequences: Sequence[str], chain_ids: Sequence[str]) -> tuple[AtomArray, np.ndarray]:
    """Construct a Biotite AtomArray (heavy atoms in AF2 order) and atom_to_token map for a Job."""
    chain_col: list[str] = []
    res_ids: list[int] = []
    res_names: list[str] = []
    atom_names: list[str] = []
    elements: list[str] = []
    owners: list[int] = []
    tok = 0
    for seq, cid in zip(sequences, chain_ids, strict=True):
        for pos, letter in enumerate(seq, start=1):
            resname = residue_constants.restype_1to3.get(letter, "UNK")
            names = residue_constants.residue_atoms.get(resname, ("N", "CA", "C", "O"))
            for name in names:
                chain_col.append(cid)
                res_ids.append(pos)
                res_names.append(resname)
                atom_names.append(name)
                elements.append(name[0])
                owners.append(tok)
            tok += 1
    atoms = AtomArray(len(atom_names))
    atoms.coord = np.zeros((len(atom_names), 3), np.float32)
    atoms.chain_id = np.asarray(chain_col)
    atoms.res_id = np.asarray(res_ids, np.int64)
    atoms.res_name = np.asarray(res_names)
    atoms.atom_name = np.asarray(atom_names)
    atoms.element = np.asarray(elements)
    atoms.set_annotation("mol_type", np.full(len(atom_names), "protein"))
    return atoms, np.asarray(owners, np.int64)


def features_for_job(
    job: Job,
    *,
    multimer: bool | None = None,
    model_name: str | None = None,
    config: Config | None = None,
    seed: int = 0,
    pairing: Pairing | None = None,
    pad: bool = False,
    tf_threads: int = 1,
    recycling_steps: int | None = None,
) -> JobFeatures:
    """Prepare a protein-only :class:`mufold.Job` into AlphaFold2 features (monomer or multimer)."""
    if model_name is not None:
        inferred_multimer = is_multimer(model_name)
        if multimer is not None and multimer != inferred_multimer:
            raise ValueError(f"multimer={multimer} disagrees with model_name={model_name!r}")
        multimer = inferred_multimer
    chain_id_groups = resolved_chain_ids(job)
    flat_chain_ids = tuple(cid for group in chain_id_groups for cid in group)
    if multimer is None:
        multimer = len(flat_chain_ids) > 1
    default_name = "model_1_multimer_v3" if multimer else "model_1_ptm"
    validate_job(job, multimer=multimer, model_name=model_name or default_name)
    job_chains, detected_pairing = chains_from_job(job)
    seqs = tuple(c.sequence for c in job_chains)
    atoms, atom_to_token = _af2_atom_array(seqs, flat_chain_ids)
    if multimer:
        batch = build_features(job_chains, pairing=pairing or detected_pairing)
        msa_depth = int(batch["msa"].shape[0])
    else:
        chain = job_chains[0]
        msa_texts = [m for m in chain.unpaired_msas if isinstance(m, str)]
        msa_list = _monomer_msas(chain.sequence, msa_texts or None, False)
        raw = {
            **raw_features.make_sequence_features(chain.sequence, "query", len(chain.sequence)),
            **raw_features.make_msa_features(msa_list),
            **(dict(chain.templates) if chain.templates is not None else empty_template_features(len(chain.sequence))),
        }
        cfg = config if config is not None else model_config(model_name or "model_1_ptm")
        if recycling_steps is not None:
            steps = resolve_recycling_steps(recycling_steps, default=cfg.model.num_recycle)
            cfg = cfg.replace({"model.num_recycle": steps, "data.common.num_recycle": steps})
        batch = process_features(raw, cfg, random_seed=seed, pad=pad, tf_threads=tf_threads)
        if chain.cyclic:
            passes = batch["aatype"].shape[0]
            batch["cyclic_period"] = np.full((passes, len(chain.sequence)), len(chain.sequence), dtype=np.int32)
        msa_depth = int(raw["msa"].shape[0])
    meta_features = dict(batch)
    meta_features["atom_to_token"] = atom_to_token
    meta_features["atom_mask"] = np.ones(len(atoms), bool)
    return JobFeatures(
        name=job.name,
        features=meta_features,
        atom_array=atoms,
        sequences=seqs,
        chain_ids=flat_chain_ids,
        multimer=multimer,
        msa_depth=msa_depth,
    )


def _build_confidence(
    raw: Mapping[str, Any],
    features: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    colabfold_scores: Mapping[str, Any] | None = None,
) -> ConfidenceOutputs:
    plddt = np.asarray(raw["plddt"], np.float32)
    plddt_token = (plddt / np.float32(100.0))[None]
    pae = None if "predicted_aligned_error" not in raw else np.asarray(raw["predicted_aligned_error"], np.float32)[None]
    ptm = None if "ptm" not in raw else np.array([raw["ptm"]], dtype=np.float32)
    iptm = None if "iptm" not in raw else np.array([raw["iptm"]], dtype=np.float32)
    ranking_score = None if "ranking_confidence" not in raw else np.array([raw["ranking_confidence"]], dtype=np.float32)
    plddt_logits = None if "predicted_lddt" not in result else np.asarray(result["predicted_lddt"]["logits"])[None]
    pae_head = result.get("predicted_aligned_error")
    pae_logits = None if pae_head is None else np.asarray(pae_head["logits"])[None]
    resolved_logits = (
        None
        if "experimentally_resolved" not in result
        else np.asarray(result["experimentally_resolved"]["logits"])[None]
    )
    chain_ptm: np.ndarray | None = None
    chain_pair_iptm: np.ndarray | None = None
    if pae_head is not None:
        chains = np.asarray(features.get("asym_id", np.ones(len(plddt), dtype=np.int64)))
        unique_chains = np.unique(chains)
        rows_by_chain = [np.flatnonzero(chains == c) for c in unique_chains]
        n_chain = len(unique_chains)
        logits, breaks = pae_head["logits"], pae_head["breaks"]
        c_ptm = np.array(
            [float(predicted_tm_score(logits[np.ix_(rows, rows)], breaks)) for rows in rows_by_chain],
            dtype=np.float32,
        )
        pair_mat = np.zeros((n_chain, n_chain), dtype=np.float32)
        np.fill_diagonal(pair_mat, c_ptm)
        for a in range(n_chain):
            for b in range(a + 1, n_chain):
                ab = np.concatenate([rows_by_chain[a], rows_by_chain[b]])
                val = float(predicted_tm_score(logits[np.ix_(ab, ab)], breaks, asym_id=chains[ab], interface=True))
                pair_mat[a, b] = pair_mat[b, a] = val
        chain_ptm = c_ptm[None]
        chain_pair_iptm = pair_mat[None]
    elif colabfold_scores and colabfold_scores.get("per_chain_ptm"):
        per_chain = colabfold_scores["per_chain_ptm"]
        chain_ptm = np.array([[float(v) for v in per_chain.values()]], dtype=np.float32)
    mapped = {"plddt", "predicted_aligned_error", "ptm", "iptm", "ranking_confidence"}
    extra = {k: v for k, v in raw.items() if k not in mapped}
    return ConfidenceOutputs(
        plddt_token=plddt_token,
        plddt_logits=plddt_logits,
        pae=pae,
        pae_logits=pae_logits,
        resolved_logits=resolved_logits,
        ptm=ptm,
        iptm=iptm,
        ranking_score=ranking_score,
        chain_ptm=chain_ptm,
        chain_pair_iptm=chain_pair_iptm,
        extra=extra,
    )


@dataclass
class Prediction(RankedPrediction):
    model: str
    sequences: list[str]
    features: FeatureDict
    result: dict[str, Any]
    confidence: ConfidenceOutputs | None
    num_recycles: int
    job: Any = None
    extra: dict[str, Any] = field(default_factory=dict)
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def ranking(self) -> np.ndarray:
        return np.array([0], dtype=np.int64)

    @property
    def distogram_distribution(self) -> DistanceDistribution | None:
        head = self.result.get("distogram")
        if head is None:
            return None
        atoms = np.asarray(self.result["structure_module"]["final_atom_mask"]) >= 0.5
        return DistanceDistribution(
            head["logits"],
            boundaries=head["bin_edges"],
            token_mask=atoms.any(axis=-1) & np.asarray(self.features.get("seq_mask", True), bool),
            atom_token=np.nonzero(atoms)[0],
        )

    def atoms(self) -> AtomArray:
        """The predicted structure, pLDDT in the B-factor column."""
        b_factors = (
            None
            if self.confidence is None
            else np.asarray(self.confidence.plddt_token[0], np.float32) * np.float32(100.0)
        )
        return prediction_atoms(self.features, self.result, b_factors=b_factors)

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(
            self.rounded_residues, {"model": self.model, "num_recycles": self.num_recycles, **self.extra}
        )

    def chain_ptm(self) -> dict[str, float]:
        colabfold = (self.extra.get("scores") or {}).get("per_chain_ptm")
        if colabfold:
            return dict(colabfold)
        pae = self.result.get("predicted_aligned_error")
        if pae is None:
            raise ValueError(f"{self.model} has no aligned-error head")
        chains = self.features.get("asym_id", np.ones(len(self.features["aatype"])))
        out = {}
        for index, chain in enumerate(np.unique(chains)):
            rows = np.flatnonzero(chains == chain)
            block = pae["logits"][np.ix_(rows, rows)]
            out[_chain_letter(index)] = float(predicted_tm_score(block, pae["breaks"]))
        return out

    def summary(self) -> dict[str, Any]:
        """The prediction as plain data: mmCIF text, pLDDT, PAE, pTM, ipTM, per-chain pTM."""
        c = self.confidence
        if c is None:
            raise ValueError("this prediction carries no confidence outputs")
        out: dict[str, Any] = {
            "structure": str(cif_file(self.atoms(), name="prediction")),
            "plddt": np.asarray(c.plddt_token[0], np.float32) * np.float32(100.0),
            "ranking_confidence": float(np.asarray(c.ranking_score)[0]),
        }
        if c.pae is not None:
            out["pae"] = np.asarray(c.pae[0])
        if c.ptm is not None:
            out["ptm"] = float(np.asarray(c.ptm)[0])
            if "predicted_aligned_error" in self.result or (self.extra.get("scores") or {}).get("per_chain_ptm"):
                out["chains_ptm"] = self.chain_ptm()
        if c.iptm is not None:
            out["iptm"] = float(np.asarray(c.iptm)[0])
        return out

    def samples(self) -> list[Sample]:
        atoms = self.atoms()
        f = self.features
        chains = np.asarray(f.get("asym_id", np.ones(len(f["aatype"])))).astype(int) - 1
        numbers = np.asarray(f["residue_index"]) + 1
        # The atoms come grouped by residue; a group's chain ID and number name its residue in the features.
        residue_of = {(_chain_letter(c), int(r)): i for i, (c, r) in enumerate(zip(chains, numbers, strict=True))}
        starts = get_residue_starts(atoms, add_exclusive_stop=True)
        residues = np.asarray(
            [residue_of[str(atoms.chain_id[s]), int(atoms.res_id[s])] for s in starts[:-1]], dtype=int
        )
        tokens = np.unique(residues)
        c = self.confidence
        pae = None if c is None or c.pae is None else np.asarray(c.pae[0])
        plddt_token = None if c is None else np.asarray(c.plddt_token[0], np.float32)[tokens]
        ptm = None if c is None or c.ptm is None else float(np.asarray(c.ptm)[0])
        iptm = None if c is None or c.iptm is None else float(np.asarray(c.iptm)[0])
        ranking_score = None if c is None or c.ranking_score is None else float(np.asarray(c.ranking_score)[0])
        summary: dict[str, Any] = {} if ranking_score is None else {"ranking_confidence": ranking_score}
        if pae is not None and (
            "predicted_aligned_error" in self.result or (self.extra.get("scores") or {}).get("per_chain_ptm")
        ):
            summary["chains_ptm"] = self.chain_ptm()
        return [
            make_sample(
                index=0,
                atoms=atoms,
                coords=atoms.coord,
                atom_token=np.repeat(np.searchsorted(tokens, residues), np.diff(starts)),
                token_mol_type=["protein"] * len(tokens),
                plddt_token=plddt_token,
                pae=None if pae is None else pae[np.ix_(tokens, tokens)],
                ptm=ptm,
                iptm=iptm,
                ranking_score=ranking_score,
                summary=summary,
            )
        ]


def _chain_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA: the chain names :mod:`mufold.models.alphafold2.output` writes."""
    out, num = [], index
    while num >= 0:
        out.append(chr(num % 26 + ord("A")))
        num = num // 26 - 1
    return "".join(out)


def compiler_options() -> dict[str, Any] | None:
    """XLA options for the network's executable on CUDA (None elsewhere)."""
    if jax.default_backend() != "gpu":
        return None
    return {
        "xla_gpu_enable_triton_gemm": False,
        "xla_gpu_autotune_level": 0,
        "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
    }


def _config_with_recycling_steps(model: Model, recycling_steps: int | None) -> tuple[Config, int]:
    """Resolve effective ``num_recycle`` and updated config without copying the network."""
    steps = resolve_recycling_steps(recycling_steps, default=model.config.model.num_recycle)
    if steps == model.config.model.num_recycle:
        return model.config, steps
    updates = {"model.num_recycle": steps}
    if not model.multimer:
        updates["data.common.num_recycle"] = steps
    return model.config.replace(updates), steps


def _pad_monomer_batch(batch: FeatureDict, pad_to: PadTo) -> FeatureDict:
    """Pad a monomer batch ``[R+1, ...]`` to fixed residue (`pad_to.tokens`) and MSA (`pad_to.msa_rows`) sizes."""
    n_res = int(batch["aatype"].shape[1])
    target_res = pad_to.tokens
    if target_res < n_res:
        raise ValueError(f"PadTo.tokens={target_res} is smaller than job's {n_res} residues")
    dres = target_res - n_res
    n_msa = int(batch["msa_feat"].shape[1])
    target_msa = n_msa if pad_to.msa_rows is None else pad_to.msa_rows
    if target_msa < n_msa:
        raise ValueError(f"PadTo.msa_rows={target_msa} is smaller than job's {n_msa} MSA rows")
    dmsa = target_msa - n_msa
    if dres == 0 and dmsa == 0:
        return batch
    out: FeatureDict = {}
    res_axis1 = {
        "aatype",
        "residue_index",
        "cyclic_period",
        "seq_mask",
        "between_segment_residues",
        "target_feat",
        "atom14_atom_exists",
        "residx_atom14_to_atom37",
        "residx_atom37_to_atom14",
        "atom37_atom_exists",
    }
    msa_keys = {"msa_feat", "msa_mask", "bert_mask", "true_msa"}
    msa_row_keys = {"msa_row_mask"}
    extra_msa_keys = {
        "extra_msa",
        "extra_msa_mask",
        "extra_has_deletion",
        "extra_deletion_value",
    }
    template_keys = {
        "template_aatype",
        "template_all_atom_positions",
        "template_all_atom_masks",
        "template_pseudo_beta",
        "template_pseudo_beta_mask",
        "template_torsion_angles_sin_cos",
        "template_alt_torsion_angles_sin_cos",
        "template_torsion_angles_mask",
    }
    for k, v in batch.items():
        arr = np.asarray(v)
        if k in res_axis1 and dres:
            widths = [(0, 0), (0, dres), *[(0, 0)] * (arr.ndim - 2)]
            out[k] = np.pad(arr, widths, constant_values=0)
        elif k in msa_keys and (dmsa or dres):
            widths = [(0, 0), (0, dmsa), (0, dres), *[(0, 0)] * (arr.ndim - 3)]
            out[k] = np.pad(arr, widths, constant_values=0)
        elif k in msa_row_keys and dmsa:
            widths = [(0, 0), (0, dmsa), *[(0, 0)] * (arr.ndim - 2)]
            out[k] = np.pad(arr, widths, constant_values=0)
        elif (k in extra_msa_keys or k in template_keys) and dres:
            widths = [(0, 0), (0, 0), (0, dres), *[(0, 0)] * (arr.ndim - 3)]
            out[k] = np.pad(arr, widths, constant_values=0)
        else:
            out[k] = arr
    return out


def _pad_multimer_batch(batch: FeatureDict, pad_to: PadTo) -> FeatureDict:
    n_res = int(batch["aatype"].shape[0])
    target_res = pad_to.tokens
    if target_res < n_res:
        raise ValueError(f"PadTo.tokens={target_res} is smaller than job's {n_res} residues")
    dres = target_res - n_res
    n_msa = int(batch["msa"].shape[0])
    target_msa = n_msa if pad_to.msa_rows is None else pad_to.msa_rows
    if target_msa < n_msa:
        raise ValueError(f"PadTo.msa_rows={target_msa} is smaller than job's {n_msa} MSA rows")
    dmsa = target_msa - n_msa
    if dres == 0 and dmsa == 0:
        return batch
    out: FeatureDict = {}
    res_axis0 = {
        "aatype",
        "residue_index",
        "cyclic_period",
        "seq_mask",
        "asym_id",
        "entity_id",
        "sym_id",
        "entity_mask",
    }
    msa_keys = {"msa", "msa_mask", "deletion_matrix", "bert_mask"}
    msa_row_keys = {"cluster_bias_mask"}
    template_keys = {"template_aatype", "template_all_atom_positions", "template_all_atom_mask"}
    for k, v in batch.items():
        arr = np.asarray(v)
        if k in res_axis0 and dres:
            widths = [(0, dres), *[(0, 0)] * (arr.ndim - 1)]
            out[k] = np.pad(arr, widths, constant_values=0)
        elif k in msa_keys and (dmsa or dres):
            widths = [(0, dmsa), (0, dres), *[(0, 0)] * (arr.ndim - 2)]
            out[k] = np.pad(arr, widths, constant_values=0)
        elif k in msa_row_keys and dmsa:
            out[k] = np.pad(arr, [(0, dmsa)], constant_values=0)
        elif k in template_keys and dres:
            widths = [(0, 0), (0, dres), *[(0, 0)] * (arr.ndim - 2)]
            out[k] = np.pad(arr, widths, constant_values=0)
        else:
            out[k] = arr
    return out


def _trim_af2_outputs(out: dict[str, Any], n_res: int, *, multimer: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """Slice padded AlphaFold2 outputs back to ``n_res`` real residues and recompute confidence."""
    trimmed = dict(out)
    sm = dict(trimmed["structure_module"])
    n_pad = int(np.asarray(sm["final_atom_positions"]).shape[0])

    def _slice_axis(tree: Any, axis: int) -> Any:
        def _one(x: Any) -> Any:
            if not isinstance(x, (np.ndarray, jax.Array)):
                return x
            arr = np.asarray(x)
            if arr.ndim > axis and arr.shape[axis] == n_pad:
                return arr[(slice(None),) * axis + (slice(0, n_res),)]
            return arr

        return jax.tree.map(_one, tree)

    for key in (
        "final_atom_positions",
        "final_atom_mask",
        "final_atom14_positions",
        "final_atom14_mask",
        "final_affines",
        "final_rigids",
    ):
        if key in sm:
            sm[key] = _slice_axis(sm[key], 0)
    if "traj" in sm:
        sm["traj"] = _slice_axis(sm["traj"], 1)
    if "sidechains" in sm:
        sm["sidechains"] = _slice_axis(sm["sidechains"], 1)
    trimmed["structure_module"] = sm
    if "distogram" in trimmed:
        dg = dict(trimmed["distogram"])
        dg["logits"] = np.asarray(dg["logits"])[:n_res, :n_res]
        trimmed["distogram"] = dg
    if "predicted_lddt" in trimmed:
        pl = dict(trimmed["predicted_lddt"])
        pl["logits"] = np.asarray(pl["logits"])[:n_res]
        trimmed["predicted_lddt"] = pl
    if "experimentally_resolved" in trimmed:
        er = dict(trimmed["experimentally_resolved"])
        er["logits"] = np.asarray(er["logits"])[:n_res]
        trimmed["experimentally_resolved"] = er
    if "predicted_aligned_error" in trimmed:
        pae = dict(trimmed["predicted_aligned_error"])
        pae["logits"] = np.asarray(pae["logits"])[:n_res, :n_res]
        if "asym_id" in pae:
            pae["asym_id"] = np.asarray(pae["asym_id"])[:n_res]
        trimmed["predicted_aligned_error"] = pae
    if "masked_msa" in trimmed:
        mm = dict(trimmed["masked_msa"])
        mm["logits"] = np.asarray(mm["logits"])[:, :n_res]
        trimmed["masked_msa"] = mm
    confidence = {
        k: np.asarray(v) for k, v in jax.device_get(get_confidence_metrics(trimmed, multimer_mode=multimer)).items()
    }
    return trimmed, confidence


def _monomer_cluster0_sizes(batch: Mapping[str, np.ndarray], mf: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Cluster-0 denominator ``1 + extra_assigned_to_cluster_0`` for ``msa_feat[:, 0, rows, 25:48]``."""
    extra_mask = np.asarray(batch["extra_msa_mask"], dtype=np.float32)  # [R+1, E, N]
    n_passes = mf.shape[0]
    if not extra_mask.any():
        return np.ones((n_passes, len(rows), 1), dtype=np.float32)
    extra_msa = np.asarray(batch["extra_msa"], dtype=np.int32)
    msa_mask = np.asarray(batch["msa_mask"], dtype=np.float32)
    weights = np.array([1.0] * 21 + [0.0, 0.0], dtype=np.float32)
    sizes = np.ones((n_passes, len(rows)), dtype=np.float32)
    for t in range(n_passes):
        if not extra_mask[t].any():
            continue
        centers = mf[t, :, :, :23] * msa_mask[t, :, :, None]
        extra_oh = np.eye(23, dtype=np.float32)[extra_msa[t]] * extra_mask[t, :, :, None]
        agreement = np.einsum("erc,src->es", extra_oh, centers * weights)
        assigned = np.argmax(agreement, axis=-1)
        in_c0 = assigned == 0
        if in_c0.any():
            sizes[t] = 1.0 + extra_mask[t, in_c0][:, rows].sum(axis=0)
    return sizes[:, :, None]


def _apply_monomer_soft(batch: FeatureDict, rows: np.ndarray, probs: np.ndarray, soft: SoftInputs) -> FeatureDict:
    out = dict(batch)
    residues, alignment, profile = encode_soft_channels(probs, soft, _AF2_AA_COLUMNS, 23, residues_vocab=21)
    tf = np.array(out["target_feat"], dtype=np.float32, copy=True)
    tf[:, rows, 1:22] = residues[None, :, :]
    out["target_feat"] = tf
    mf = np.array(out["msa_feat"], dtype=np.float32, copy=True)
    old_msa = mf[:, 0, rows, :23].copy()
    cluster0_size = _monomer_cluster0_sizes(out, mf, rows)
    mf[:, 0, rows, :23] = alignment[None, :, :]
    mf[:, 0, rows, 25:48] = mf[:, 0, rows, 25:48] + (profile[None, :, :] - old_msa) / cluster0_size
    out["msa_feat"] = mf
    return out


def _apply_multimer_soft(batch: FeatureDict, rows: np.ndarray, probs: np.ndarray, soft: SoftInputs) -> FeatureDict:
    out = dict(batch)
    n_res = int(out["aatype"].shape[0])
    residues, alignment, profile = encode_soft_channels(probs, soft, _AF2_AA_COLUMNS, 23, residues_vocab=21)
    soft_mask = np.zeros(n_res, dtype=bool)
    soft_mask[rows] = True
    soft_res = np.zeros((n_res, 21), dtype=np.float32)
    soft_res[rows] = residues
    soft_ali = np.zeros((n_res, 23), dtype=np.float32)
    soft_ali[rows] = alignment
    soft_prof = np.zeros((n_res, 23), dtype=np.float32)
    soft_prof[rows] = profile
    out["soft_mask"] = soft_mask
    out["soft_residues"] = soft_res
    out["soft_alignment"] = soft_ali
    out["soft_profile"] = soft_prof
    return out


# (id(network), kind, kernel, num_recycle, callbacks) -> (network, params, jitted); holding the network
# keeps the id valid. jax.jit caches one executable per input shape.
_EXECUTABLES: dict[tuple[int, str, str, int, bool], tuple[Any, Any, Any]] = {}


def _executable(network: Any, kind: str, kernel: TriangleKernel, *, num_recycle: int | None = None) -> tuple[Any, Any]:
    steps = int(network.num_recycle) if num_recycle is None else int(num_recycle)
    key = (id(network), kind, kernel, steps, step_callbacks_enabled())
    entry = _EXECUTABLES.get(key)
    if entry is None or entry[0] is not network:
        target = network
        if steps != int(network.num_recycle):
            target = copy.copy(network)
            object.__setattr__(target, "num_recycle", steps)
        params, static = partition_params(target)
        multimer = kind == "multimer"

        def run(params: Any, batch: dict, rng: jax.Array) -> dict:
            net = eqx.combine(params, static)
            result = net(batch, rng, kernel=kernel) if multimer else net(batch, kernel=kernel)
            confidence = get_confidence_metrics(result, multimer_mode=multimer)
            return {**result, "confidence": confidence}

        entry = (network, params, with_precision(run, jit=True, compiler_options=compiler_options()))
        _EXECUTABLES[key] = entry
    return entry[1], entry[2]


def _run_monomer(network: AlphaFold, batch: dict, kernel: TriangleKernel, *, num_recycle: int | None = None) -> dict:
    params, run = _executable(network, "monomer", kernel, num_recycle=num_recycle)
    return run(params, batch, jax.random.PRNGKey(0))  # the monomer draws no randomness


def _run_multimer(
    network: AlphaFoldMultimer, batch: dict, rng: jax.Array, kernel: TriangleKernel, *, num_recycle: int | None = None
) -> dict:
    params, run = _executable(network, "multimer", kernel, num_recycle=num_recycle)
    return run(params, batch, rng)


def _monomer_msas(sequence: str, msas: Sequence[str] | ChainAlignments | None, fetch: bool) -> list[raw_features.Msa]:
    if isinstance(msas, ChainAlignments):
        texts = [msas.unpaired] if msas.unpaired else []
    elif msas is not None:
        texts = list(msas)
    elif fetch:
        texts = run_mmseqs2([sequence])
    else:
        texts = []
    parsed = [raw_features.parse_a3m(t) for t in texts]
    return parsed or [raw_features.Msa([sequence], [[0] * len(sequence)], ["query"])]


def _predict_monomer(
    model: Model | Pending[Model],
    sequence: str,
    *,
    seed: int,
    msas: Sequence[str] | ChainAlignments | None,
    fetch_msas: bool,
    templates: FeatureDict | None,
    pad: bool,
    tf_threads: int,
    kernel: TriangleKernel,
    recycling_steps: int | None = None,
    pad_to: PadTo | None = None,
    soft_rows: tuple[np.ndarray, np.ndarray, SoftInputs] | None = None,
    rounded_residues: tuple[RoundedResidue, ...] = (),
    prepared_batch: FeatureDict | None = None,
    msa_depth: int | None = None,
    cyclic: bool = False,
    job: Any = None,
) -> Prediction:
    shape = model.shape if isinstance(model, Pending) else model
    cfg, steps = _config_with_recycling_steps(shape, recycling_steps)
    if prepared_batch is not None:
        batch = {k: v for k, v in prepared_batch.items() if k not in ("atom_to_token", "atom_mask")}
        depth = int(msa_depth if msa_depth is not None else batch["msa_feat"].shape[1])
        passes = int(batch["aatype"].shape[0])
        target_passes = steps + 1
        if shape.network.resample_msa_in_recycling and passes != target_passes:
            if passes > target_passes:
                batch = {k: np.asarray(v)[:target_passes] for k, v in batch.items()}
            else:
                raise ValueError(
                    f"JobFeatures was prepared with {passes - 1} recycling steps, fewer than requested "
                    f"recycling_steps={steps}; re-run features_for_job(..., recycling_steps={steps})"
                )
    else:
        msa_list = _monomer_msas(sequence, msas, fetch_msas)
        raw = {
            **raw_features.make_sequence_features(sequence, "query", len(sequence)),
            **raw_features.make_msa_features(msa_list),
            **(templates if templates is not None else empty_template_features(len(sequence))),
        }
        batch = process_features(raw, cfg, random_seed=seed, pad=pad, tf_threads=tf_threads)
        if cyclic:
            passes = batch["aatype"].shape[0]
            batch["cyclic_period"] = np.full((passes, len(sequence)), len(sequence), dtype=np.int32)
        depth = int(raw["msa"].shape[0])
    n_res = int(batch["aatype"].shape[1])
    if soft_rows is not None:
        rows, probs, soft = soft_rows
        batch = _apply_monomer_soft(batch, rows, probs, soft)
    run_batch = _pad_monomer_batch(batch, pad_to) if pad_to is not None else batch
    loaded = model.result() if isinstance(model, Pending) else model
    network = loaded.network
    assert isinstance(network, AlphaFold)
    batch_dev = {k: jnp.asarray(v) for k, v in run_batch.items()}
    run_out = run_stage(
        "trunk",
        lambda: (
            _run_monomer(network, batch_dev, kernel)
            if recycling_steps is None
            else _run_monomer(network, batch_dev, kernel, num_recycle=steps)
        ),
        total=steps + 1,
        unit="recycles",
    )
    out = jax.device_get(run_out)
    if pad_to is not None and int(run_batch["aatype"].shape[1]) != n_res:
        out.pop("confidence", None)
        out, raw_confidence = _trim_af2_outputs(out, n_res, multimer=False)
    else:
        raw_confidence = {k: np.asarray(v) for k, v in out.pop("confidence").items()}
    features = {k: np.asarray(batch[k][0]) for k in ("aatype", "residue_index")}
    return Prediction(
        model=loaded.name,
        sequences=[sequence],
        features=features,
        result=out,
        confidence=_build_confidence(raw_confidence, features, out),
        num_recycles=steps,
        job=job,
        extra={"msa_depth": depth},
        rounded_residues=rounded_residues,
    )


def _predict_multimer(
    model: Model | Pending[Model],
    sequences: list[str],
    *,
    seed: int,
    msas: Mapping[str, ChainAlignments] | Sequence[ChainInput] | None,
    fetch_msas: bool,
    templates: Sequence[FeatureDict | None] | None,
    pairing: Pairing | None,
    kernel: TriangleKernel,
    recycling_steps: int | None = None,
    pad_to: PadTo | None = None,
    soft_rows: tuple[np.ndarray, np.ndarray, SoftInputs] | None = None,
    rounded_residues: tuple[RoundedResidue, ...] = (),
    prepared_batch: FeatureDict | None = None,
    msa_depth: int | None = None,
    job: Any = None,
) -> Prediction:
    if prepared_batch is not None:
        batch = {k: v for k, v in prepared_batch.items() if k not in ("atom_to_token", "atom_mask")}
        depth = int(msa_depth if msa_depth is not None else batch["msa"].shape[0])
    else:
        if msas is None and fetch_msas:
            msas = fetch_alignments(sequences)
        if isinstance(msas, Mapping):
            chains = chains_from_alignments(sequences, msas)
            pairing = pairing or "rows"
        elif msas is not None:
            chains = list(msas)
        else:
            chains = [ChainInput(s) for s in sequences]
        if templates is not None:
            chains = [dataclasses.replace(chain, templates=t) for chain, t in zip(chains, templates, strict=True)]
        batch = build_features(chains, pairing=pairing or "species")
        depth = int(batch["msa"].shape[0])
    n_res = int(batch["aatype"].shape[0])
    run_batch = _pad_multimer_batch(batch, pad_to) if pad_to is not None else batch
    if soft_rows is not None:
        rows, probs, soft = soft_rows
        run_batch = _apply_multimer_soft(run_batch, rows, probs, soft)
    loaded = model.result() if isinstance(model, Pending) else model
    _, steps = _config_with_recycling_steps(loaded, recycling_steps)
    network = loaded.network
    assert isinstance(network, AlphaFoldMultimer)
    batch_dev = {k: jnp.asarray(v) for k, v in run_batch.items()}
    rng = jax.random.PRNGKey(seed)
    run_out = run_stage(
        "trunk",
        lambda: (
            _run_multimer(network, batch_dev, rng, kernel)
            if recycling_steps is None
            else _run_multimer(network, batch_dev, rng, kernel, num_recycle=steps)
        ),
        total=steps + 1,
        unit="recycles",
    )
    out = jax.device_get(run_out)
    num_recycles = int(out.pop("num_recycles"))
    if pad_to is not None and int(run_batch["aatype"].shape[0]) != n_res:
        out.pop("confidence", None)
        out, raw_confidence = _trim_af2_outputs(out, n_res, multimer=True)
    else:
        raw_confidence = {k: np.asarray(v) for k, v in out.pop("confidence").items()}
    features = {k: np.asarray(batch[k]) for k in ("aatype", "residue_index", "asym_id")}
    return Prediction(
        model=loaded.name,
        sequences=sequences,
        features=features,
        result=out,
        confidence=_build_confidence(raw_confidence, features, out),
        num_recycles=num_recycles,
        job=job,
        extra={"msa_depth": depth},
        rounded_residues=rounded_residues,
    )


@with_precision
def predict(
    model: Model | Pending[Model],
    sequences: Job | JobFeatures | str | Sequence[str],
    *,
    seed: int | None = None,
    key: RandomKey | None = None,
    recycling_steps: int | None = None,
    msas: Sequence[str] | ChainAlignments | Mapping[str, ChainAlignments] | Sequence[ChainInput] | None = None,
    fetch_msas: bool = False,
    templates: FeatureDict | Sequence[FeatureDict | None] | None = None,
    pairing: Pairing | None = None,
    pad: bool = False,
    pad_to: PadTo | None = None,
    soft_inputs: SoftInputs | None = None,
    tf_threads: int = 1,
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
    **colabfold_options: Any,
) -> Prediction:
    if key is not None and seed is not None:
        raise TypeError("provide key or seed, not both")
    seed = random_seed(key) if key is not None else (0 if seed is None else seed)
    kernel = check_kernel(kernel)
    shape = model.shape if isinstance(model, Pending) else model
    if shape.profile == "colabfold":
        if pad_to is not None or soft_inputs is not None:
            raise NotImplementedError("pad_to and soft_inputs are supported on profile='deepmind' models")
        if isinstance(sequences, JobFeatures):
            raise TypeError("ColabFold predict expects a Job or sequence strings, not JobFeatures")
        from mufold.models.alphafold2.colabfold.model import predict as predict_colabfold

        return predict_colabfold(
            model,
            sequences,
            seed=seed,
            recycling_steps=recycling_steps,
            msas=msas,
            fetch_msas=fetch_msas,
            templates=templates,
            kernel=kernel,
            **colabfold_options,
        )
    if colabfold_options:
        raise TypeError(f"options {sorted(colabfold_options)} need a profile='colabfold' model")

    def _dispatch_prepared(
        prepared: JobFeatures,
        *,
        soft_rows: tuple[np.ndarray, np.ndarray, SoftInputs] | None = None,
        rounded: tuple[RoundedResidue, ...] = (),
    ) -> Prediction:
        if shape.multimer:
            return _predict_multimer(
                model,
                list(prepared.sequences),
                seed=seed,
                msas=None,
                fetch_msas=False,
                templates=None,
                pairing=pairing,
                kernel=kernel,
                recycling_steps=recycling_steps,
                pad_to=pad_to,
                soft_rows=soft_rows,
                rounded_residues=rounded,
                prepared_batch=prepared.features,
                msa_depth=prepared.msa_depth,
                job=prepared,
            )
        return _predict_monomer(
            model,
            prepared.sequences[0],
            seed=seed,
            msas=None,
            fetch_msas=False,
            templates=None,
            pad=pad,
            tf_threads=tf_threads,
            kernel=kernel,
            recycling_steps=recycling_steps,
            pad_to=pad_to,
            soft_rows=soft_rows,
            rounded_residues=rounded,
            prepared_batch=prepared.features,
            msa_depth=prepared.msa_depth,
            job=prepared,
        )

    if isinstance(sequences, JobFeatures):
        if msas is not None or templates is not None or fetch_msas:
            raise TypeError("cannot combine JobFeatures with msas, templates, or fetch_msas")
        if sequences.multimer != shape.multimer:
            raise ValueError(
                f"JobFeatures prepared with multimer={sequences.multimer} does not match model {shape.name!r}"
            )
        soft_rows: tuple[np.ndarray, np.ndarray, SoftInputs] | None = None
        rounded: tuple[RoundedResidue, ...] = ()
        if soft_inputs is not None:
            _, rounded, probs_by_pos = prepare_soft_inputs(
                sequences, soft_inputs, lambda j: features_for_job(j, multimer=shape.multimer, model_name=shape.name)
            )
            rows, probs = resolve_soft_rows(sequences, probs_by_pos)
            soft_rows = (rows, probs, soft_inputs)
        return _dispatch_prepared(sequences, soft_rows=soft_rows, rounded=rounded)
    if isinstance(sequences, Job):
        if msas is not None or templates is not None:
            raise TypeError("pass MSAs and templates on Protein entries when folding a Job")
        validate_job(sequences, multimer=shape.multimer, model_name=shape.name)
        job = fetch_job_msas(sequences) if fetch_msas else sequences
        if soft_inputs is not None:
            job, rounded, probs_by_pos = materialize_soft_job(job, soft_inputs)
            prepared_meta = features_for_job(
                job,
                multimer=shape.multimer,
                model_name=shape.name,
                config=shape.config,
                seed=seed,
                pairing=pairing,
                pad=pad,
                tf_threads=tf_threads,
                recycling_steps=recycling_steps,
            )
            rows, probs = resolve_soft_rows(prepared_meta, probs_by_pos)
            return _dispatch_prepared(prepared_meta, soft_rows=(rows, probs, soft_inputs), rounded=rounded)
        job_chains, detected_pairing = chains_from_job(job)
        if shape.multimer:
            return _predict_multimer(
                model,
                [c.sequence for c in job_chains],
                seed=seed,
                msas=job_chains,
                fetch_msas=False,
                templates=None,
                pairing=pairing or detected_pairing,
                kernel=kernel,
                recycling_steps=recycling_steps,
                pad_to=pad_to,
                job=job,
            )
        chain = job_chains[0]
        return _predict_monomer(
            model,
            chain.sequence,
            seed=seed,
            msas=[m for m in chain.unpaired_msas if isinstance(m, str)],
            fetch_msas=False,
            templates=None if chain.templates is None else dict(chain.templates),
            pad=pad,
            tf_threads=tf_threads,
            kernel=kernel,
            recycling_steps=recycling_steps,
            pad_to=pad_to,
            cyclic=chain.cyclic,
            job=job,
        )
    if soft_inputs is not None:
        raise TypeError("soft_inputs requires a mufold.Job or JobFeatures")
    seqs = [sequences] if isinstance(sequences, str) else list(sequences)
    if shape.multimer:
        if isinstance(msas, ChainAlignments) or (isinstance(msas, Sequence) and msas and isinstance(msas[0], str)):
            raise TypeError("a multimer takes fetch_alignments() output or ChainInputs as `msas`")
        if isinstance(templates, Mapping):
            raise TypeError("a multimer takes one template dict (or None) per chain")
        return _predict_multimer(
            model,
            seqs,
            seed=seed,
            msas=msas,  # ty: ignore[invalid-argument-type]
            fetch_msas=fetch_msas,
            templates=templates,
            pairing=pairing,
            kernel=kernel,
            recycling_steps=recycling_steps,
            pad_to=pad_to,
        )
    if len(seqs) != 1:
        raise ValueError(f"{shape.name} is a monomer model; fold complexes with a multimer preset")
    if isinstance(msas, Mapping):
        msas = msas[seqs[0]]
    if templates is not None and not isinstance(templates, Mapping):
        raise TypeError("a monomer takes one template feature dict")
    return _predict_monomer(
        model,
        seqs[0],
        seed=seed,
        msas=msas,  # ty: ignore[invalid-argument-type]
        fetch_msas=fetch_msas,
        templates=None if templates is None else dict(templates),
        pad=pad,
        tf_threads=tf_threads,
        kernel=kernel,
        recycling_steps=recycling_steps,
        pad_to=pad_to,
    )
