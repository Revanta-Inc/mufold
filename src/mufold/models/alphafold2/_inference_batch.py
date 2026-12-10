import copy
from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import numpy as np

from mufold.models.alphafold2.confidence import get_confidence_metrics
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldMultimer
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import with_precision
from mufold.nn.stages import partition_params
from mufold.padding import PadTo
from mufold.progress import step_callbacks_enabled
from mufold.soft import SoftInputs, encode_soft_channels

_AF2_AA_COLUMNS = tuple(range(20))

type FeatureDict = dict[str, np.ndarray]


def compiler_options() -> dict[str, Any] | None:
    """XLA options for the network's executable on CUDA (None elsewhere)."""
    if jax.default_backend() != "gpu":
        return None
    return {
        "xla_gpu_enable_triton_gemm": False,
        "xla_gpu_autotune_level": 0,
        "xla_disable_hlo_passes": "cublas-pad-for-gemms,dot-merger",
    }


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
