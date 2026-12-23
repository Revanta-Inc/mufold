import dataclasses
import functools
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tensorferry.jax as tfj
from tensorferry import Concat, Pending
from tensorferry.cache import CacheLike

from mufold.convert.load import default_backend
from mufold.job import Assembly, Protein
from mufold.models.alphafold2.colabfold import config as cf_config
from mufold.models.alphafold2.colabfold import features as cf_features
from mufold.models.alphafold2.colabfold import scores as cf_scores
from mufold.models.alphafold2.config import Config, is_multimer
from mufold.models.alphafold2.data.features import parse_a3m
from mufold.models.alphafold2.data.multimer import (
    CAPABILITIES,
    ChainInput,
    chains_from_job,
    check_copies,
    validate_job,
)
from mufold.models.alphafold2.model.alphafold import AlphaFold, AlphaFoldIteration, AlphaFoldMultimer
from mufold.models.alphafold2.model.attention import with_softmax
from mufold.models.alphafold2.model.common import create_extra_msa_feature
from mufold.models.alphafold2.model.embeddings import EmbeddingsAndEvoformer, _recycled_pair_bias
from mufold.models.alphafold2.model.evoformer import run_evoformer_stack
from mufold.models.alphafold2.model.sampling import model_key
from mufold.models.alphafold2.nn import bfloat16_params, haiku_key
from mufold.msa import has_pairing_keys, pairing_key, parse_fasta
from mufold.msa_server import fetch_msas as fetch_job_msas
from mufold.nn.embedding import wrap_cyclic_offset
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, bf16_pair_carry, compute_dtype, with_precision
from mufold.nn.recycling import resolve_recycling_steps
from mufold.nn.stages import XLA_CUDA_COMPILER_OPTIONS
from mufold.progress import stage_scope
from mufold.requests import expand_chain_ids
from mufold.weights import checkpoint_path

if TYPE_CHECKING:
    from mufold.models.alphafold2.inference import Model, Prediction

__all__ = ["embed_monomer", "load_model", "predict", "run_network"]

type Batch = dict[str, Any]

_FINAL_ATOM_POSITIONS = jax.tree_util.DictKey("final_atom_positions")


# --------------------------------------------------------------------------
# The network pass
# --------------------------------------------------------------------------


def embed_monomer(
    module: EmbeddingsAndEvoformer, batch: Batch, *, kernel: TriangleKernel = "auto"
) -> dict[str, jax.Array]:
    if module.template_embedding is not None:
        raise NotImplementedError("the ColabFold monomer path does not support templates")
    run_bf16 = compute_dtype() != jnp.float32
    use_bf16 = run_bf16 and bf16_pair_carry(int(batch["seq_mask"].shape[0]), precision="bf16")
    dtype = jnp.bfloat16 if use_bf16 else jnp.float32
    cast = bfloat16_params if use_bf16 else (lambda x: x)
    with autocast(jnp.bfloat16 if run_bf16 else compute_dtype()):
        target_feat = batch["target_feat"].astype(dtype)
        msa_feat = batch["msa_feat"].astype(dtype)
        msa = cast(module.preprocess_1d)(target_feat)[None] + cast(module.preprocess_msa)(msa_feat)
        pair = cast(module.left_single)(target_feat)[:, None]
        pair = pair + cast(module.right_single)(target_feat)[None]
        mask_2d = (batch["seq_mask"][:, None] * batch["seq_mask"][None, :]).astype(dtype)
        pair, msa = _recycled_pair_bias(cast(module), batch, pair, msa, dtype)

        if module.max_relative_feature:
            max_rel = module.max_relative_feature
            pos = batch["residue_index"]
            diff = pos[:, None] - pos[None, :]
            if "cyclic_period" in batch:
                diff = wrap_cyclic_offset(diff, batch["cyclic_period"])
            offset = jnp.clip(diff + max_rel, 0, 2 * max_rel)
            if "asym_id" in batch:
                o = batch["asym_id"][:, None] - batch["asym_id"][None, :]
                offset = jnp.where(o == 0, offset, jnp.where(o > 0, 2 * max_rel, 0))
            rel_pos = jax.nn.one_hot(offset, 2 * max_rel + 1).astype(dtype)
            pair = pair + cast(module.pair_activiations)(rel_pos)

        with autocast(None):
            extra_msa = module.extra_msa_activations(create_extra_msa_feature(batch)).astype(dtype)
        _, pair = run_evoformer_stack(
            cast(module.extra_msa_stack),
            extra_msa,
            pair,
            batch["extra_msa_mask"].astype(dtype),
            mask_2d,
            kernel=kernel,
        )
        msa, pair = run_evoformer_stack(
            cast(module.evoformer_iteration),
            msa,
            pair,
            batch["msa_mask"].astype(dtype),
            mask_2d,
            kernel=kernel,
        )
        num_sequences = batch["msa_feat"].shape[0]
        output = {
            "single": cast(module.single_activations)(msa[0]),
            "pair": pair,
            "msa": msa[:num_sequences],
            "msa_first_row": msa[0],
        }
        return {k: v.astype(jnp.float32) for k, v in output.items()}


def _monomer_iteration(iteration: AlphaFoldIteration, batch: Batch, *, kernel: TriangleKernel) -> dict[str, Any]:
    representations = embed_monomer(iteration.evoformer, batch, kernel=kernel)
    ret: dict[str, Any] = {"representations": representations}
    structure = iteration.structure_module(representations, batch)
    representations.update(structure.pop("representations"))
    ret["structure_module"] = structure
    iteration._apply_heads(representations, ret)
    if "predicted_aligned_error" in ret and "asym_id" in batch:
        ret["predicted_aligned_error"]["asym_id"] = batch["asym_id"]
    return ret


@partial(with_precision, jit=True, compiler_options=XLA_CUDA_COMPILER_OPTIONS)
def _network_pass(
    network: AlphaFold | AlphaFoldMultimer,
    batch: Batch,
    prev: dict[str, jax.Array],
    key: jax.Array,
    rank_by: str,
    kernel: TriangleKernel,
) -> dict[str, Any]:
    prev = {k: v.astype(jnp.float32) if v.dtype == jnp.float16 else v for k, v in prev.items()}
    recycled = {**batch, **prev}
    if isinstance(network, AlphaFoldMultimer):
        ret = network.alphafold_iteration(recycled, model_key(key), kernel=kernel)
    else:
        ret = _monomer_iteration(network.alphafold_iteration, recycled, kernel=kernel)
    new_prev = {
        "prev_msa_first_row": ret["representations"]["msa_first_row"],
        "prev_pair": ret["representations"]["pair"],
        "prev_pos": ret["structure_module"]["final_atom_positions"],
    }
    del ret["representations"]
    ret.update(cf_scores.get_confidence_metrics(ret, batch["seq_mask"], rank_by))
    ret["tol"] = cf_scores.compute_tol(prev["prev_pos"], new_prev["prev_pos"], batch["seq_mask"])
    ret["prev"] = new_prev
    return ret


def _to_half(tree: dict[str, Any]) -> dict[str, Any]:
    def cast(path: tuple, value: Any) -> jax.Array:
        dtype = jnp.float32 if path[-1] == _FINAL_ATOM_POSITIONS else jnp.float16
        return jnp.asarray(value, dtype)

    return jax.tree_util.tree_map_with_path(cast, tree)


def run_network(
    network: AlphaFold | AlphaFoldMultimer,
    batch: Mapping[str, np.ndarray],
    *,
    seed: int,
    num_recycle: int,
    recycle_early_stop_tolerance: float,
    stop_at_score: float = 100.0,
    rank_by: str = "plddt",
    kernel: TriangleKernel = "auto",
    precision: Precision | None = None,
) -> tuple[dict[str, Any], int, list[dict[str, float]]]:
    multimer = isinstance(network, AlphaFoldMultimer)
    feat = {k: jnp.asarray(v) for k, v in batch.items()}
    num_res = feat["aatype"].shape[0 if multimer else 1]
    c = network.embeddings_config
    prev: dict[str, jax.Array] = {
        "prev_msa_first_row": jnp.zeros([num_res, c.msa_channel], jnp.float16),
        "prev_pair": jnp.zeros([num_res, num_res, c.pair_channel], jnp.float16),
    }
    if "all_atom_positions" in feat:  # ColabFold's initial guess (zeros from the pipeline)
        prev["prev_pos"] = jnp.asarray(batch["all_atom_positions"], jnp.float16)
    else:
        prev["prev_pos"] = jnp.zeros([num_res, 37, 3], jnp.float16)
    key = jax.random.PRNGKey(seed)
    passes: list[dict[str, float]] = []
    result: dict[str, Any] = {}
    r = 0
    with stage_scope("trunk", total=num_recycle + 1, unit="recycles") as step:
        for r in range(num_recycle + 1):
            sub_feat = feat if multimer else {k: v[r] for k, v in feat.items()}
            key, sub_key = jax.random.split(key)
            out = _to_half(_network_pass(network, sub_feat, prev, sub_key, rank_by, kernel, precision=precision))
            prev = out.pop("prev")
            result = jax.device_get(out)
            passes.append({k: float(result[k]) for k in ("tol", "ranking_confidence", "mean_plddt")} | {"r": r})
            step(r + 1)
            if result["ranking_confidence"] > stop_at_score:
                break
            if r > 0 and result["tol"] < recycle_early_stop_tolerance:
                break
    return result, r, passes


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


@functools.cache
def _treedef(multimer: bool, model_cfg: Config) -> Any:
    cls = AlphaFoldMultimer if multimer else AlphaFold
    shaped = eqx.filter_eval_shape(lambda k: cls(model_cfg, key=k), jax.random.key(0))
    return jax.tree.structure(with_softmax(shaped, "colabfold"))


def _network_for(model: "Model", cfg: Config) -> AlphaFold | AlphaFoldMultimer:
    """The loaded network re-laid over `cfg`'s static settings (MSA sizes); no copy."""
    treedef = _treedef(model.multimer, cfg.model)
    if treedef == jax.tree.structure(model.network):
        return model.network
    return jax.tree.unflatten(treedef, jax.tree.leaves(model.network))


def load_model(
    name: str,
    weights: str | Path | None,
    *,
    recycling_steps: int | None = None,
    recycle_early_stop_tolerance: float | None = None,
    calc_extra_ptm: bool = False,
    use_probs_extra: bool = True,
    rank_by: str = "auto",
    stop_at_score: float = 100.0,
    use_bfloat16: bool = True,
    cache: CacheLike = None,
) -> "Pending[Model]":
    from mufold.models.alphafold2.inference import Model

    multimer = is_multimer(name)
    cfg = cf_config.model_config(
        name,
        recycling_steps=recycling_steps,
        calc_extra_ptm=calc_extra_ptm,
        use_bfloat16=use_bfloat16,
    )
    cls = AlphaFoldMultimer if multimer else AlphaFold
    shaped = eqx.filter_eval_shape(lambda k: cls(cfg.model, key=k), jax.random.key(0))
    path = checkpoint_path(weights, "alphafold2", f"params_{name}.safetensors")
    network = with_softmax(shaped, "colabfold")
    default_tolerance = 0.5 if multimer else 0.0
    options = {
        "num_recycle": cfg.model.num_recycle,
        "recycle_early_stop_tolerance": (
            default_tolerance if recycle_early_stop_tolerance is None else recycle_early_stop_tolerance
        ),
        "calc_extra_ptm": calc_extra_ptm,
        "use_probs_extra": use_probs_extra,
        "rank_by": rank_by,
        "stop_at_score": stop_at_score,
        "use_bfloat16": use_bfloat16,
    }

    def keys(p: tuple, _: Any) -> str | Concat:
        key = haiku_key(tuple(p[1:]))  # Model.network is not a checkpoint scope.
        if not multimer and "/triangle_multiplication_" in key:
            module, param = key.rsplit("//", 1)
            prefix, part = module.rsplit("/", 1)
            if part in ("projection", "gate"):
                return Concat([f"{prefix}/{side}_{part}//{param}" for side in ("left", "right")], axis=-1)
            if part == "center_norm":
                return f"{prefix}/center_layer_norm//{param}"
            if part == "left_norm_input":
                return f"{prefix}/layer_norm_input//{param}"
        return key

    # Disabled heads/template parameters may be unused; every model slot
    # remains required. TensorFerry fuses ptm projections directly on load.
    return tfj.load(
        Model(name, cfg, network, profile="colabfold", options=options),
        path,
        keys=keys,
        ignore=lambda _: True,
        backend=default_backend(),
        cache=cache,
    )


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------


def _numeric(features: Mapping[str, Any]) -> dict[str, np.ndarray]:
    out = {}
    for k, v in features.items():
        v = np.asarray(v)
        if v.dtype.kind not in "OSU":
            out[k] = v
    return out


def _chains(
    sequences: list[str],
    msas: Any,
    templates: Sequence[Mapping[str, np.ndarray] | None] | None,
    fetch_msas: bool,
) -> tuple[list[cf_features.ColabFoldChain], bool]:
    from mufold.msa_server import ChainAlignments, run_mmseqs2

    distinct = list(dict.fromkeys(sequences))
    unpaired: dict[str, str | None] = dict.fromkeys(distinct)
    paired: dict[str, str | None] = dict.fromkeys(distinct)
    single_sequence = False
    if isinstance(msas, str):  # a ColabFold A3M (e.g. genie3's complex MSA)
        seqs, _, unpaired_list, paired_list = cf_features.unserialize_a3m(msas, sequences[0])
        unpaired = dict(zip(seqs, unpaired_list, strict=True))
        if paired_list is not None:
            paired = dict(zip(seqs, paired_list[: len(seqs)], strict=True))
    elif isinstance(msas, Mapping):
        for seq in distinct:
            found = msas.get(seq)
            if isinstance(found, ChainAlignments):
                unpaired[seq], paired[seq] = found.unpaired, found.paired
            elif found is not None:
                unpaired[seq] = found
    elif msas is not None:
        chains = list(msas)
        if templates is not None:
            chains = [dataclasses.replace(c, templates=t) for c, t in zip(chains, templates, strict=True)]
        return chains, False
    elif fetch_msas:
        found = run_mmseqs2(distinct)
        unpaired = dict(zip(distinct, found, strict=True))
        if len(distinct) > 1:
            found = run_mmseqs2(distinct, pairing=True, use_env=False)
            paired = dict(zip(distinct, found, strict=True))
    else:
        single_sequence = True
    per_chain = list(templates) if templates is not None else [None] * len(sequences)
    chains = [
        cf_features.ColabFoldChain(seq, unpaired[seq], paired[seq], t)
        for seq, t in zip(sequences, per_chain, strict=True)
    ]
    return chains, single_sequence


def _align_job_paired_msas(job_chains: Sequence[ChainInput]) -> list[str | None]:
    check_copies(job_chains)
    unique: dict[tuple[str, bool], ChainInput] = {}
    for chain in job_chains:
        unique.setdefault((chain.sequence, chain.cyclic), chain)
    if len(unique) <= 1 or not any(isinstance(c.paired_msa, str) for c in unique.values()):
        return [None] * len(job_chains)

    parsed: dict[tuple[str, bool], tuple[list[str], list[str]]] = {}
    for key, chain in unique.items():
        if isinstance(chain.paired_msa, str):
            parsed[key] = parse_fasta(chain.paired_msa)
        else:
            parsed[key] = ([chain.sequence], ["query"])

    key_order_list = list(unique)
    keyed = any(has_pairing_keys(headers) for _, headers in parsed.values())
    aligned_by_key: dict[tuple[str, bool], str] = {}
    if keyed:
        per_chain: dict[tuple[str, bool], dict[str, list[str]]] = {}
        key_order: list[str] = []
        key_chains: dict[str, set[tuple[str, bool]]] = {}
        for key in key_order_list:
            p_seqs, p_headers = parsed[key]
            buckets: dict[str, list[str]] = {}
            for row_seq, header in zip(p_seqs[1:], p_headers[1:], strict=True):
                if not row_seq or set(row_seq) <= {"-"}:
                    continue
                pk = pairing_key(header)
                if pk is None:
                    continue
                if pk not in key_chains:
                    key_order.append(pk)
                    key_chains[pk] = set()
                key_chains[pk].add(key)
                buckets.setdefault(pk, []).append(row_seq)
            per_chain[key] = buckets

        shared_keys = [k for k in key_order if len(key_chains[k]) >= 2]
        shared_keys.sort(key=lambda k: len(key_chains[k]), reverse=True)
        rows_by_key: dict[tuple[str, bool], list[str]] = {key: [key[0]] for key in key_order_list}
        for pk in shared_keys:
            present = [key for key in key_order_list if pk in per_chain[key]]
            n_rows = min(len(per_chain[key][pk]) for key in present)
            for idx in range(n_rows):
                for key in key_order_list:
                    if pk in per_chain[key]:
                        rows_by_key[key].append(per_chain[key][pk][idx])
                    else:
                        rows_by_key[key].append("-" * len(key[0]))
        for key in key_order_list:
            lines = [f">query\n{rows_by_key[key][0]}"]
            lines.extend(f">pair_{i}\n{r}" for i, r in enumerate(rows_by_key[key][1:], start=1))
            aligned_by_key[key] = "\n".join(lines) + "\n"
    else:
        depths = {len(parsed[key][0]) for key, chain in unique.items() if isinstance(chain.paired_msa, str)}
        if len(depths) > 1:
            raise ValueError(
                f"ColabFold requires equal row counts across unkeyed paired MSAs (got depths {sorted(depths)}); "
                "add pairing keys (UniRef100_..._<k>/, key=<N>, or UniProt headers) or align rows first"
            )
        depth = next(iter(depths))
        for key, chain in unique.items():
            if isinstance(chain.paired_msa, str):
                aligned_by_key[key] = chain.paired_msa
            else:
                gap = "-" * len(chain.sequence)
                lines = [f">query\n{chain.sequence}", *(f">gap_{i}\n{gap}" for i in range(1, depth))]
                aligned_by_key[key] = "\n".join(lines) + "\n"

    return [aligned_by_key[(chain.sequence, chain.cyclic)] for chain in job_chains]


@with_precision
def predict(
    model: "Model | Pending[Model]",
    sequences: Assembly | str | Sequence[str],
    *,
    seed: int = 0,
    recycling_steps: int | None = None,
    msas: Any = None,
    fetch_msas: bool = False,
    templates: Any = None,
    kernel: TriangleKernel = "auto",
    max_msa: tuple[int, int] | None = None,
    single_query: bool = True,
    precision: Precision | None = None,
) -> "Prediction":
    """Accepts protein chains. Monomer MSAs may be separate A3Ms. Multimer MSAs use the combined A3M with chain lengths
    and copy counts in its header.
    """
    from mufold.models.alphafold2.inference import Prediction, _build_confidence, _chain_ids

    if isinstance(model, Pending):
        pending = model
        model = pending.shape
    else:
        pending = None
    job_chains = None
    source_job: Assembly | None = None
    if isinstance(sequences, Assembly):
        if msas is not None or templates is not None:
            raise TypeError("pass MSAs and templates on Protein entries when folding an Assembly")
        validate_job(
            sequences,
            multimer=model.multimer,
            model_name=model.name,
            config=model.config,
            colabfold_ptm=not model.multimer,
        )
        source_job = fetch_job_msas(sequences) if fetch_msas else sequences
        job_chains, _ = chains_from_job(source_job)
        seqs = [c.sequence for c in job_chains]
        chain_ids = _chain_ids(source_job)
    else:
        seqs = [sequences] if isinstance(sequences, str) else list(sequences)
        CAPABILITIES.validate([Protein(s) for s in seqs])
        (chain_ids,) = expand_chain_ids([(None, len(seqs))])
    options = dict(model.options)
    if recycling_steps is not None:
        options["num_recycle"] = resolve_recycling_steps(recycling_steps, default=options["num_recycle"])
    kernel = "xla" if kernel == "auto" else kernel
    is_complex = len(seqs) > 1
    rank_by = options["rank_by"]
    if rank_by == "auto":
        rank_by = "multimer" if is_complex else "plddt"
    if model.multimer:
        if job_chains is not None:
            aligned_paired = _align_job_paired_msas(job_chains)
            chains = [
                cf_features.ColabFoldChain(
                    c.sequence,
                    c.unpaired_msas[0] if c.unpaired_msas and isinstance(c.unpaired_msas[0], str) else None,
                    p_a3m,
                    c.templates,
                    cyclic=c.cyclic,
                )
                for c, p_a3m in zip(job_chains, aligned_paired, strict=True)
            ]
            single_sequence = not any(c.unpaired or c.paired for c in chains)
        else:
            chains, single_sequence = _chains(seqs, msas, templates, fetch_msas)
        use_templates = any(c.templates is not None for c in chains)
        limits = cf_config.msa_limits(
            model.name,
            single_sequence=single_sequence,
            use_templates=use_templates,
            max_msa=max_msa,
        )
        batch = cf_features.process_multimer_features(chains, min_num_seq=limits.pad_seq + 4)
        if single_query and not single_sequence:
            num_seqs = int(np.sum(batch["msa_mask"].max(-1) == 1))
            limits = cf_config.msa_limits(
                model.name,
                single_sequence=False,
                use_templates=use_templates,
                num_seqs=num_seqs,
                max_msa=max_msa,
            )
        batch = _numeric(batch)
        features = {k: np.asarray(batch[k]) for k in ("aatype", "residue_index", "asym_id")}
        features["asym_id"] = features["asym_id"] + 1  # prediction_atoms counts chains from 1
        asym_id = batch["asym_id"]
    else:
        if is_complex:
            raise ValueError(f"{model.name} folds one chain; use a multimer_v3 model")
        if job_chains is not None:
            if job_chains[0].templates is not None:
                raise NotImplementedError("ColabFold ptm templates are not supported")
            first_unpaired = job_chains[0].unpaired_msas[0] if job_chains[0].unpaired_msas else None
            a3m = first_unpaired if isinstance(first_unpaired, str) else None
        else:
            if templates is not None:
                raise NotImplementedError("ColabFold ptm templates are not supported")
            a3m = _monomer_a3m(seqs[0], msas, fetch_msas)
        limits = cf_config.msa_limits(model.name, single_sequence=a3m is None, max_msa=max_msa)
        if single_query and a3m is not None:
            num_seqs = len(parse_a3m(a3m).sequences)
            limits = cf_config.msa_limits(model.name, single_sequence=False, num_seqs=num_seqs, max_msa=max_msa)
        cfg = model.config.replace(
            {
                "data.eval.max_msa_clusters": limits.max_seq,
                "data.common.max_extra_msa": limits.max_extra_seq,
                "data.common.num_recycle": options["num_recycle"],
            }
        )
        cyclic = job_chains[0].cyclic if job_chains is not None else False
        _, batch = cf_features.monomer_features(seqs[0], a3m, cfg, random_seed=seed, cyclic=cyclic)
        batch = _numeric(batch)
        features = {k: np.asarray(batch[k][0]) for k in ("aatype", "residue_index")}
        asym_id = batch["asym_id"]
    cfg = cf_config.model_config(
        model.name,
        max_seq=limits.max_seq,
        max_extra_seq=limits.max_extra_seq,
        recycling_steps=options["num_recycle"],
        calc_extra_ptm=options["calc_extra_ptm"],
        use_bfloat16=options["use_bfloat16"],
    )
    model = pending.result() if pending is not None else model
    network = _network_for(model, cfg) if model.multimer else model.network
    result, recycles, passes = run_network(
        network,
        batch,
        seed=seed,
        num_recycle=options["num_recycle"],
        recycle_early_stop_tolerance=options["recycle_early_stop_tolerance"],
        stop_at_score=options["stop_at_score"],
        rank_by=rank_by,
        kernel=kernel,
        precision=None if options["use_bfloat16"] else "fp32",
    )
    seq_len = sum(len(s) for s in seqs)
    scores = cf_scores.scores_json(
        {**result, "structure_module": dict(result["structure_module"])},
        asym_id=np.asarray(asym_id),
        chain_ids=chain_ids,
        seq_len=seq_len,
        is_complex=is_complex,
        recycles=recycles,
        calc_extra_ptm=options["calc_extra_ptm"],
        use_probs_extra=options["use_probs_extra"],
    )
    head = result.pop("pae_matrix_with_logits", None)
    confidence_keys = (
        "plddt",
        "mean_plddt",
        "predicted_aligned_error",
        "max_predicted_aligned_error",
        "ptm",
        "iptm",
        "ranking_confidence",
        "tol",
    )
    raw_confidence = {k: np.asarray(result.pop(k)) for k in confidence_keys if k in result}
    if not is_complex:
        raw_confidence.pop("iptm", None)
    result.pop("aligned_confidence_probs", None)
    if head is not None:
        result["predicted_aligned_error"] = head
    return Prediction(
        model=model.name,
        sequences=seqs,
        chain_ids=chain_ids,
        features=features,
        result=result,
        confidence=_build_confidence(raw_confidence, features, result, colabfold_scores=scores),
        num_recycles=recycles,
        job=source_job,
        extra={
            "scores": scores,
            "passes": passes,
            "max_msa": (limits.max_seq, limits.max_extra_seq),
            "msa_depth": int(batch["msa"].shape[-2]) if "msa" in batch else None,
        },
    )


def _monomer_a3m(sequence: str, msas: Any, fetch: bool) -> str | None:
    from mufold.msa_server import ChainAlignments, run_mmseqs2

    if isinstance(msas, ChainAlignments):
        return msas.unpaired
    if isinstance(msas, str):
        return msas
    if msas is not None:
        return "".join(t if t.endswith("\n") else t + "\n" for t in msas) or None
    if fetch:
        return run_mmseqs2([sequence])[0]
    return None
