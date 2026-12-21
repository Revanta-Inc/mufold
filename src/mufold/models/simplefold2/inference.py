from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, NamedTuple, Unpack, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax
from jaxtyping import Array, Float
from tensorferry import Pending
from tensorferry.cache import CacheLike

from mufold.convert import check_weight_precision, load_prepare, load_weights_async, prepare_model
from mufold.distributions import DistanceDistribution
from mufold.job import Assembly
from mufold.models.esmc.model import EsmcModel
from mufold.models.simplefold2.catalog import (
    CATALOG,
    CONFIDENCE_CHECKPOINT,
    CONFIDENCE_HEAD_FILE,
    DEFAULT_E1,
    DEFAULT_ESMC,
    DEFAULT_MODEL,
)
from mufold.models.simplefold2.confidence.head import ConfidenceHead, SimpleFold2Confidence
from mufold.models.simplefold2.confidence.metrics import ConfidenceSummary, rank_samples, summarize_confidence
from mufold.models.simplefold2.config import (
    ConfidenceHeadConfig,
    ModelConfig,
    SamplerConfig,
    simplefold2_3b,
    simplefold2_confidence,
)
from mufold.models.simplefold2.data.constants import AF3_TOKENS
from mufold.models.simplefold2.data.featurize import JobFeatures, features_for_job, pad_features
from mufold.models.simplefold2.data.msa import sample_msa_inputs
from mufold.models.simplefold2.model.e1 import E1Model, E1Tokenizer, load_e1
from mufold.models.simplefold2.model.flow_transformer import BioMoleculeFlowTransformer
from mufold.models.simplefold2.model.plm import e1_hidden_states, esmc_hidden_states
from mufold.models.simplefold2.model.sampler import sample_structure
from mufold.nn.atoms import token_atom_table
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision, autocast, default_precision, precision_dtype, resolve_precision
from mufold.nn.scan import Stacked
from mufold.nn.stages import (
    StageCache,
    partition_params,
    release_device_weights,
    stage_compiler_options,
    staged_executables,
)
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
from mufold.padding import PadTo
from mufold.prediction import ConfidenceOutputs, RankedPrediction, Sample, make_sample
from mufold.progress import run_stage
from mufold.soft import (
    RoundedResidue,
    SoftInputs,
    encode_soft_channels,
    prepare_soft_inputs,
    resolve_soft_rows,
    rounded_metadata,
)
from mufold.weights import AUTO, Auto, checkpoint_path, combine_pending, resolve_catalog_checkpoint, resolve_model
from mufold.weights import path as weights_path

__all__ = [
    "DEFAULT_WEIGHTS",
    "FoldOptions",
    "PadTo",
    "Prediction",
    "SamplerConfig",
    "compilation_cache",
    "embed",
    "load_confidence_model",
    "load_e1",
    "load_model",
    "precompile",
    "predict",
    "prepare",
    "prepare_confidence",
]

DEFAULT_WEIGHTS = DEFAULT_MODEL
compilation_cache = StageCache()
_MODEL_FEATURE_KEYS = (
    "asym_id", "atom_to_token_map", "atom_to_tokatom_idx", "entity_id", "is_atomized",
    "is_atomized_atom_level", "is_dna", "is_ligand", "is_protein", "is_rna", "max_num_tokens",
    "ref_atom_name_chars", "ref_charge", "ref_element", "ref_mask", "ref_pos", "ref_space_uid",
    "residue_index", "resolved_atom_mask", "restype", "sym_id", "token_bonds_laplacian",
    "token_chiral_feats", "token_rep_atom_idxs", "token_pad_mask", "atom_pad_mask",
)  # fmt: skip


def _host_f32(x: Array) -> np.ndarray:
    return np.asarray(hpf_jax.to_numpy(x), dtype=np.float32)


def _without_plms(tree: Any) -> Any:
    return eqx.tree_at(lambda m: (m.esmc, m.e1), tree, (None, None), is_leaf=lambda x: x is None)


def _trunks(m: BioMoleculeFlowTransformer) -> tuple[Any, ...]:
    return (m.encoding_trunk.blocks, m.flow_trunk.blocks, m.atom_encoder.blocks, m.atom_decoder.blocks)


def _pack_swiglu(model: BioMoleculeFlowTransformer) -> BioMoleculeFlowTransformer:
    def pack(blocks: Any) -> Any:
        fn = lambda blk: eqx.tree_at(lambda b: b.mlp, blk, blk.mlp.with_packed_weights())  # noqa: E731
        return blocks.transform(fn) if isinstance(blocks, Stacked) else tuple(fn(blk) for blk in blocks)

    return eqx.tree_at(_trunks, model, replace_fn=pack)


def _prepare_trunks(model: BioMoleculeFlowTransformer, *, dtype: Any = None) -> BioMoleculeFlowTransformer:
    return prepare_model(model, _trunks, dtype=dtype)


def prepare(model: BioMoleculeFlowTransformer, *, dtype: Any = None) -> BioMoleculeFlowTransformer:
    """Pre-stack all four homogeneous trunks, pack SwiGLU ``[w1; w3]`` weights, and optionally cast projections."""
    esmc = None if model.esmc is None else model.esmc.prestacked()
    e1 = None if model.e1 is None else model.e1.prestacked()
    fold = _pack_swiglu(_prepare_trunks(_without_plms(model), dtype=dtype))
    return (
        fold
        if (esmc is None and e1 is None)
        else eqx.tree_at(lambda m: (m.esmc, m.e1), fold, (esmc, e1), is_leaf=lambda x: x is None)
    )


def prepare_confidence(model: SimpleFold2Confidence, *, dtype: Any = None) -> SimpleFold2Confidence:
    """Pre-stack the confidence trunk blocks and optionally cast projections."""
    return eqx.tree_at(lambda m: m.arch, model, prepare(model.arch, dtype=dtype))


def _validate_plm[M: (EsmcModel, E1Model)](
    plm: Pending[M] | M | None, cls: type[M], name: str, label: str, expected: tuple[int, int] | None = None
) -> M | None:
    if plm is None:
        return None
    shape = plm.shape if isinstance(plm, Pending) else plm
    if not isinstance(shape, cls):
        raise TypeError(f"{name} must be an {cls.__name__}, Pending[{cls.__name__}], or None")
    if expected is not None:
        if shape.config.hidden_size != expected[0]:
            raise ValueError(f"{label} hidden_size must match the fold config's {label} embedding dimension")
        if shape.config.num_hidden_layers + 1 != expected[1]:
            raise ValueError(f"{label} num_hidden_layers + 1 must match the fold config's {label} layer count")
    return shape


def load_model(
    weights: str | Path | None = DEFAULT_WEIGHTS,
    *,
    esmc: Pending[EsmcModel] | EsmcModel | Auto | None = AUTO,
    e1: Pending[E1Model] | E1Model | Auto | None = AUTO,
    config: ModelConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[BioMoleculeFlowTransformer]:
    """Stream a SimpleFold2 checkpoint (auto-loads ESM-C and E1 unless passed explicitly or ``None``)."""
    entry, source = resolve_catalog_checkpoint(weights, family="simplefold2", catalog=CATALOG, default=DEFAULT_WEIGHTS)
    config = config or (entry.config() if entry is not None else simplefold2_3b())
    esmc_expected = (config.resolved_plm_dims[1], config.resolved_plm_num_layers[1])
    e1_expected = (config.resolved_plm_dims[0], config.resolved_plm_num_layers[0])
    esmc_shape = None if isinstance(esmc, Auto) else _validate_plm(esmc, EsmcModel, "esmc", "ESM-C", esmc_expected)
    e1_shape = None if isinstance(e1, Auto) else _validate_plm(e1, E1Model, "e1", "E1", e1_expected)

    shape = eqx.filter_eval_shape(BioMoleculeFlowTransformer, config, key=jax.random.key(0))
    prep = load_prepare(
        _prepare_trunks, stacked=stacked, precision=precision, default=default_precision(non_mlx="fp32")
    )
    with ExitStack() as stack:
        pending = load_weights_async(shape, source, prepare=prep, cache=cache)
        fold = stack.enter_context(pending.then(_pack_swiglu, shape=eqx.filter_eval_shape(_pack_swiglu, pending.shape)))
        owned: list[Pending[Any]] = [fold]

        def resolve_auto(
            val: Any, cls: Any, arg: str, label: str, exp: tuple[int, int], load_fn: Any
        ) -> tuple[Any, Any]:
            if not isinstance(val, Auto):
                return val, _validate_plm(val, cls, arg, label, exp)
            handle = stack.enter_context(load_fn())
            owned.append(handle)
            return handle, _validate_plm(handle, cls, arg, label, exp)

        def load_default_esmc() -> Pending[EsmcModel]:
            from mufold.models.esmc.loading import load_model as load_esmc

            return load_esmc(weights_path("esmc", entry.esmc if entry else DEFAULT_ESMC), stacked=True, cache=cache)

        esmc_handle, esmc_shape = resolve_auto(esmc, EsmcModel, "esmc", "ESM-C", esmc_expected, load_default_esmc)
        e1_handle, e1_shape = resolve_auto(
            e1,
            E1Model,
            "e1",
            "E1",
            e1_expected,
            lambda: load_e1(weights_path("e1", entry.e1 if entry else DEFAULT_E1), stacked=True, cache=cache),
        )
        stack.pop_all()

    if esmc_handle is None and e1_handle is None:
        return fold
    return combine_pending(
        lambda _: eqx.tree_at(
            lambda m: (m.esmc, m.e1),
            fold.result(),
            (
                None if esmc_handle is None else resolve_model(esmc_handle),
                None if e1_handle is None else resolve_model(e1_handle),
            ),
            is_leaf=lambda x: x is None,
        ),
        shape=eqx.tree_at(lambda m: (m.esmc, m.e1), fold.shape, (esmc_shape, e1_shape), is_leaf=lambda x: x is None),
        owned=owned,
    )


def load_confidence_model(
    weights: str | Path | None = None,
    *,
    trunk_config: ModelConfig | None = None,
    head_config: ConfidenceHeadConfig | None = None,
    stacked: bool = True,
    precision: Precision | None = None,
    cache: CacheLike = None,
) -> Pending[SimpleFold2Confidence]:
    """Stream SimpleFold2-Confidence (live 3B trunk + 4-block confidence head)."""
    default_trunk, default_head = simplefold2_confidence()
    default_prec = default_precision(non_mlx="fp32")
    pending_trunk = load_weights_async(
        eqx.filter_eval_shape(BioMoleculeFlowTransformer, trunk_config or default_trunk, key=jax.random.key(0)),
        checkpoint_path(weights, "simplefold2", CONFIDENCE_CHECKPOINT, "model.safetensors.index.json"),
        prepare=load_prepare(_prepare_trunks, stacked=stacked, precision=precision, default=default_prec),
        cache=cache,
    )
    pending_trunk = pending_trunk.then(_pack_swiglu, shape=eqx.filter_eval_shape(_pack_swiglu, pending_trunk.shape))
    with ExitStack() as stack:
        stack.enter_context(pending_trunk)
        pending_head = load_weights_async(
            eqx.filter_eval_shape(ConfidenceHead, head_config or default_head, key=jax.random.key(0)),
            checkpoint_path(weights, "simplefold2", CONFIDENCE_CHECKPOINT, CONFIDENCE_HEAD_FILE),
            prepare=load_prepare(
                lambda h, dtype=None: prepare_model(h, dtype=dtype),
                stacked=False,
                precision=precision,
                default=default_prec,
            ),
            cache=cache,
        )
        stack.pop_all()
    return combine_pending(
        lambda _: SimpleFold2Confidence(arch=pending_trunk.result(), head=pending_head.result()),
        shape=SimpleFold2Confidence(arch=pending_trunk.shape, head=pending_head.shape),
        owned=(pending_trunk, pending_head),
    )


@dataclass(frozen=True, slots=True)
class Prediction(RankedPrediction):
    coords: Float[Array, "num_samples n_atom 3"]
    job: JobFeatures
    confidence: ConfidenceOutputs | None = None
    distogram_logits: Float[Array, "num_samples n_token n_token n_bins"] | None = None
    summaries: tuple[ConfidenceSummary, ...] = ()
    rounded_residues: tuple[RoundedResidue, ...] = ()

    @property
    def metadata(self) -> dict[str, Any]:
        return rounded_metadata(self.rounded_residues)

    @property
    def ranking(self) -> np.ndarray:
        return rank_samples(list(self.summaries)) if self.summaries else np.arange(len(self.coords), dtype=np.int64)

    @property
    def distogram_distribution(self) -> DistanceDistribution | None:
        if self.distogram_logits is None:
            return None
        logits = np.asarray(self.distogram_logits[int(self.best)])
        edges = np.linspace(2.0, 22.0, logits.shape[-1] + 1, dtype=np.float32)
        return DistanceDistribution(
            logits,
            bins=0.5 * (edges[:-1] + edges[1:]),
            boundaries=edges[1:-1],
            token_mask=self.job.token_mask[self.job.token_mask],
            token_index=np.arange(self.job.n_token, dtype=np.int64),
            atom_token=self.job.compact_atom_token,
            asym_id=self.job.asym_id,
        )

    def samples(self) -> list[Sample]:
        coords, atom_token = np.asarray(self.coords)[:, self.job.atom_mask], self.job.compact_atom_token
        summaries: Sequence[ConfidenceSummary | None] = self.summaries or [None] * len(coords)
        return [
            make_sample(
                index=i,
                atoms=self.job.atom_array,
                coords=coords[i],
                atom_token=atom_token,
                token_mol_type=self.job.token_mol_type,
                components=self.job.components,
                plddt_atom=None if s is None else s.plddt_atom,
                pae=None if s is None else s.pae,
                pde=None if s is None else s.pde,
                ptm=None if s is None else s.ptm,
                iptm=None if s is None else s.iptm,
                ranking_score=None if s is None else s.ranking_score,
                summary=None
                if s is None
                else {f.name: getattr(s, f.name) for f in fields(s) if f.name not in {"plddt_atom", "pae", "pde"}},
                chain_ptm=None if s is None else s.chain_ptm,
                chain_pair_iptm=None if s is None else s.chain_pair_iptm,
            )
            for i, s in enumerate(summaries)
        ]


class FoldOptions(PredictionOptions, total=False):
    sampler: SamplerConfig | None
    confidence_model: Pending[SimpleFold2Confidence] | SimpleFold2Confidence | None
    esm_layers: Sequence[Array | np.ndarray] | None
    per_sample_esm_layers: Sequence[Sequence[Array | np.ndarray]] | None
    smiles_seed: int
    smiles_to_ccd: bool


def _embed_samples(
    esmc: Pending[EsmcModel] | EsmcModel | None,
    e1: Pending[E1Model] | E1Model | None,
    prepared: JobFeatures,
    cfg: ModelConfig,
    *,
    n_samples: int,
    base_seed: int,
    precision: Precision,
    soft_probs_by_pos: Mapping[tuple[str, int], np.ndarray] | None = None,
    lm_input: Literal["soft", "hard"] = "soft",
) -> list[tuple[np.ndarray, np.ndarray]]:
    has_msa = bool(prepared.chain_msas)
    loaded_e1 = e1.result() if isinstance(e1, Pending) else e1
    if loaded_e1 is None:
        e1_list = [
            np.zeros((1, prepared.n_token, cfg.resolved_plm_num_layers[0], cfg.resolved_plm_dims[0]), np.float32)
        ]
    else:
        tok = E1Tokenizer(max_num_positions_within_seq=cfg.plm.e1_max_query_len)
        e1_list = []
        for i in range(n_samples if has_msa else 1):
            msa_in = sample_msa_inputs(
                full_seqs=prepared.full_seqs,
                seq_scatter_idxs=prepared.seq_scatter_idxs,
                chain_msas=prepared.chain_msas,
                rng=np.random.default_rng(base_seed + i),
                n_msa=cfg.plm.n_msa,
                max_msa_seqlen=cfg.plm.max_msa_seqlen,
                max_context_tokens=cfg.plm.max_msa_context_tokens,
                e1_max_query_len=cfg.plm.e1_max_query_len,
                tokenizer=tok,
            )
            e1_list.append(
                e1_hidden_states(
                    loaded_e1,
                    n_tokens=prepared.n_token,
                    e1_batch=msa_in["e1_batch"],
                    e1_chains=msa_in["e1_chains"],
                    e1_query_mask=msa_in["e1_query_mask"],
                    seq_gather_idxs=prepared.seq_gather_idxs,
                    seq_scatter_idxs=prepared.seq_scatter_idxs,
                    precision=precision,
                    soft_probs_by_pos=soft_probs_by_pos,
                    lm_input=lm_input,
                )
            )
        release_device_weights(partition_params(loaded_e1)[0], n_tokens=prepared.n_token)

    loaded_esmc = esmc.result() if isinstance(esmc, Pending) else esmc
    if loaded_esmc is None:
        esmc_raw = np.zeros((1, prepared.n_token, cfg.resolved_plm_num_layers[1], cfg.resolved_plm_dims[1]), np.float32)
    else:
        esmc_raw = esmc_hidden_states(
            loaded_esmc,
            n_tokens=prepared.n_token,
            is_protein=prepared.features["is_protein"],
            full_seqs=prepared.full_seqs,
            seq_gather_idxs=prepared.seq_gather_idxs,
            seq_scatter_idxs=prepared.seq_scatter_idxs,
            prot_seq=prepared.prot_seq,
            max_chain_len=cfg.plm.esmc_max_full_seq_len,
            max_total_len=cfg.plm.esmc_max_total_seq_len,
            precision=precision,
            soft_probs_by_pos=soft_probs_by_pos,
            lm_input=lm_input,
        )
        release_device_weights(partition_params(loaded_esmc)[0], n_tokens=prepared.n_token)
    return [(e1_list[0], esmc_raw)] * n_samples if len(e1_list) == 1 else [(e1_raw, esmc_raw) for e1_raw in e1_list]


@overload
def embed(
    esmc: Pending[EsmcModel] | EsmcModel | None,
    e1: Pending[E1Model] | E1Model | None,
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    num_samples: None = None,
    config: ModelConfig | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def embed(
    esmc: Pending[EsmcModel] | EsmcModel | None,
    e1: Pending[E1Model] | E1Model | None,
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    num_samples: int,
    config: ModelConfig | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]: ...


def embed(
    esmc: Pending[EsmcModel] | EsmcModel | None,
    e1: Pending[E1Model] | E1Model | None,
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    num_samples: int | None = None,
    config: ModelConfig | None = None,
    precision: Precision | None = None,
    soft_inputs: SoftInputs | None = None,
) -> tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]]:
    """Compute raw per-layer ``(e1_layers, esmc_layers)`` for ``job`` so PLMs can be released before folding."""
    if esmc is None and e1 is None:
        raise ValueError("pass at least one of esmc or e1 to embed()")
    _validate_plm(esmc, EsmcModel, "esmc", "ESM-C")
    _validate_plm(e1, E1Model, "e1", "E1")
    cfg = config or simplefold2_3b()
    prepared, _, probs_by_pos = _resolve_job(
        job, soft_inputs, ref_scale=cfg.ref_scale, chirality_include_non_ligand=cfg.chirality_include_non_ligand
    )
    samples = _embed_samples(
        esmc,
        e1,
        prepared,
        cfg,
        n_samples=1 if num_samples is None else num_samples,
        base_seed=random_seed(key),
        precision=resolve_precision(precision),
        soft_probs_by_pos=probs_by_pos,
        lm_input="soft" if soft_inputs is None else soft_inputs.lm_input,
    )
    return samples[0] if num_samples is None else samples


def _bind_stages(static: BioMoleculeFlowTransformer, options: Mapping[str, Any]) -> tuple[Any, Any]:
    prec, sampler, scale, padded = options["precision"], options["sampler"], options["scale"], options["padded"]

    def encode(params: Any, feats: dict[str, Array], esm_layers: tuple[Array, ...]) -> tuple[Array, Array]:
        with autocast(precision_dtype(prec)):
            return eqx.combine(params, static).encode(
                feats, esm_layers=esm_layers, token_mask=feats["token_pad_mask"] if padded else None
            )

    def sample(params: Any, feats: dict[str, Array], enc: Array, res_feat: Array, key: Array) -> Array:
        with autocast(precision_dtype(prec)):
            return sample_structure(
                eqx.combine(params, static),
                enc,
                res_feat,
                feats,
                key=key,
                sampler=sampler,
                scale=scale,
                token_mask=feats["token_pad_mask"] if padded else None,
                atom_mask=feats["atom_pad_mask"] if padded else None,
            )

    return encode, sample


def _bind_confidence(static: SimpleFold2Confidence, options: Mapping[str, Any]) -> tuple[Any]:
    prec, kernel, padded = options["precision"], options["trimul_kernel"], options["padded"]

    def score_one(
        params: Any, coords: Array, feats: dict[str, Array], esm_layers: tuple[Array, ...]
    ) -> dict[str, Array]:
        with autocast(precision_dtype(prec)):
            return eqx.combine(params, static)(
                coords[None],
                feats,
                esm_layers=esm_layers,
                token_mask=feats["token_pad_mask"] if padded else None,
                atom_mask=feats["atom_pad_mask"] if padded else None,
                kernel=kernel,
            )

    return (score_one,)


def _batched_features(prepared: JobFeatures, pad_to: PadTo | None, *, abstract: bool = False) -> dict[str, Any]:
    raw = pad_features(prepared.features, pad_to) if pad_to is not None else prepared.features
    wrap = (
        (lambda a: jax.ShapeDtypeStruct(a.shape, jax.dtypes.canonicalize_dtype(a.dtype))) if abstract else jnp.asarray
    )
    out: dict[str, Any] = {k: wrap(raw[k][None]) for k in _MODEL_FEATURE_KEYS if k in raw}
    ta_idx, ta_mask = token_atom_table(
        raw["atom_to_token_map"],
        raw["atom_pad_mask"],
        len(raw["residue_index"]),
        width=None if pad_to is None else pad_to.token_atoms,
    )
    out["token_atom_index"], out["token_atom_mask"] = wrap(ta_idx), wrap(ta_mask)
    return out


def _pad_sample_layers(
    samples: Sequence[Sequence[Array | np.ndarray]], n_tokens: int, target_tokens: int
) -> list[tuple[Array, ...]]:
    pad = target_tokens - n_tokens

    def pad_one(layers: Sequence[Array | np.ndarray]) -> tuple[Array, ...]:
        out = []
        for x in layers:
            arr = jnp.asarray(x)
            arr = arr[None] if arr.ndim == 3 else arr
            out.append(jnp.pad(arr, ((0, 0), (0, pad), (0, 0), (0, 0))) if pad > 0 else arr)
        return tuple(out)

    if len(samples) > 1 and all(item is samples[0] for item in samples[1:]):
        return [pad_one(samples[0])] * len(samples)
    return [pad_one(item) for item in samples]


def _resolve_job(
    job: Assembly | JobFeatures,
    soft_inputs: SoftInputs | None = None,
    *,
    smiles_seed: int = 0,
    smiles_to_ccd: bool = True,
    ref_scale: float = 5.0,
    chirality_include_non_ligand: bool = False,
) -> tuple[JobFeatures, tuple[RoundedResidue, ...], dict[tuple[str, int], np.ndarray] | None]:
    featurize = lambda a: features_for_job(  # noqa: E731
        a,
        smiles_seed=smiles_seed,
        smiles_to_ccd=smiles_to_ccd,
        ref_scale=ref_scale,
        chirality_include_non_ligand=chirality_include_non_ligand,
    )
    if soft_inputs is not None:
        return prepare_soft_inputs(job, soft_inputs, featurize)
    return (featurize(job) if isinstance(job, Assembly) else job), (), None


class _PreparedRun(NamedTuple):
    prepared: JobFeatures
    rounded: tuple[RoundedResidue, ...]
    probs_by_pos: dict[tuple[str, int], np.ndarray] | None
    sampler: SamplerConfig
    precision: Precision
    trimul_kernel: TriangleKernel
    statics: dict[str, Any]


def _prepare_job(shape: BioMoleculeFlowTransformer, job: Assembly | JobFeatures, options: FoldOptions) -> _PreparedRun:
    validate_fold_options(options, FoldOptions)
    sampler = sampling_config(
        options.get("sampler") or shape.config.sampler,
        sampling_steps=options.get("sampling_steps"),
        num_samples=options.get("num_samples"),
    )
    precision = resolve_precision(options.get("precision"), default=default_precision(non_mlx="fp32"))
    check_weight_precision(shape, precision)
    trimul_kernel, _ = resolve_triangle_kernels(options)
    prepared, rounded, probs_by_pos = _resolve_job(
        job,
        options.get("soft_inputs"),
        smiles_seed=options.get("smiles_seed", 0),
        smiles_to_ccd=options.get("smiles_to_ccd", True),
        ref_scale=shape.config.ref_scale,
        chirality_include_non_ligand=shape.config.chirality_include_non_ligand,
    )
    statics = {
        "precision": precision,
        "sampler": sampler,
        "scale": shape.config.scale,
        "padded": options.get("pad_to") is not None,
    }
    return _PreparedRun(prepared, rounded, probs_by_pos, sampler, precision, trimul_kernel, statics)


def _compile_stages(
    shape: BioMoleculeFlowTransformer,
    feats: Any,
    esm_layers: Any,
    key_spec: Any,
    statics: Mapping[str, Any],
    target_tokens: int,
) -> tuple[Any, Any]:
    with hpf_jax.allow_fp8(False):
        return staged_executables(
            compilation_cache,
            shape,
            (feats, esm_layers, key_spec),
            statics,
            bind=_bind_stages,
            options=stage_compiler_options(2, tuned=1),
            plan=lambda p, arrs: (
                lambda _: (p, arrs[0], arrs[1]),
                lambda outs: (p, arrs[0], outs[0][0], outs[0][1], arrs[2]),
            ),
            token_count=target_tokens,
        )


def precompile(
    model: BioMoleculeFlowTransformer | Pending[BioMoleculeFlowTransformer],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> None:
    """Compile the ``encode`` and ``sample`` stages without transferring weights or feature arrays."""
    fold_shape = _without_plms(model.shape if isinstance(model, Pending) else model)
    run = _prepare_job(fold_shape, job, options)
    pad_to = options.get("pad_to")
    target_tokens = run.prepared.n_token if pad_to is None else pad_to.tokens
    esm_abs = tuple(
        jax.ShapeDtypeStruct((1, target_tokens, n_l, d), jnp.float32)
        for n_l, d in zip(fold_shape.config.resolved_plm_num_layers, fold_shape.config.resolved_plm_dims, strict=True)
    )
    k = random_key(key)
    _compile_stages(
        fold_shape,
        _batched_features(run.prepared, pad_to, abstract=True),
        esm_abs,
        jax.ShapeDtypeStruct(k.shape, k.dtype),
        run.statics,
        target_tokens,
    )


def _precomputed_plm_layers(
    prepared: JobFeatures, options: FoldOptions, *, n_samples: int, target_tokens: int
) -> list[tuple[Array, ...]] | None:
    if (per_sample := options.get("per_sample_esm_layers")) is not None:
        if len(per_sample) != n_samples:
            raise ValueError(f"per_sample_esm_layers length {len(per_sample)} != num_samples {n_samples}")
        return _pad_sample_layers(per_sample, prepared.n_token, target_tokens)
    if (shared := options.get("esm_layers")) is not None:
        return _pad_sample_layers([shared] * n_samples, prepared.n_token, target_tokens)
    return None


def predict(
    model: BioMoleculeFlowTransformer | Pending[BioMoleculeFlowTransformer],
    job: Assembly | JobFeatures,
    *,
    key: RandomKey = 0,
    **options: Unpack[FoldOptions],
) -> Prediction:
    """Predict all-atom structures with SimpleFold2, optionally scoring with SimpleFold2-Confidence."""
    loading = isinstance(model, Pending)
    shape = model.shape if loading else model
    fold_shape = _without_plms(shape)
    run = _prepare_job(fold_shape, job, options)
    prepared, sampler = run.prepared, run.sampler
    keep_logits, pad_to = should_keep_confidence_logits(options), options.get("pad_to")
    target_tokens, n_samples = prepared.n_token if pad_to is None else pad_to.tokens, sampler.num_samples
    base_key = random_key(key)
    sample_keys = jax.random.split(base_key, n_samples)

    per_sample_layers = _precomputed_plm_layers(prepared, options, n_samples=n_samples, target_tokens=target_tokens)
    if per_sample_layers is None and shape.esmc is None and shape.e1 is None:
        raise ValueError(
            "this model has no ESM-C or E1: load them (`load_model(esmc=..., e1=...)`) or pass `esm_layers`"
        )

    soft_inputs = options.get("soft_inputs")
    feats = _batched_features(prepared, pad_to, abstract=False)
    if soft_inputs is not None and run.probs_by_pos is not None:
        rows, probs = resolve_soft_rows(prepared, run.probs_by_pos)
        channels = encode_soft_channels(probs, soft_inputs, tuple(range(20)), len(AF3_TOKENS))
        feats["restype"] = feats["restype"].at[0, jnp.asarray(rows, dtype=jnp.int32)].set(channels.residues)

    if per_sample_layers is not None:
        encode_stage, sample_stage = _compile_stages(
            fold_shape, feats, per_sample_layers[0], sample_keys[0], run.statics, target_tokens
        )
        network = model.result() if loading else model
    else:
        network = model.result() if loading else model
        raw_samples = _embed_samples(
            network.esmc,
            network.e1,
            prepared,
            shape.config,
            n_samples=n_samples,
            base_seed=random_seed(base_key),
            precision=resolve_precision(options.get("precision")),
            soft_probs_by_pos=run.probs_by_pos,
            lm_input="soft" if soft_inputs is None else soft_inputs.lm_input,
        )
        per_sample_layers = _pad_sample_layers(raw_samples, prepared.n_token, target_tokens)
        encode_stage, sample_stage = _compile_stages(
            fold_shape, feats, per_sample_layers[0], sample_keys[0], run.statics, target_tokens
        )

    params, _ = partition_params(_without_plms(network))
    shared_layers = all(layer is per_sample_layers[0] for layer in per_sample_layers[1:])
    cached_enc: tuple[Array, Array] | None = None
    coords_list: list[np.ndarray] = []
    with hpf_jax.allow_fp8(False):
        for i in range(n_samples):
            if shared_layers and cached_enc is not None:
                enc_latent, res_feat = cached_enc
            else:
                enc_latent, res_feat = run_stage("encode", encode_stage, params, feats, per_sample_layers[i])
                if shared_layers:
                    cached_enc = (enc_latent, res_feat)
            xyz = run_stage(
                "sample",
                sample_stage,
                params,
                feats,
                enc_latent,
                res_feat,
                sample_keys[i],
                total=sampler.num_steps,
                unit="steps",
            )
            coords_list.append(_host_f32(xyz[: prepared.n_atom]))
    coords = np.stack(coords_list, axis=0)

    if (conf_model := options.get("confidence_model")) is None:
        return Prediction(coords=jnp.asarray(coords), job=prepared, rounded_residues=run.rounded)

    conf_loading = isinstance(conf_model, Pending)
    conf_shape = conf_model.shape if conf_loading else conf_model
    n_atom_alloc = int(feats["ref_pos"].shape[1])
    with hpf_jax.allow_fp8(False):
        (conf_stage,) = staged_executables(
            compilation_cache,
            conf_shape,
            (jax.ShapeDtypeStruct((n_atom_alloc, 3), jnp.float32), feats, per_sample_layers[0]),
            {"precision": run.precision, "trimul_kernel": run.trimul_kernel, "padded": pad_to is not None},
            bind=_bind_confidence,
            options=stage_compiler_options(1, tuned=None),
            plan=lambda p, arrs: (lambda _: (p, arrs[0], arrs[1], arrs[2]),),
            token_count=target_tokens,
        )
        conf_params, _ = partition_params(conf_model.result() if conf_loading else conf_model)

        n_tok_real, n_atom_real = prepared.n_token, prepared.n_atom
        is_poly_tok = prepared.features["is_protein"] | prepared.features["is_dna"] | prepared.features["is_rna"]
        summaries, raw_logits, distos = [], [], []
        for i in range(n_samples):
            xyz_centered = coords[i] - coords[i].mean(axis=0, keepdims=True)
            xyz_in = np.zeros((n_atom_alloc, 3), dtype=np.float32) if n_atom_alloc > n_atom_real else xyz_centered
            if n_atom_alloc > n_atom_real:
                xyz_in[:n_atom_real] = xyz_centered
            out = run_stage("confidence", conf_stage, conf_params, jnp.asarray(xyz_in), feats, per_sample_layers[i])
            pae_l = _host_f32(out["pae_logits"][0, :n_tok_real, :n_tok_real])
            pde_l = _host_f32(out["pde_logits"][0, :n_tok_real, :n_tok_real])
            dist_l = _host_f32(out["distogram_logits"][0, :n_tok_real, :n_tok_real])
            plddt = _host_f32(out["plddt"][0, :n_atom_real])
            distos.append(dist_l)
            if keep_logits:
                raw_logits.append(
                    {
                        "pae_logits": pae_l,
                        "pde_logits": pde_l,
                        "plddt_logits": _host_f32(out["plddt_logits"][0, :n_atom_real]),
                    }
                )
            summaries.append(
                summarize_confidence(
                    atom_array=prepared.atom_array,
                    coords=xyz_centered,
                    plddt=plddt,
                    pae_logits=pae_l,
                    pde_logits=pde_l,
                    distogram_logits=dist_l,
                    has_frame=prepared.has_frame,
                    asym_id=prepared.features["asym_id"],
                    atom_to_token_map=prepared.features["atom_to_token_map"],
                    token_rep_atom_idxs=prepared.features["token_rep_atom_idxs"],
                    is_ligand=prepared.features["is_ligand"],
                    is_polymer=is_poly_tok,
                )
            )

    st = tuple(summaries)
    conf_out = ConfidenceOutputs(
        plddt_token=None,
        plddt_atom=np.stack([s.plddt_atom for s in st]),
        plddt_logits=np.stack([r["plddt_logits"] for r in raw_logits]) if keep_logits else None,
        pae=np.stack([s.pae for s in st]),
        pae_logits=np.stack([r["pae_logits"] for r in raw_logits]) if keep_logits else None,
        pde=np.stack([s.pde for s in st]),
        pde_logits=np.stack([r["pde_logits"] for r in raw_logits]) if keep_logits else None,
        ptm=np.array([s.ptm for s in st], np.float32),
        iptm=np.array([0.0 if s.iptm is None else s.iptm for s in st], np.float32),
        ranking_score=np.array([s.ranking_score for s in st], np.float32),
        has_clash=np.array([s.has_clash for s in st], bool),
        disorder=np.array([s.fraction_disordered for s in st], np.float32),
        extra={
            "gpde": np.array([s.gpde for s in st], np.float32),
            "complex_iplddt": np.array([s.complex_iplddt for s in st], np.float32),
            "complex_ipde": np.array([np.nan if s.complex_ipde is None else s.complex_ipde for s in st], np.float32),
        },
    )
    return Prediction(
        coords=jnp.asarray(coords),
        job=prepared,
        confidence=conf_out,
        distogram_logits=jnp.asarray(np.stack(distos, axis=0)),
        summaries=st,
        rounded_residues=run.rounded,
    )
