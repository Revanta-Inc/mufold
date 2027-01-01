"""Model-agnostic design task adapters for all 8 mufold folding ports."""

from __future__ import annotations

import importlib
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from highpairformer import jax as hpf_jax

from mufold.alphabet import AMINO_ACIDS
from mufold.design import structure as st_loss
from mufold.design.evaluation import EvaluationOptions, GradientPolicy, StructureDesignLoss, matmul_precision_scope
from mufold.design.optimizers import COMPILER_OPTIONS
from mufold.design.structure import OutputLoss
from mufold.job import Assembly, Protein
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold_bench._common import resolve_csv, trim_a3m
from mufold_bench.accuracy.manifest import DEFAULT_MANIFEST_PATH, default_cache_dir, ensure_target_files, load_manifest

ALL_MODELS: tuple[str, ...] = (
    "boltz2",
    "esmfold2:fast",
    "esmfold2",
    "opendde2",
    "protenix2",
    "mol1",
    "promera",
    "bioemu2",
)
type MatmulPrecision = Literal["default", "high", "highest"] | None

_DEFAULT_WEIGHTS = {"opendde2": "opendde-v2", "protenix2": "protenix-v2", "mol1": "mol-1-base"}
_LOSS_SPECS: dict[str, tuple[str, str, str]] = {
    "esmfold2": ("esmfold2", "ESMFold2DesignFeatures", "ESMFold2DesignLoss"),
    "esmfold2:fast": ("esmfold2", "ESMFold2DesignFeatures", "ESMFold2DesignLoss"),
    "opendde2": ("opendde", "OpenDDEDesignFeatures", "OpenDDEDesignLoss"),
    "protenix2": ("protenix2", "ProtenixDesignFeatures", "ProtenixDesignLoss"),
    "mol1": ("protenix2", "ProtenixDesignFeatures", "ProtenixDesignLoss"),
    "promera": ("promera", "PromeraDesignFeatures", "PromeraDesignLoss"),
    "bioemu2": ("bioemu2", "BioEmu2DesignFeatures", "BioEmu2DesignLoss"),
}


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """Knobs shared across all folding ports when instantiating a design loss."""

    precision: Precision = "fp32"
    kernel: TriangleKernel = "xla"
    remat: bool = True
    recycling_steps: int = 0
    stop_recycling_gradient: bool = True
    coordinate_gradients: bool = False
    sampling_steps: int = 2
    num_samples: int = 1
    batch_size: int | None = 1
    straight_through: tuple[str, ...] = ()
    lm_input: Literal["soft", "hard"] = "soft"
    lm_dropout: float | None = 0.0
    matmul_precision: MatmulPrecision = "highest"
    augment_geometry: bool = False

    def evaluation_options(self, *, boltz2_legacy: bool = False) -> EvaluationOptions:
        return EvaluationOptions(
            recycling_steps=self.recycling_steps,
            sampling_steps=self.sampling_steps,
            num_samples=self.num_samples,
            batch_size=self.batch_size,
            remat=self.remat,
            randomness="boltz2_legacy" if boltz2_legacy else "independent",
            sample_aux="multiple" if boltz2_legacy else "always",
            matmul_precision=self.matmul_precision,
        )

    def gradient_policy(self) -> GradientPolicy:
        return GradientPolicy(
            stop_recycling_gradient=self.stop_recycling_gradient, coordinate_gradients=self.coordinate_gradients
        )


@dataclass(frozen=True, slots=True)
class DesignTask:
    target_id: str
    job: Assembly
    binder_chain_id: str
    binder_sequence: str
    binder_length: int
    is_complex: bool
    init_sequence: jax.Array


@dataclass
class ModelBundle:
    """Loaded fp32 model weights + cached port featurization and templates."""

    model_name: str
    task: DesignTask
    model: Any
    job_features: Any
    binder_rows: np.ndarray
    atom_templates: Any = None
    _pending: Any = None
    _aux_pendings: tuple[Any, ...] = ()

    @property
    def distogram_bins(self) -> int:
        if self.model_name in ("esmfold2", "esmfold2:fast"):
            return int(self.model.config.structure_head.distogram_bins)
        attr = {"bioemu2": "num_bins_distogram", "opendde2": "no_bins"}.get(self.model_name)
        return int(getattr(self.model.config, attr)) if attr else 64

    def close(self) -> None:
        for p in (self._pending, *self._aux_pendings):
            if p is not None and hasattr(p, "close"):
                p.close()

    def __enter__(self) -> ModelBundle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def resolve_model_names(spec: str | Sequence[str]) -> tuple[str, ...]:
    """Expand ``all`` or a comma-separated list into canonical model names."""
    return resolve_csv(spec, ALL_MODELS, ALL_MODELS, "model")


def make_smooth_simplex_sequence(sequence: str, *, seed: int = 42, peak_weight: float = 0.55) -> jax.Array:
    """Interior simplex probabilities ``[L, 20]`` with a wide argmax margin for smooth FD."""
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    idx = np.asarray([aa_to_idx.get(ch, 0) for ch in sequence], dtype=np.int32)
    rows = np.arange(len(idx))
    noise = np.random.default_rng(seed).uniform(0.6, 1.4, size=(len(idx), len(AMINO_ACIDS))).astype(np.float64)
    noise[rows, idx] = 0.0
    probs = (1.0 - peak_weight) * (noise / np.maximum(noise.sum(axis=-1, keepdims=True), 1e-12))
    probs[rows, idx] = peak_weight
    return jnp.asarray(probs / probs.sum(axis=-1, keepdims=True), dtype=jnp.float32)


def build_design_task(
    target_id: str = "1brs",
    *,
    binder_length: int = 12,
    use_msa: bool = True,
    max_msa_rows: int = 64,
    local_only: bool = False,
    cache_dir: Path | None = None,
    manifest_path: Path | None = None,
    seed: int = 42,
) -> DesignTask:
    """Build a compact real-sequence design ``Assembly`` from a frozen accuracy manifest target."""
    manifest = load_manifest(DEFAULT_MANIFEST_PATH if manifest_path is None else manifest_path)
    target = manifest.by_id(target_id)
    proteins = [
        (e.chain_ids[0], e.sequence, e.msa_unpaired) for e in target.entities if e.kind == "protein" and e.sequence
    ]
    if not proteins:
        raise ValueError(f"target {target.target_id!r} contains no protein chains")

    is_complex = len(proteins) >= 2
    if is_complex:
        (t_cid, t_seq, t_msa_rel), (b_cid, full_b_seq, _) = sorted(proteins[:2], key=lambda x: len(x[1]), reverse=True)
        if not (4 <= binder_length <= len(full_b_seq)):
            raise ValueError(f"binder_length must be in [4, {len(full_b_seq)}], got {binder_length}")
        b_seq, t_msa = full_b_seq[:binder_length], None
        if use_msa and t_msa_rel is not None:
            files = ensure_target_files(
                manifest, target, cache_dir=default_cache_dir(cache_dir), include_msa=True, local_only=local_only
            )
            if t_msa_rel in files:
                t_msa = trim_a3m(files[t_msa_rel].read_text(encoding="utf-8"), max_msa_rows)
        job = Assembly(
            components=(
                Protein(t_seq, ids=(t_cid,), unpaired_msa=t_msa, paired_msa=None),
                Protein(b_seq, ids=(b_cid,), unpaired_msa=None, paired_msa=None),
            )
        )
    else:
        b_cid, b_seq, _ = proteins[0]
        job = Assembly(components=(Protein(b_seq, ids=(b_cid,), unpaired_msa=None),))

    return DesignTask(
        target.target_id, job, b_cid, b_seq, len(b_seq), is_complex, make_smooth_simplex_sequence(b_seq, seed=seed)
    )


def _binder_rows(job_features: Any, chain_id: str) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(job_features.token_chain_id) == chain_id).astype(np.int32)
    if rows.size == 0:
        raise ValueError(f"chain {chain_id!r} not found in prepared job")
    return rows


def _validate_model_name(model_name: str) -> str:
    key = model_name.strip().lower()
    if key not in ALL_MODELS:
        raise ValueError(f"unknown model {model_name!r}; expected one of {', '.join(ALL_MODELS)}")
    return key


def _start_design_model(
    key: str, *, precision: Precision = "fp32", weights: str | Path | None = None, cache: Any = None
) -> tuple[Any, Any, tuple[Any, ...]]:
    w = _DEFAULT_WEIGHTS.get(key) if weights is None else weights
    if key in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmc.loading import load_model as load_esmc
        from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
        from mufold.weights import path as weights_path

        token = "esmfold2_fast" if key == "esmfold2:fast" else "esmfold2"
        esmc_name = CATALOG[token].esmc if token in CATALOG else DEFAULT_ESMC
        dt = jnp.float32 if precision == "fp32" else jnp.bfloat16
        esmc_p = load_esmc(weights_path("esmc", esmc_name), dtype=dt, stacked=True, cache=cache)
        pending = esmfold2.load_model(token if w is None else w, esmc=esmc_p, precision=precision, cache=cache)
        return pending.result(), pending, (esmc_p,)

    pkg = "opendde" if key == "opendde2" else key
    mod = importlib.import_module(f"mufold.models.{pkg}")
    extra = {"sampler_precision": precision} if key == "bioemu2" else {}
    pending = mod.load_model(w, precision=precision, cache=cache, **extra)
    return pending.result(), pending, ()


@contextmanager
def open_design_model(
    model_name: str, *, precision: Precision = "fp32", weights: str | Path | None = None, cache: Any = None
) -> Generator[Any]:
    """Load a folding model for design at ``precision`` and close weight handles on exit."""
    key = _validate_model_name(model_name)
    pending: Any = None
    aux_pendings: tuple[Any, ...] = ()
    try:
        model, pending, aux_pendings = _start_design_model(key, precision=precision, weights=weights, cache=cache)
        yield model
    finally:
        for h in (pending, *aux_pendings):
            if h is not None and hasattr(h, "close"):
                h.close()


def prepare_model_bundle(
    model_name: str,
    model: Any,
    task: DesignTask,
    *,
    seed: int = 42,
    _pending: Any = None,
    _aux_pendings: tuple[Any, ...] = (),
) -> ModelBundle:
    """Prepare port-native unpadded features + atom templates for an already-loaded ``model``."""
    key = _validate_model_name(model_name)
    cid = task.binder_chain_id
    templates: Any = None
    rows: np.ndarray | None = None

    if key in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmfold2.design_features import binder_rows_of_chain, build_atom_templates

        comps = tuple(
            replace(e, unpaired_msa=None, paired_msa=None) if isinstance(e, Protein) else e for e in task.job.components
        )
        jf: Any = esmfold2.features_for_job(Assembly(components=comps, bonds=task.job.bonds))
        rows, templates = binder_rows_of_chain(jf, cid).astype(np.int32), build_atom_templates()
    else:
        pkg = "opendde" if key == "opendde2" else key
        mod = importlib.import_module(f"mufold.models.{pkg}")
        if key == "boltz2":
            jf = mod.features_for_job(task.job, seed=seed)
        elif key in ("opendde2", "promera"):
            rng = np.random.default_rng(seed) if key == "opendde2" else np.random.RandomState(seed)
            jf = mod.features_for_job(task.job, rng=rng)
            templates = importlib.import_module(f"mufold.models.{pkg}.design_features").build_atom_templates()
        elif key in ("protenix2", "mol1"):
            jf = mod.features_for_job(task.job, rng=np.random.default_rng(seed), ref_pos_augment=False)
            build_tpl = importlib.import_module("mufold.models.protenix2.design_features").build_atom_templates
            templates = build_tpl(conformer_namespace=jf.conformer_namespace)
        else:
            jf = mod.features_for_job(task.job)
            b_rows = importlib.import_module("mufold.models.bioemu2.design_features").binder_rows_of_chain
            rows = b_rows(jf, cid).astype(np.int32)
        if rows is None:
            rows = _binder_rows(jf, cid)

    return ModelBundle(
        key, task, model, jf, rows, atom_templates=templates, _pending=_pending, _aux_pendings=_aux_pendings
    )


def load_model_bundle(
    model_name: str,
    task: DesignTask,
    *,
    precision: Precision = "fp32",
    weights: str | Path | None = None,
    cache: Any = None,
    seed: int = 42,
) -> ModelBundle:
    """Load ``model_name`` once at ``precision`` and prepare port-native unpadded features + templates."""
    key = _validate_model_name(model_name)
    model, pending, aux_pendings = _start_design_model(key, precision=precision, weights=weights, cache=cache)
    return prepare_model_bundle(key, model, task, seed=seed, _pending=pending, _aux_pendings=aux_pendings)


def build_design_loss(bundle: ModelBundle, output_loss: OutputLoss, config: AdapterConfig) -> StructureDesignLoss:
    """Instantiate the port-native ``StructureDesignLoss`` for ``bundle`` and ``config``."""
    name, st = bundle.model_name, config.straight_through
    common: dict[str, Any] = {
        "output_loss": output_loss,
        "evaluation": config.evaluation_options(boltz2_legacy=(name == "boltz2")),
        "gradients": config.gradient_policy(),
        "kernel": config.kernel,
        "trunk_precision": config.precision,
    }
    if name == "boltz2":
        from mufold.models.boltz2.design import BoltzDesignLoss

        return BoltzDesignLoss(
            bundle.model, bundle.job_features.features, bundle.binder_rows, straight_through=st, **common
        )

    pkg, df_name, loss_name = _LOSS_SPECS[name]
    df_cls = getattr(importlib.import_module(f"mufold.models.{pkg}.design_features"), df_name)
    loss_cls = getattr(importlib.import_module(f"mufold.models.{pkg}.design"), loss_name)
    if name == "promera":
        df = df_cls(
            bundle.job_features.features,
            bundle.binder_rows,
            atom_names=bundle.job_features.atom_array.atom_name,
            templates=bundle.atom_templates,
            straight_through=st,
        )
    elif name == "bioemu2":
        df = df_cls(bundle.job_features, bundle.binder_rows, straight_through=frozenset(st))
    else:
        df = df_cls(bundle.job_features, bundle.binder_rows, templates=bundle.atom_templates, straight_through=st)
    extra: dict[str, Any] = (
        {"lm_dropout": config.lm_dropout, "lm_input": config.lm_input}
        if name in ("esmfold2", "esmfold2:fast")
        else {"sampler_precision": config.precision}
        if name == "bioemu2"
        else {"augment_geometry": config.augment_geometry, "msa_sampling": False, "mc_dropout": False}
        if name in ("protenix2", "mol1")
        else {"augment_geometry": config.augment_geometry}
    )
    return loss_cls(bundle.model, df, **extra, **common)


def trunk_output_loss(task: DesignTask, *, n_distogram_bins: int = 64) -> OutputLoss:
    if task.is_complex:
        return st_loss.BinderTargetContact(contact_distance=20.0)
    target = (np.arange(n_distogram_bins) < n_distogram_bins // 2).astype(np.float32)
    return st_loss.DistogramCE(target=jnp.asarray(target / float(target.sum())))


def confidence_output_loss(task: DesignTask, *, supports_pae: bool = True, supports_iptm: bool = True) -> OutputLoss:
    loss: OutputLoss = st_loss.PLDDTLoss()
    if task.is_complex and supports_pae:
        loss = loss + 0.05 * st_loss.BinderTargetPAE()
    if task.is_complex and supports_iptm:
        loss = loss + 0.25 * st_loss.IPTMLoss()
    return loss


def diffusion_output_loss() -> OutputLoss:
    return st_loss.ActualRadiusOfGyration(target_radius=2.0)


def probe_capabilities(bundle: ModelBundle, config: AdapterConfig | None = None) -> Any:
    t_loss = trunk_output_loss(bundle.task, n_distogram_bins=bundle.distogram_bins)
    return build_design_loss(bundle, t_loss, AdapterConfig() if config is None else config).capabilities.outputs


def resolve_path_loss(
    bundle: ModelBundle, path: str, *, probe_config: AdapterConfig | None = None, caps: Any = None
) -> tuple[OutputLoss | None, str | None]:
    """Map ``trunk`` / ``confidence`` / ``diffusion`` to an ``OutputLoss`` or a skip reason."""
    out_caps = probe_capabilities(bundle, probe_config) if caps is None else caps
    if path == "trunk":
        if out_caps.distogram:
            return trunk_output_loss(bundle.task, n_distogram_bins=bundle.distogram_bins), None
        return None, "model does not expose distogram output"
    if path == "confidence":
        if out_caps.confidence and out_caps.plddt_token:
            return confidence_output_loss(
                bundle.task, supports_pae=bool(out_caps.pae), supports_iptm=bool(out_caps.pae_logits)
            ), None
        return None, "model does not expose confidence/pLDDT head"
    if path == "diffusion":
        if out_caps.backbone or out_caps.coordinates:
            return diffusion_output_loss(), None
        return None, "model does not expose coordinate gradients"
    raise ValueError(f"unknown gradient path {path!r}")


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def eval_scalar_forward(
    adapter: StructureDesignLoss, sequence: jax.Array, key: jax.Array, coordinates: jax.Array | None = None
) -> jax.Array:
    with hpf_jax.allow_fp8(False):
        return adapter.evaluate_one(sequence, key=key, coordinates=coordinates)[0]


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def eval_scalar_value_and_grad(
    adapter: StructureDesignLoss, sequence: jax.Array, key: jax.Array, coordinates: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    def scalar_loss(s: jax.Array) -> jax.Array:
        with hpf_jax.allow_fp8(False):
            return adapter.evaluate_one(s, key=key, coordinates=coordinates)[0]

    return jax.value_and_grad(scalar_loss)(sequence)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def eval_scalar_grad_of_jit(
    adapter: StructureDesignLoss, sequence: jax.Array, key: jax.Array, coordinates: jax.Array | None = None
) -> jax.Array:
    @jax.jit
    def scalar_loss(s: jax.Array) -> jax.Array:
        with hpf_jax.allow_fp8(False):
            return adapter.evaluate_one(s, key=key, coordinates=coordinates)[0]

    return jax.grad(scalar_loss)(sequence)


@hpf_jax.filter_jit(compiler_options=COMPILER_OPTIONS)
def frozen_coordinates(adapter: StructureDesignLoss, sequence: jax.Array, *, key: jax.Array) -> jax.Array:
    feature_key, sample_key, _ = adapter.evaluation.keys(key)
    with hpf_jax.allow_fp8(False), matmul_precision_scope(adapter.evaluation):
        coords = adapter.sample(adapter.trunk(sequence, key=feature_key), key=sample_key)
    return jax.lax.stop_gradient(coords)
