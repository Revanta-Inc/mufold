"""Model-agnostic design task adapters for all 8 mufold folding ports."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    Manifest,
    TargetSpec,
    default_cache_dir,
    ensure_target_files,
    load_manifest,
)
from mufold.alphabet import AMINO_ACIDS
from mufold.design.evaluation import EvaluationOptions, GradientPolicy, StructureDesignLoss
from mufold.design.structure import (
    ActualRadiusOfGyration,
    BinderTargetContact,
    BinderTargetPAE,
    DistogramCE,
    IPTMLoss,
    OutputLoss,
    PLDDTLoss,
)
from mufold.job import Job, Protein
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision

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
            stop_recycling_gradient=self.stop_recycling_gradient,
            coordinate_gradients=self.coordinate_gradients,
        )


@dataclass(frozen=True, slots=True)
class DesignTask:
    """A compact real-sequence design task derived from a frozen accuracy manifest target."""

    target_id: str
    job: Job
    binder_chain_id: str
    binder_sequence: str
    binder_length: int
    is_complex: bool
    init_sequence: jax.Array


@dataclass
class ModelBundle:
    """Loaded fp32 model weights + cached port featurization and templates for one verification run."""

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
        if self.model_name == "bioemu2":
            return int(self.model.config.num_bins_distogram)
        if self.model_name == "opendde2":
            return int(self.model.config.no_bins)
        return 64

    def close(self) -> None:
        for p in (self._pending, *self._aux_pendings):
            if p is not None and hasattr(p, "close"):
                p.close()

    def __enter__(self) -> ModelBundle:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def resolve_model_names(spec: str) -> tuple[str, ...]:
    """Expand ``all`` or a comma-separated list into canonical model names."""
    raw = [part.strip().lower() for part in spec.split(",") if part.strip()]
    if not raw or raw == ["all"]:
        return ALL_MODELS
    out: list[str] = []
    for name in raw:
        if name == "all":
            for m in ALL_MODELS:
                if m not in out:
                    out.append(m)
            continue
        if name not in ALL_MODELS:
            raise ValueError(f"unknown model {name!r}; expected 'all' or subset of {', '.join(ALL_MODELS)}")
        if name not in out:
            out.append(name)
    return tuple(out)


def _trim_a3m(text: str, max_rows: int) -> str:
    """Keep the query plus at most ``max_rows - 1`` homolog records from an A3M string."""
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    out: list[str] = []
    seen = 0
    for line in text.splitlines():
        if line.startswith(">"):
            if seen >= max_rows:
                break
            seen += 1
        out.append(line)
    return "\n".join(out) + ("\n" if out else "")


def make_smooth_simplex_sequence(sequence: str, *, seed: int = 42, peak_weight: float = 0.55) -> jax.Array:
    """Interior simplex probabilities ``[L, 20]`` with a wide argmax margin for smooth FD.

    With ``peak_weight=0.55``, the native residue sits near ``0.55`` while every other letter stays
    above ``0.014``. Perturbations up to ``eps=3e-3`` stay strictly inside the simplex and never
    flip ``argmax(-1)``, keeping discrete atom topologies locally constant across FD probes.
    """
    aa_to_idx = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
    indices = np.asarray([aa_to_idx.get(ch, 0) for ch in sequence], dtype=np.int32)
    length = len(indices)
    rng = np.random.default_rng(seed)
    noise = rng.uniform(0.6, 1.4, size=(length, len(AMINO_ACIDS))).astype(np.float64)
    noise[np.arange(length), indices] = 0.0
    noise /= np.maximum(noise.sum(axis=-1, keepdims=True), 1e-12)
    probs = (1.0 - peak_weight) * noise
    probs[np.arange(length), indices] = peak_weight
    probs /= probs.sum(axis=-1, keepdims=True)
    return jnp.asarray(probs, dtype=jnp.float32)


def _select_protein_entities(target: TargetSpec) -> list[tuple[str, str, str | None]]:
    out = [(e.chain_ids[0], e.sequence, e.msa_unpaired) for e in target.entities if e.kind == "protein" and e.sequence]
    if not out:
        raise ValueError(f"target {target.target_id!r} contains no protein chains")
    return out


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
    """Build a compact real-sequence design ``Job`` from a frozen accuracy manifest target."""
    manifest: Manifest = load_manifest(DEFAULT_MANIFEST_PATH if manifest_path is None else manifest_path)
    target = manifest.by_id(target_id)
    proteins = _select_protein_entities(target)

    if len(proteins) >= 2:
        ordered = sorted(proteins[:2], key=lambda item: len(item[1]), reverse=True)
        (target_cid, target_seq, target_msa_rel), (binder_cid, full_binder_seq, _) = ordered
        if binder_length < 4 or binder_length > len(full_binder_seq):
            raise ValueError(f"binder_length must be in [4, {len(full_binder_seq)}], got {binder_length}")
        binder_seq = full_binder_seq[:binder_length]
        target_msa: str | None = None
        if use_msa and target_msa_rel is not None:
            resolved_cache = default_cache_dir() if cache_dir is None else cache_dir.expanduser()
            files = ensure_target_files(
                manifest, target, cache_dir=resolved_cache, include_msa=True, local_only=local_only
            )
            if target_msa_rel in files:
                target_msa = _trim_a3m(files[target_msa_rel].read_text(encoding="utf-8"), max_msa_rows)
        job = Job(
            name=f"{target.target_id}_design_{binder_length}",
            sequences=(
                Protein(target_seq, ids=(target_cid,), unpaired_msa=target_msa, paired_msa=None),
                Protein(binder_seq, ids=(binder_cid,), unpaired_msa=None, paired_msa=None),
            ),
        )
        return DesignTask(
            target_id=target.target_id,
            job=job,
            binder_chain_id=binder_cid,
            binder_sequence=binder_seq,
            binder_length=len(binder_seq),
            is_complex=True,
            init_sequence=make_smooth_simplex_sequence(binder_seq, seed=seed),
        )

    cid, seq, _ = proteins[0]
    job = Job(name=f"{target.target_id}_monomer", sequences=(Protein(seq, ids=(cid,), unpaired_msa=None),))
    return DesignTask(
        target_id=target.target_id,
        job=job,
        binder_chain_id=cid,
        binder_sequence=seq,
        binder_length=len(seq),
        is_complex=False,
        init_sequence=make_smooth_simplex_sequence(seq, seed=seed),
    )


def _strip_msa(job: Job) -> Job:
    """Clear all protein MSAs (required by ``ESMFold2DesignFeatures``)."""
    entries = tuple(
        replace(e, unpaired_msa=None, paired_msa=None) if isinstance(e, Protein) else e for e in job.sequences
    )
    return Job(name=job.name, sequences=entries, bonds=job.bonds)


def _binder_rows_for_chain(job_features: Any, chain_id: str) -> np.ndarray:
    rows = np.flatnonzero(np.asarray(job_features.token_chain_id) == chain_id).astype(np.int32)
    if rows.size == 0:
        raise ValueError(f"chain {chain_id!r} not found in prepared job")
    return rows


def load_model_bundle(
    model_name: str,
    task: DesignTask,
    *,
    weights: str | Path | None = None,
    cache: Any = None,
    seed: int = 42,
) -> ModelBundle:
    """Load ``model_name`` once in fp32 and prepare port-native unpadded features + templates."""
    key = model_name.strip().lower()
    if key not in ALL_MODELS:
        raise ValueError(f"unknown model {model_name!r}; expected one of {', '.join(ALL_MODELS)}")

    if key == "boltz2":
        from mufold.models import boltz2

        pending = boltz2.load_model(weights, precision="fp32", cache=cache)
        jf = boltz2.features_for_job(task.job, seed=seed)
        return ModelBundle(
            key, task, pending.result(), jf, _binder_rows_for_chain(jf, task.binder_chain_id), _pending=pending
        )

    if key in ("esmfold2", "esmfold2:fast"):
        from mufold.models import esmfold2
        from mufold.models.esmc.loading import load_model as load_esmc
        from mufold.models.esmfold2.catalog import CATALOG, DEFAULT_ESMC
        from mufold.models.esmfold2.design_features import binder_rows_of_chain, build_atom_templates
        from mufold.weights import path as weights_path

        token = "esmfold2_fast" if key == "esmfold2:fast" else "esmfold2"
        esmc_name = CATALOG[token].esmc if token in CATALOG else DEFAULT_ESMC
        esmc_p = load_esmc(weights_path("esmc", esmc_name), dtype=jnp.float32, stacked=True, cache=cache)
        pending = esmfold2.load_model(token if weights is None else weights, esmc=esmc_p, precision="fp32", cache=cache)
        jf = esmfold2.features_for_job(_strip_msa(task.job))
        rows = binder_rows_of_chain(jf, task.binder_chain_id).astype(np.int32)
        return ModelBundle(
            key,
            task,
            pending.result(),
            jf,
            rows,
            atom_templates=build_atom_templates(),
            _pending=pending,
            _aux_pendings=(esmc_p,),
        )

    if key == "opendde2":
        from mufold.models import opendde
        from mufold.models.opendde.design_features import build_atom_templates

        pending = opendde.load_model("opendde-v2" if weights is None else weights, precision="fp32", cache=cache)
        jf = opendde.features_for_job(task.job, rng=np.random.default_rng(seed))
        return ModelBundle(
            key,
            task,
            pending.result(),
            jf,
            _binder_rows_for_chain(jf, task.binder_chain_id),
            atom_templates=build_atom_templates(),
            _pending=pending,
        )

    if key in ("protenix2", "mol1"):
        from mufold.models import mol1, protenix2
        from mufold.models.protenix2.design_features import build_atom_templates

        if key == "protenix2":
            pending = protenix2.load_model("protenix-v2" if weights is None else weights, precision="fp32", cache=cache)
            jf = protenix2.features_for_job(task.job, rng=np.random.default_rng(seed), ref_pos_augment=False)
        else:
            pending = mol1.load_model("mol-1-base" if weights is None else weights, precision="fp32", cache=cache)
            jf = mol1.features_for_job(task.job, rng=np.random.default_rng(seed), ref_pos_augment=False)
        templates = build_atom_templates(conformer_namespace=jf.conformer_namespace)
        return ModelBundle(
            key,
            task,
            pending.result(),
            jf,
            _binder_rows_for_chain(jf, task.binder_chain_id),
            atom_templates=templates,
            _pending=pending,
        )

    if key == "promera":
        from mufold.models import promera
        from mufold.models.promera.design_features import build_atom_templates

        pending = promera.load_model(weights, precision="fp32", cache=cache)
        jf = promera.features_for_job(task.job, rng=np.random.RandomState(seed))
        return ModelBundle(
            key,
            task,
            pending.result(),
            jf,
            _binder_rows_for_chain(jf, task.binder_chain_id),
            atom_templates=build_atom_templates(),
            _pending=pending,
        )

    from mufold.models import bioemu2
    from mufold.models.bioemu2.design_features import binder_rows_of_chain

    pending = bioemu2.load_model(weights, precision="fp32", sampler_precision="fp32", cache=cache)
    jf = bioemu2.features_for_job(task.job)
    rows = binder_rows_of_chain(jf, task.binder_chain_id).astype(np.int32)
    return ModelBundle(key, task, pending.result(), jf, rows, _pending=pending)


def build_design_loss(bundle: ModelBundle, output_loss: OutputLoss, config: AdapterConfig) -> StructureDesignLoss:
    """Instantiate the port-native ``StructureDesignLoss`` for ``bundle`` and ``config``."""
    name = bundle.model_name
    eval_opts = config.evaluation_options(boltz2_legacy=(name == "boltz2"))
    grad_pol = config.gradient_policy()

    if name == "boltz2":
        from mufold.models.boltz2.design import BoltzDesignLoss

        return BoltzDesignLoss(
            bundle.model,
            bundle.job_features.features,
            bundle.binder_rows,
            output_loss=output_loss,
            evaluation=eval_opts,
            gradients=grad_pol,
            kernel=config.kernel,
            trunk_precision=config.precision,
            straight_through=config.straight_through,
        )

    if name in ("esmfold2", "esmfold2:fast"):
        from mufold.models.esmfold2.design import ESMFold2DesignLoss
        from mufold.models.esmfold2.design_features import ESMFold2DesignFeatures

        df = ESMFold2DesignFeatures(
            bundle.job_features,
            bundle.binder_rows,
            templates=bundle.atom_templates,
            straight_through=config.straight_through,
        )
        return ESMFold2DesignLoss(
            bundle.model,
            df,
            output_loss=output_loss,
            evaluation=eval_opts,
            gradients=grad_pol,
            kernel=config.kernel,
            trunk_precision=config.precision,
            lm_dropout=config.lm_dropout,
            lm_input=config.lm_input,
        )

    if name == "opendde2":
        from mufold.models.opendde.design import OpenDDEDesignLoss
        from mufold.models.opendde.design_features import OpenDDEDesignFeatures

        df = OpenDDEDesignFeatures(
            bundle.job_features,
            bundle.binder_rows,
            templates=bundle.atom_templates,
            straight_through=config.straight_through,
        )
        return OpenDDEDesignLoss(
            bundle.model,
            df,
            output_loss=output_loss,
            evaluation=eval_opts,
            gradients=grad_pol,
            kernel=config.kernel,
            trunk_precision=config.precision,
            augment_geometry=config.augment_geometry,
        )

    if name in ("protenix2", "mol1"):
        from mufold.models.protenix2.design import ProtenixDesignLoss
        from mufold.models.protenix2.design_features import ProtenixDesignFeatures

        df = ProtenixDesignFeatures(
            bundle.job_features,
            bundle.binder_rows,
            templates=bundle.atom_templates,
            straight_through=config.straight_through,
        )
        return ProtenixDesignLoss(
            bundle.model,
            df,
            output_loss=output_loss,
            evaluation=eval_opts,
            gradients=grad_pol,
            kernel=config.kernel,
            trunk_precision=config.precision,
            augment_geometry=config.augment_geometry,
            msa_sampling=False,
            mc_dropout=False,
        )

    if name == "promera":
        from mufold.models.promera.design import PromeraDesignLoss
        from mufold.models.promera.design_features import PromeraDesignFeatures

        df = PromeraDesignFeatures(
            bundle.job_features.features,
            bundle.binder_rows,
            atom_names=bundle.job_features.atom_array.atom_name,
            templates=bundle.atom_templates,
            straight_through=config.straight_through,
        )
        return PromeraDesignLoss(
            bundle.model,
            df,
            output_loss=output_loss,
            evaluation=eval_opts,
            gradients=grad_pol,
            kernel=config.kernel,
            trunk_precision=config.precision,
            augment_geometry=config.augment_geometry,
        )

    from mufold.models.bioemu2.design import BioEmu2DesignLoss
    from mufold.models.bioemu2.design_features import BioEmu2DesignFeatures

    df = BioEmu2DesignFeatures(
        bundle.job_features, bundle.binder_rows, straight_through=frozenset(config.straight_through)
    )
    return BioEmu2DesignLoss(
        bundle.model,
        df,
        output_loss=output_loss,
        evaluation=eval_opts,
        gradients=grad_pol,
        kernel=config.kernel,
        trunk_precision=config.precision,
        sampler_precision=config.precision,
    )


def trunk_output_loss(task: DesignTask, *, n_distogram_bins: int = 64) -> OutputLoss:
    """Trunk/distogram loss: ``BinderTargetContact`` on complexes, ``DistogramCE`` on monomers."""
    if task.is_complex:
        return BinderTargetContact(contact_distance=20.0)
    bins = np.arange(n_distogram_bins)
    target = np.where(bins < n_distogram_bins // 2, 1.0, 0.0).astype(np.float32)
    target /= float(target.sum())
    return DistogramCE(target=jnp.asarray(target))


def confidence_output_loss(task: DesignTask, *, supports_pae: bool = True, supports_iptm: bool = True) -> OutputLoss:
    """Confidence loss combining pLDDT and, on complexes, BinderTargetPAE (+ IPTM when supported)."""
    loss: OutputLoss = PLDDTLoss()
    if task.is_complex and supports_pae:
        loss = loss + 0.05 * BinderTargetPAE()
    if task.is_complex and supports_iptm:
        loss = loss + 0.25 * IPTMLoss()
    return loss


def diffusion_output_loss() -> OutputLoss:
    """Smooth coordinate-only loss with strictly positive ``rg - target_radius`` margin."""
    return ActualRadiusOfGyration(target_radius=2.0)


def frozen_coordinates(adapter: StructureDesignLoss, sequence: jax.Array, *, key: jax.Array) -> jax.Array:
    """Sample ``[num_samples, A, 3]`` coordinates once and freeze them for confidence checks."""
    feature_key, sample_key, _ = adapter.evaluation.keys(key)
    precision = adapter.evaluation.matmul_precision
    with jax.default_matmul_precision(precision) if precision is not None else nullcontext():
        state = adapter.trunk(sequence, key=feature_key)
        coords = adapter.sample(state, key=sample_key)
    return jax.lax.stop_gradient(coords)
