"""``mufold predict`` command implementation."""

import importlib.util
import os
import platform
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import httpx
import numpy as np
from rich.console import Console
from rich.table import Table
from tensorferry import track_downloads

from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.cif import write_bcif
from mufold.cli.models import resolve_model, run_predict, start_load
from mufold.cli.progress import create_progress
from mufold.cli.schema import (
    Assembly,
    JobError,
    PredictionJob,
    PredictionJobInput,
    PredictionOptions,
    PredictionSample,
    ProteinComponent,
    ProteinMsa,
    ResolvedChainGroup,
    to_plain_json,
)
from mufold.job import resolved_chain_ids
from mufold.msa_server import DEFAULT_HOST_URL, fetch_msas, msa_cache_paths, resolve_msa_cache
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.output import write_confidence
from mufold.prediction import Sample, StructurePrediction
from mufold.progress import Aborted, AbortSignal, active_signal, track_progress
from mufold.sequences import resolve_sequence

_VALID_AA = frozenset(AMINO_ACIDS_WITH_X)
_CROCKFORD = "0123456789abcdefghjkmnpqrstvwxyz"


def new_ulid(*, timestamp_ms: int | None = None, randomness: bytes | None = None) -> str:
    """Return a 26-character lowercase ULID (48-bit ms timestamp + 80-bit entropy)."""
    ts = time.time_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms
    if not (0 <= ts < (1 << 48)):
        raise ValueError("ULID timestamp must fit in 48 bits")
    rand = os.urandom(10) if randomness is None else randomness
    if len(rand) != 10:
        raise ValueError("ULID randomness must be 10 bytes")
    value = (ts << 80) | int.from_bytes(rand, "big")
    return "".join(_CROCKFORD[(value >> (5 * i)) & 0x1F] for i in range(25, -1, -1))


@dataclass(frozen=True, slots=True)
class PredictRequest:
    sequences: Sequence[str]
    model: str = "boltz2"
    out: str = "."
    name: str | None = None
    weights: str | None = None
    msa: bool = False
    msa_server: str = DEFAULT_HOST_URL
    recycling_steps: int | None = None
    sampling_steps: int | None = None
    num_samples: int = 1
    seed: int = 0
    precision: Precision | None = None
    kernel: TriangleKernel = "auto"
    no_progress: bool = False
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class WrittenSample:
    rank: int
    prefix: str
    sample: Sample
    bcif_path: Path
    pae_path: Path | None


def parse_chains(raw: Sequence[str]) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = (raw,)
    parts = [part.strip().upper() for part in raw]
    if not parts or any(not part for part in parts):
        raise ValueError("sequences must contain at least one non-empty amino-acid sequence")
    for index, chain in enumerate(parts):
        if invalid := sorted(set(chain) - _VALID_AA):
            raise ValueError(
                f"chain {index + 1} contains unsupported amino-acid characters {''.join(invalid)!r}; "
                "use standard one-letter codes (A-Y, X)"
            )
    return tuple(parts)


def resolve_chains(
    raw: Sequence[str], *, client: httpx.Client | None = None
) -> list[tuple[str, str | None]]:
    """Resolve raw sequences and ``uniprot:`` / ``pdb:`` specs into ``(sequence, source)`` pairs."""
    if isinstance(raw, str):
        raw = (raw,)
    if not raw:
        raise ValueError("sequences must contain at least one non-empty amino-acid sequence")
    return [item for spec in raw for item in resolve_sequence(spec, client=client)]


def resolve_run_dir(out: str, name: str | None) -> tuple[Path, str]:
    raw_out = out.strip()
    if not raw_out:
        raise ValueError("--out must not be empty")
    run_name = f"r-{new_ulid()}" if name is None else name.strip()
    if not run_name or run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("--name must be a single non-empty folder name without path separators")
    return Path(raw_out) / run_name, run_name


def _bounded(value: float | None, upper: float) -> float | None:
    if value is None or not np.isfinite(f := float(value)):
        return None
    return max(0.0, min(upper, f))


def _write_outputs(prediction: StructurePrediction, run_dir: Path, run_name: str) -> list[WrittenSample]:
    samples = prediction.samples()
    ranked = [samples[int(pos)] for pos in np.asarray(prediction.ranking)]
    written: list[WrittenSample] = []
    for rank, sample in enumerate(ranked):
        prefix = f"a{rank + 1:04d}"
        bcif = run_dir / f"{prefix}.bcif"
        write_bcif(sample.atoms, bcif, name=f"{run_name}_{prefix}", components=sample.components or None)
        pae = (
            run_dir / f"{prefix}_pae.npz"
            if (sample.pae is not None or sample.token_plddt is not None or sample.atom_plddt is not None)
            else None
        )
        if pae is not None:
            write_confidence(sample, pae)
        written.append(WrittenSample(rank, prefix, sample, bcif, pae))
    return written


def _to_result_samples(written: list[WrittenSample]) -> list[PredictionSample]:
    return [
        PredictionSample(
            rank=w.rank,
            mean_plddt=None if w.sample.atom_plddt is None else _bounded(float(w.sample.atom_plddt.mean()), 100.0),
            chain_plddt=to_plain_json(w.sample.chain_plddt) if w.sample.chain_plddt is not None else None,
            ptm=_bounded(w.sample.ptm, 1.0),
            iptm=_bounded(w.sample.iptm, 1.0),
            chain_pair_min_pae=(
                to_plain_json(w.sample.chain_pair_min_pae) if w.sample.chain_pair_min_pae is not None else None
            ),
            native=native if w.sample.summary and isinstance(native := to_plain_json(w.sample.summary), dict) else None,
            structure=w.bcif_path.name,
            confidence=w.pae_path.name if w.pae_path is not None else None,
        )
        for w in written
    ]


def _print_summary(console: Console, model: str, run_dir: Path, written: list[WrittenSample], elapsed: float) -> None:
    if not written:
        return
    has_iptm = any(w.sample.iptm is not None for w in written)
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for col, justify in (("ID", "left"), ("pLDDT", "right"), ("pTM", "right")):
        table.add_column(col, justify=justify)
    if has_iptm:
        table.add_column("ipTM", justify="right")
    table.add_column("Structure")
    table.add_column("PAE")
    for w in written:
        s = w.sample
        row = [
            w.prefix,
            "-" if s.atom_plddt is None else f"{float(s.atom_plddt.mean()):.1f}",
            "-" if s.ptm is None else f"{s.ptm:.3f}",
        ]
        if has_iptm:
            row.append("-" if s.iptm is None else f"{s.iptm:.3f}")
        row.extend((str(w.bcif_path), str(w.pae_path) if w.pae_path else "(none)"))
        table.add_row(*row)
    top = written[0].sample
    console.print()
    console.print(
        f"[bold green]Done[/] · {model} · {top.n_token} tokens · {top.n_atom} atoms · {elapsed:.1f}s · {run_dir}",
        highlight=False,
    )
    console.print(table)


def _warn_without_mlx(console: Console) -> None:
    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and os.environ.get("HIGHPAIRFORMER_MLX", "1") != "0"
        and importlib.util.find_spec("mlx") is None
    ):
        console.print(
            "[yellow]Warning:[/] running on Apple Silicon without MLX (CPU fallback); "
            "install the 'mlx' extra (`\"mufold[mlx]\"`) for Apple GPU acceleration.",
            highlight=False,
        )


def run_predict_command(
    request: PredictRequest,
    *,
    console: Console | None = None,
    signal: AbortSignal | None = None,
) -> list[WrittenSample]:
    """Execute ``mufold predict`` end to end and return the written sample paths."""
    resolved_inputs = resolve_chains(request.sequences)
    chains = tuple(seq for seq, _ in resolved_inputs)
    spec = resolve_model(request.model)
    if request.msa and not spec.supports_msa:
        raise ValueError(f"model {spec.spec!r} does not use MSA features; omit --msa")
    run_config = PredictionJobInput(
        model=spec.spec,
        assembly=Assembly(components=[ProteinComponent(sequence=seq, source=src) for seq, src in resolved_inputs]),
        options=PredictionOptions(
            seed=request.seed,
            recycling_steps=request.recycling_steps,
            sampling_steps=request.sampling_steps,
            num_samples=request.num_samples,
        ),
    )
    run_dir, run_name = resolve_run_dir(request.out, request.name)
    out_console = console or Console(stderr=True)
    if not request.quiet:
        _warn_without_mlx(out_console)

    job = run_config.to_mufold_job(name=run_name)
    resolved_chains = [
        ResolvedChainGroup(component_index=i, kind="protein", chain_ids=list(cids))
        for i, cids in enumerate(resolved_chain_ids(job))
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    run_yaml, result_yaml = run_dir / "run.yaml", run_dir / "result.yaml"
    run_config.write_yaml(run_yaml)

    now = datetime.now(UTC)
    base_result = PredictionJob(
        id=run_name,
        status="running",
        model=run_config.model,
        created_at=now,
        started_at=now,
        resolved_chains=resolved_chains,
        resolved_options=run_config.options,
    )

    def save_result(status: Literal["running", "succeeded", "failed", "canceled"], **extra: Any) -> None:
        base_result.model_copy(update={"status": status, **extra}).write_yaml(result_yaml)

    save_result("running")

    chain_note = f"{len(chains)} chains · " if len(chains) > 1 else ""
    header = f"mufold predict · {spec.spec} · {chain_note}{sum(map(len, chains))} residues · {run_name}"
    started = perf_counter()
    opts = run_config.options

    with (
        track_downloads() as downloads,
        create_progress(out_console, header=header, quiet=request.quiet, no_progress=request.no_progress) as progress,
        track_progress(progress, signal=signal),
    ):
        try:
            with (
                start_load(spec, weights=request.weights, precision=request.precision) as loaded,
                ExitStack() as cleanup,
            ):
                if sig := active_signal():
                    for pending in loaded.all_pendings:
                        cleanup.callback(sig.on_abort(lambda _r, p=pending: p.cancel()))
                progress.track_weights(loaded.all_pendings, downloads)
                if request.msa:
                    msa_cache = resolve_msa_cache(None, default=True)
                    job = fetch_msas(job, host_url=request.msa_server, cache=msa_cache)
                    paths = msa_cache_paths(chains, host_url=request.msa_server, cache=msa_cache)
                    comps = []
                    for c in run_config.assembly.components:
                        u, p = paths.get(c.sequence, (None, None))
                        u_str = str(u) if u and u.is_file() else None
                        p_str = str(p) if p and p.is_file() else None
                        comps.append(
                            c.model_copy(
                                update={"msa": ProteinMsa(unpaired=u_str, paired=p_str) if (u_str or p_str) else None}
                            )
                        )
                    run_config.model_copy(update={"assembly": Assembly(components=comps)}).write_yaml(run_yaml)
                else:
                    progress.on_msa_complete(skipped=True)
                prediction = run_predict(
                    loaded,
                    job,
                    key=opts.seed,
                    recycling_steps=opts.recycling_steps,
                    sampling_steps=opts.sampling_steps,
                    num_samples=opts.num_samples,
                    kernel=request.kernel,
                    precision=request.precision,
                    unload_esmc=True,
                )
                progress.stop_weights()
        except (KeyboardInterrupt, Aborted):
            save_result("canceled", completed_at=datetime.now(UTC))
            raise
        except Exception as exc:
            save_result(
                "failed", completed_at=datetime.now(UTC), error=JobError(code="execution_error", message=str(exc))
            )
            raise

    written = _write_outputs(prediction, run_dir, run_name)
    save_result("succeeded", completed_at=datetime.now(UTC), samples=_to_result_samples(written))
    if not request.quiet:
        _print_summary(out_console, spec.spec, run_dir, written, perf_counter() - started)
    return written
