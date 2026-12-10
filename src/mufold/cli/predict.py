"""``mufold predict`` command implementation."""

import importlib.util
import os
import platform
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import httpx
from rich.console import Console
from rich.table import Table
from tensorferry import track_downloads

from mufold.alphabet import AMINO_ACIDS_WITH_X
from mufold.api import file_path, file_uri, prepare_prediction, sample_prefix, write_result
from mufold.auth import access_token, resolve_api_url
from mufold.cli import remote
from mufold.cli.models import resolve_model, run_predict, start_load
from mufold.cli.progress import RichProgress, create_progress
from mufold.cli.schema import (
    MAX_METADATA_ENTRIES,
    Assembly,
    JobError,
    JobFile,
    PredictionJob,
    PredictionJobInput,
    PredictionOptions,
    PredictionOutputOptions,
    PredictionResult,
    ProteinComponent,
    ProteinMsa,
    ResolvedChainGroup,
    ResolvedOptions,
)
from mufold.job import Job, resolved_chain_ids
from mufold.msa_server import DEFAULT_HOST_URL, fetch_alignments, fetch_msas, msa_keys, resolve_msa_cache
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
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
    remote: bool = False
    api_url: str | None = None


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


def resolve_chains(raw: Sequence[str], *, client: httpx.Client | None = None) -> list[tuple[str, str | None]]:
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


def _source_metadata(sources: Sequence[str | None]) -> dict[str, str] | None:
    """Record where each ``uniprot:`` / ``pdb:`` component came from as job metadata labels."""
    labels = {f"source.{index}": source for index, source in enumerate(sources) if source}
    # The API allows 16 labels; larger complexes go without source labels.
    return labels if 0 < len(labels) <= MAX_METADATA_ENTRIES else None


def _with_msas(job_input: PredictionJobInput, job: Job, run_dir: Path) -> PredictionJobInput:
    """Write each component's fetched MSAs into ``run_dir/msa`` and reference them from the job input."""
    components = []
    for index, (component, entry) in enumerate(zip(job_input.assembly.components, job.sequences, strict=True)):
        refs: dict[str, str] = {}
        for kind in ("unpaired", "paired"):
            if text := getattr(entry, f"{kind}_msa", None):
                path = run_dir / "msa" / f"{index}_{kind}.a3m"
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
                refs[kind] = file_uri(path)
        components.append(component.model_copy(update={"msa": ProteinMsa(**refs) if refs else None}))
    return job_input.model_copy(update={"assembly": Assembly(components=components)})


def _with_remote_msas(
    job_input: PredictionJobInput,
    request: PredictRequest,
    kinds: Sequence[str],
    files: "remote.MsaFiles",
    progress: RichProgress,
) -> PredictionJobInput:
    """Reference each component's MSAs by organization file ID, searching and uploading only the missing ones.

    The files are laid out like the local MSA cache, in folders named by a key's first two characters:
    ``<uu>/<unpaired key>.a3m`` for a chain's unpaired MSA, and ``<pp>/<paired key>/<unpaired key>.a3m`` for its part
    of the paired search over all chains.
    """
    sequences = [component.sequence for component in job_input.assembly.components]
    keys = msa_keys(sequences, pairing="paired" in kinds, host_url=request.msa_server)
    paths = {
        seq: {"unpaired": f"{unpaired[:2]}/{unpaired}.a3m"}
        | ({"paired": f"{paired[:2]}/{paired}/{unpaired}.a3m"} if paired else {})
        for seq, (unpaired, paired) in keys.items()
    }
    ids = files.find({path for chain in paths.values() for path in chain.values()}, progress.on_msa_lookup)
    found_in_files = sum(file_id is not None for file_id in ids.values())
    a3ms: dict[str, str] = {}
    if None in ids.values():
        cache = resolve_msa_cache(None, default=True)
        found = fetch_alignments(sequences, pairing="paired" in kinds, host_url=request.msa_server, cache=cache)
        a3ms = {
            path: a3m
            for seq, chain in paths.items()
            for kind, path in chain.items()
            if ids[path] is None and (a3m := getattr(found[seq], kind))
        }
        ids |= files.upload(a3ms, progress.on_msa_upload)
    progress.on_msa_ready(found=found_in_files, uploaded=len(a3ms))
    components = []
    for component in job_input.assembly.components:
        refs = {kind: file_id for kind, path in paths[component.sequence].items() if (file_id := ids[path])}
        components.append(component.model_copy(update={"msa": ProteinMsa(**refs) if refs else None}))
    return job_input.model_copy(update={"assembly": Assembly(components=components)})


def _job_input(
    model: str, resolved_inputs: Sequence[tuple[str, str | None]], request: PredictRequest
) -> PredictionJobInput:
    return PredictionJobInput(
        model=model,
        assembly=Assembly(components=[ProteinComponent(sequence=seq) for seq, _ in resolved_inputs]),
        options=PredictionOptions(
            seed=request.seed,
            recycling_steps=request.recycling_steps,
            sampling_steps=request.sampling_steps,
            num_samples=request.num_samples,
        ),
        output=PredictionOutputOptions(structure_format="bcif"),
        metadata=_source_metadata([source for _, source in resolved_inputs]),
    )


def _header(model: str, chains: Sequence[str], run_name: str) -> str:
    chain_note = f"{len(chains)} chains · " if len(chains) > 1 else ""
    return f"mufold predict · {model} · {chain_note}{sum(map(len, chains))} residues · {run_name}"


def _local_path(file: JobFile | None, downloaded: Mapping[str, Path]) -> str:
    if file is None:
        return "(none)"
    if path := downloaded.get(file.url):
        return str(path)
    return str(file_path(file.url)) if file.url.startswith("file:") else file.url


def _print_summary(
    console: Console,
    result: PredictionJob,
    run_dir: Path,
    elapsed: float,
    downloaded: Mapping[str, Path] | None = None,
) -> None:
    samples = result.result.samples if result.result else []
    if not samples:
        return
    paths = downloaded or {}
    has_iptm = any(s.iptm is not None for s in samples)
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    for col, justify in (("ID", "left"), ("pLDDT", "right"), ("pTM", "right")):
        table.add_column(col, justify=justify)
    if has_iptm:
        table.add_column("ipTM", justify="right")
    table.add_column("Structure")
    table.add_column("PAE")
    for s in samples:
        row = [
            sample_prefix(s.rank),
            "-" if s.mean_plddt is None else f"{s.mean_plddt:.1f}",
            "-" if s.ptm is None else f"{s.ptm:.3f}",
        ]
        if has_iptm:
            row.append("-" if s.iptm is None else f"{s.iptm:.3f}")
        row.extend(_local_path(file, paths) for file in (s.structure, s.confidence))
        table.add_row(*row)
    console.print()
    console.print(f"[bold green]Done[/] · {result.model} · {elapsed:.1f}s · {run_dir}", highlight=False)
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
) -> PredictionJob:
    """Execute ``mufold predict`` end to end and return the ``result.yaml`` document."""
    out_console = console or Console(stderr=True)
    if request.remote:
        return _run_remote_command(request, out_console)
    resolved_inputs = resolve_chains(request.sequences)
    chains = tuple(seq for seq, _ in resolved_inputs)
    spec = resolve_model(request.model)
    if request.msa and not spec.supports_msa:
        raise ValueError(f"model {spec.spec!r} does not use MSA features; omit --msa")
    job_input = _job_input(spec.spec, resolved_inputs, request)
    run_dir, run_name = resolve_run_dir(request.out, request.name)
    if not request.quiet:
        _warn_without_mlx(out_console)

    # run.yaml is written once, as soon as its inputs are final: after fetching MSAs when --msa is set.
    prepared = prepare_prediction(job_input.document(), name=run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_yaml, result_yaml = run_dir / "run.yaml", run_dir / "result.yaml"
    run_yaml_written = not request.msa
    if run_yaml_written:
        job_input.write_yaml(run_yaml)

    now = datetime.now(UTC)
    result = PredictionJob(
        id=run_name,
        status="running",
        model=spec.spec,
        metadata=job_input.metadata,
        created_at=now,
        started_at=now,
        resolved_chains=[
            ResolvedChainGroup(component_index=i, kind="protein", chain_ids=list(cids))
            for i, cids in enumerate(resolved_chain_ids(prepared.job))
        ],
        resolved_options=ResolvedOptions.model_validate(job_input.options.document()),
    )

    def save_result(status: Literal["running", "succeeded", "failed", "canceled"], **extra: Any) -> None:
        nonlocal result
        result = result.model_copy(update={"status": status, **extra})
        result.write_yaml(result_yaml)

    save_result("running")

    header = _header(spec.spec, chains, run_name)
    started = perf_counter()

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
                    cache = resolve_msa_cache(None, default=True)
                    fetched = fetch_msas(prepared.job, host_url=request.msa_server, cache=cache)
                    job_input = _with_msas(job_input, fetched, run_dir)
                    job_input.write_yaml(run_yaml)
                    run_yaml_written = True
                    prepared = prepare_prediction(job_input.document(), name=run_name)
                else:
                    progress.on_msa_complete(skipped=True)
                prediction = run_predict(
                    loaded,
                    prepared.job,
                    key=prepared.seed,
                    recycling_steps=prepared.recycling_steps,
                    sampling_steps=prepared.sampling_steps,
                    num_samples=prepared.num_samples,
                    soft_inputs=prepared.soft_inputs,
                    kernel=request.kernel,
                    precision=request.precision,
                    unload_esmc=True,
                )
                progress.stop_weights()
            prediction_result = PredictionResult.model_validate(
                write_result(prediction, run_dir, name=run_name, output=job_input.output.document())
            )
        except BaseException as exc:
            if not run_yaml_written:
                job_input.write_yaml(run_yaml)
            if isinstance(exc, (KeyboardInterrupt, Aborted)):
                save_result("canceled", completed_at=datetime.now(UTC))
            elif isinstance(exc, Exception):
                error = JobError(code="execution_error", message=str(exc))
                save_result("failed", completed_at=datetime.now(UTC), error=error)
            raise

    save_result("succeeded", completed_at=datetime.now(UTC), result=prediction_result)
    if not request.quiet:
        _print_summary(out_console, result, run_dir, perf_counter() - started)
    return result


def _run_remote_command(request: PredictRequest, console: Console) -> PredictionJob:
    """Run the job on the Mu API: the same ``run.yaml``, the API's ``result.yaml``, and the files downloaded."""
    local_only = {
        "--weights": request.weights is not None,
        "--precision": request.precision is not None,
        "--kernel": request.kernel != "auto",
    }
    if unsupported := [flag for flag, used in local_only.items() if used]:
        raise ValueError(f"--remote does not support {', '.join(unsupported)}")
    api_url = resolve_api_url(request.api_url)
    with remote.new_client() as client:
        access_token(client, api_url)  # Fail before searching MSAs or creating the run folder when not signed in.
        resolved_inputs = resolve_chains(request.sequences)
        # The API checks the model against its own catalog, which can differ from this machine's.
        job_input = _job_input(request.model.strip().lower(), resolved_inputs, request)
        msa_kinds = remote.msa_kinds(client, api_url, job_input.model) if request.msa else []
        run_dir, run_name = resolve_run_dir(request.out, request.name)
        header = _header(job_input.model, [seq for seq, _ in resolved_inputs], run_name)
        started = perf_counter()
        with (
            create_progress(
                console, header=header, quiet=request.quiet, no_progress=request.no_progress, remote=True
            ) as progress,
            track_progress(progress),
        ):
            if msa_kinds:
                job_input = _with_remote_msas(job_input, request, msa_kinds, remote.MsaFiles(client, api_url), progress)
            else:
                progress.on_msa_complete(skipped=True)
            run_dir.mkdir(parents=True, exist_ok=True)
            job_input.write_yaml(run_dir / "run.yaml")
            job, downloaded = remote.run_remote_job(
                job_input,
                run_dir,
                client=client,
                api_url=api_url,
                request_id=remote.request_id_for(run_name, f"r-{new_ulid()}"),
                console=console,
                progress=progress,
            )
    if not request.quiet:
        _print_summary(console, job, run_dir, perf_counter() - started, downloaded)
    return job
