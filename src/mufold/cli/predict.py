"""``mufold predict`` command implementation."""

import importlib.util
import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from uuid import uuid4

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
from mufold.job import Assembly as LocalAssembly
from mufold.job import resolved_chain_ids
from mufold.msa_server import DEFAULT_HOST_URL, fetch_alignments, fetch_msas, msa_keys, resolve_msa_cache
from mufold.nn.kernels import TriangleKernel
from mufold.nn.precision import Precision
from mufold.progress import Aborted, AbortSignal, active_signal, track_progress
from mufold.schema import (
    MAX_METADATA_ENTRIES,
    Assembly,
    AssemblyComponent,
    DnaComponent,
    JobError,
    JobFile,
    LigandComponent,
    PredictionJob,
    PredictionJobInput,
    PredictionOptions,
    PredictionOutputOptions,
    PredictionResult,
    PredictionSample,
    ProteinComponent,
    ProteinMsa,
    ResolvedChainGroup,
    ResolvedOptions,
    RnaComponent,
    RnaMsa,
)
from mufold.sequences import ResolvedInput, resolve_component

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
    out: str = "mufold"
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


def resolve_chains(raw: Sequence[str], *, client: httpx.Client | None = None) -> list[ResolvedInput]:
    """Resolve raw sequences, ``uniprot:`` / ``pdb:``, and ``dna:`` / ``rna:`` / ``smiles:`` / ``ccd:`` specs."""
    if isinstance(raw, str):
        raw = (raw,)
    if not raw:
        raise ValueError("sequences must contain at least one non-empty component")
    return [item for spec in raw for item in resolve_component(spec, client=client)]


def _normalize_inputs(items: Sequence[ResolvedInput | tuple[str, str | None]]) -> list[ResolvedInput]:
    return [
        item if isinstance(item, ResolvedInput) else ResolvedInput(kind="protein", sequence=item[0], source=item[1])
        for item in items
    ]


def resolve_run_dir(out: str, name: str | None) -> tuple[Path, str]:
    raw_out = out.strip()
    if not raw_out:
        raise ValueError("--out must not be empty")
    run_name = f"r-{new_ulid()}" if name is None else name.strip()
    if not run_name or run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("--name must be a single non-empty folder name without path separators")
    return Path(raw_out) / run_name, run_name


def make_run_dir(run_dir: Path) -> None:
    """Create ``run_dir``; an output folder created for it gets a ``.gitignore`` so git ignores the runs in it."""
    out = run_dir.parent
    if not out.is_dir():
        try:
            out.mkdir(parents=True)
        except FileExistsError:
            pass  # Another run created it first and writes the .gitignore.
        else:
            (out / ".gitignore").write_text("*\n")
    run_dir.mkdir(exist_ok=True)


def _source_metadata(sources: Sequence[str | None]) -> dict[str, str] | None:
    """Record where each ``uniprot:`` / ``pdb:`` component came from as job metadata labels."""
    labels = {f"source.{index}": source for index, source in enumerate(sources) if source}
    # The API allows 16 labels; larger complexes go without source labels.
    return labels if 0 < len(labels) <= MAX_METADATA_ENTRIES else None


def _with_msas(job_input: PredictionJobInput, job: LocalAssembly, run_dir: Path) -> PredictionJobInput:
    """Write each polymer's fetched MSAs into ``run_dir/msa`` and reference them from the job input."""
    components: list[AssemblyComponent] = []
    for index, (component, entry) in enumerate(zip(job_input.assembly.components, job.components, strict=True)):
        if not isinstance(component, (ProteinComponent, RnaComponent)):
            components.append(component)
            continue
        refs: dict[str, str] = {}
        for kind in ("unpaired", "paired"):
            if text := getattr(entry, f"{kind}_msa", None):
                path = run_dir / "msa" / f"{index}_{kind}.a3m"
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
                refs[kind] = file_uri(path, run_dir)
        msa_type = RnaMsa if isinstance(component, RnaComponent) else ProteinMsa
        components.append(component.model_copy(update={"msa": msa_type(**refs) if refs else None}))
    return job_input.model_copy(update={"assembly": job_input.assembly.model_copy(update={"components": components})})


def _with_remote_msas(
    job_input: PredictionJobInput,
    request: PredictRequest,
    kinds: Sequence[str],
    files: "remote.MsaFiles",
    progress: RichProgress,
) -> PredictionJobInput:
    """Reference each component's MSAs by organization file ID, searching and uploading only the missing ones.

    The files are laid out like the local MSA cache, in folders named by a key's first two characters.
    ``<uu>/<unpaired key>.a3m`` is a chain's unpaired MSA. A paired search over all chains is uploaded to a folder of
    its own, ``<pp>/<paired key>/<search>/<unpaired key>.a3m``, and then named by ``<pp>/<paired key>.json``, which maps
    each chain's unpaired key to its paired MSA's file ID. Paired MSAs are used only through that file, so a job never
    paired_ids the rows of different searches.
    """
    sequences = [
        component.sequence for component in job_input.assembly.components if isinstance(component, ProteinComponent)
    ]
    if not sequences:
        progress.on_msa_complete(skipped=True)
        return job_input
    keys = msa_keys(sequences, pairing="paired" in kinds, host_url=request.msa_server)
    unpaired_paths = {seq: f"{unpaired[:2]}/{unpaired}.a3m" for seq, (unpaired, _) in keys.items()}
    paired_key = next(iter(keys.values()))[1]
    manifest_path = f"{paired_key[:2]}/{paired_key}.json" if paired_key else None
    ids = files.find(set(unpaired_paths.values()), progress.on_msa_lookup)
    paired_ids = _paired_msa_ids(files.read(manifest_path), keys) if manifest_path else None
    found_in_files = sum(file_id is not None for file_id in ids.values()) + len(paired_ids or ())
    search_pairs = paired_key is not None and paired_ids is None
    a3ms: dict[str, str] = {}
    if None in ids.values() or search_pairs:
        cache = resolve_msa_cache(None, default=True)
        found = fetch_alignments(sequences, pairing=search_pairs, host_url=request.msa_server, cache=cache)
        a3ms = {path: a3m for seq, path in unpaired_paths.items() if ids[path] is None and (a3m := found[seq].unpaired)}
        paired_paths: dict[str, str] = {}
        if paired_key and search_pairs and all(found[seq].paired for seq in keys):
            folder = f"{paired_key[:2]}/{paired_key}/{uuid4().hex}"
            paired_paths = {seq: f"{folder}/{unpaired}.a3m" for seq, (unpaired, _) in keys.items()}
            a3ms |= {path: a3m for seq, path in paired_paths.items() if (a3m := found[seq].paired)}
        ids |= files.upload(a3ms, progress.on_msa_upload)
        if manifest_path and paired_paths:
            ours = {seq: ids[path] for seq, path in paired_paths.items()}
            listed = json.dumps({keys[seq][0]: file_id for seq, file_id in ours.items()}, separators=(",", ":"))
            # Another run may have named its search first; use that one whole.
            paired_ids = (
                ours
                if files.create(manifest_path, listed)
                else _paired_msa_ids(files.read(manifest_path), keys) or ours
            )
    progress.on_msa_ready(found=found_in_files, uploaded=len(a3ms))
    components: list[AssemblyComponent] = []
    for component in job_input.assembly.components:
        if not isinstance(component, ProteinComponent):
            components.append(component)
            continue
        refs = {
            "unpaired": ids[unpaired_paths[component.sequence]],
            "paired": (paired_ids or {}).get(component.sequence),
        }
        refs = {kind: file_id for kind, file_id in refs.items() if file_id}
        components.append(component.model_copy(update={"msa": ProteinMsa(**refs) if refs else None}))
    return job_input.model_copy(update={"assembly": job_input.assembly.model_copy(update={"components": components})})


def _paired_msa_ids(text: str | None, keys: Mapping[str, tuple[str, str | None]]) -> dict[str, str] | None:
    """Each sequence's paired MSA file ID from a paired search's manifest, or ``None`` if unusable."""
    try:
        listed = json.loads(text) if text else None
    except ValueError:
        return None
    ids = {seq: listed.get(unpaired) for seq, (unpaired, _) in keys.items()} if isinstance(listed, dict) else {}
    return ids if ids and all(isinstance(file_id, str) for file_id in ids.values()) else None


def _to_component(item: ResolvedInput) -> AssemblyComponent:
    if item.kind == "protein":
        assert item.sequence is not None
        return ProteinComponent(sequence=item.sequence)
    if item.kind == "dna":
        assert item.sequence is not None
        return DnaComponent(sequence=item.sequence)
    if item.kind == "rna":
        assert item.sequence is not None
        return RnaComponent(sequence=item.sequence)
    if item.smiles is not None:
        return LigandComponent(smiles=item.smiles)
    return LigandComponent(ccd_codes=list(item.ccd_codes))


def _job_input(model: str, resolved_inputs: Sequence[ResolvedInput], request: PredictRequest) -> PredictionJobInput:
    return PredictionJobInput(
        model=model,
        assembly=Assembly(components=[_to_component(item) for item in resolved_inputs]),
        options=PredictionOptions(
            seed=request.seed,
            recycling_steps=request.recycling_steps,
            sampling_steps=request.sampling_steps,
            num_samples=request.num_samples,
        ),
        output=PredictionOutputOptions(structure_format="bcif", include_confidence_arrays=True),
        metadata=_source_metadata([item.source for item in resolved_inputs]),
    )


def _header(model: str, resolved_inputs: Sequence[ResolvedInput], run_name: str) -> str:
    chain_note = f"{len(resolved_inputs)} chains · " if len(resolved_inputs) > 1 else ""
    n_res = sum(len(item.sequence) for item in resolved_inputs if item.sequence is not None)
    n_lig = sum(1 for item in resolved_inputs if item.kind == "ligand")
    size_parts = []
    if n_res:
        size_parts.append(f"{n_res} residues")
    if n_lig:
        size_parts.append(f"{n_lig} ligand{'s' if n_lig > 1 else ''}")
    return f"mufold predict · {model} · {chain_note}{' + '.join(size_parts)} · {run_name}"


def _local_path(file: JobFile | None, downloaded: Mapping[str, Path], run_dir: Path) -> str:
    if file is None:
        return "(none)"
    if path := downloaded.get(file.url):
        return str(path)
    try:
        return str(file_path(file.url, run_dir))
    except ValueError:
        return file.url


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
    scores = [
        (label, value, digits)
        for label, value, digits in (
            ("Ranking", lambda s: s.ranking_score, 2),
            ("pLDDT", lambda s: s.mean_plddt, 1),
            ("pTM", lambda s: s.ptm, 3),
            ("ipTM", lambda s: s.iptm, 3),
            ("ipSAE", lambda s: s.min_ipsae, 3),
        )
        if any(value(s) is not None for s in samples)
    ]
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("ID")
    for label, _, _ in scores:
        table.add_column(label, justify="right")
    table.add_column("Structure")
    table.add_column("PAE")
    for s in samples:
        table.add_row(
            sample_prefix(s.rank),
            *(_score(value(s), digits) for _, value, digits in scores),
            *(_local_path(file, paths, run_dir) for file in (s.structure, s.confidence)),
        )
    console.print()
    console.print(f"[bold green]Done[/] · {result.model} · {elapsed:.1f}s · {run_dir}", highlight=False)
    console.print(table)
    if pairs := _ipsae_table(samples[0]):
        console.print()
        console.print(f"ipSAE of {sample_prefix(samples[0].rank)} · rows aligned, columns scored", highlight=False)
        console.print(pairs)


def _score(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _ipsae_table(sample: PredictionSample) -> Table | None:
    """ipSAE between every two chains of ``sample``, when more than two have it (two show it as min ipSAE)."""
    pairs = sample.chain_pairs or {}
    chains = [chain for chain, row in pairs.items() if any(scores.ipsae is not None for scores in row.values())]
    if len(chains) < 3:
        return None
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("")
    for chain in chains:
        table.add_column(chain, justify="right")
    for aligned in chains:
        row = pairs[aligned]
        table.add_row(
            aligned,
            *(
                "·" if scored == aligned else _score(row[scored].ipsae if scored in row else None, 2)
                for scored in chains
            ),
        )
    return table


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
    resolved_inputs = _normalize_inputs(resolve_chains(request.sequences))
    spec = resolve_model(request.model)
    if request.msa and not spec.supports_msa:
        raise ValueError(f"model {spec.spec!r} does not use MSA features; omit --msa")
    job_input = _job_input(spec.spec, resolved_inputs, request)
    run_dir, run_name = resolve_run_dir(request.out, request.name)
    if not request.quiet:
        _warn_without_mlx(out_console)

    # run.yaml is written once, as soon as its inputs are final: after fetching MSAs when --msa is set.
    resolve_file = partial(file_path, base=run_dir)
    prepared = prepare_prediction(job_input, name=run_name, resolve_file=resolve_file)
    make_run_dir(run_dir)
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
            ResolvedChainGroup(component_index=i, kind=comp.kind, chain_ids=list(cids))
            for i, (comp, cids) in enumerate(
                zip(job_input.assembly.components, resolved_chain_ids(prepared.assembly), strict=True)
            )
        ],
        resolved_options=ResolvedOptions.model_validate(job_input.options.document()),
    )

    def save_result(status: Literal["running", "succeeded", "failed", "canceled"], **extra: Any) -> None:
        nonlocal result
        result = result.model_copy(update={"status": status, **extra})
        result.write_yaml(result_yaml)

    save_result("running")

    header = _header(spec.spec, resolved_inputs, run_name)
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
                    fetched = fetch_msas(prepared.assembly, host_url=request.msa_server, cache=cache)
                    job_input = _with_msas(job_input, fetched, run_dir)
                    job_input.write_yaml(run_yaml)
                    run_yaml_written = True
                    prepared = prepare_prediction(job_input, name=run_name, resolve_file=resolve_file)
                else:
                    progress.on_msa_complete(skipped=True)
                prediction = run_predict(
                    loaded,
                    prepared.assembly,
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
                write_result(prediction, run_dir, name=run_name, output=job_input.output.document(), base=run_dir)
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
        resolved_inputs = _normalize_inputs(resolve_chains(request.sequences))
        # The API checks the model against its own catalog, which can differ from this machine's.
        job_input = _job_input(request.model.strip().lower(), resolved_inputs, request)
        msa_kinds = remote.msa_kinds(client, api_url, job_input.model) if request.msa else []
        run_dir, run_name = resolve_run_dir(request.out, request.name)
        header = _header(job_input.model, resolved_inputs, run_name)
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
            make_run_dir(run_dir)
            job_input.write_yaml(run_dir / "run.yaml")
            job, downloaded = remote.run_remote_job(
                job_input,
                run_dir,
                client=client,
                api_url=api_url,
                run_name=run_name,
                console=console,
                progress=progress,
            )
    if not request.quiet:
        _print_summary(console, job, run_dir, perf_counter() - started, downloaded)
    return job
