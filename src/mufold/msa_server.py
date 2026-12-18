import hashlib
import io
import json
import os
import random
import tarfile
import tempfile
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
import zstandard as zstd

from mufold import __version__
from mufold.msa import parse_fasta
from mufold.progress import ProgressObserver, active_progress, active_signal, check_aborted, progress_observer

if TYPE_CHECKING:
    from mufold.job import Assembly

__all__ = [
    "DEFAULT_HOST_URL",
    "MSA_CACHE_ENV",
    "ChainAlignments",
    "MsaCacheLike",
    "MsaServerError",
    "default_host_url",
    "default_msa_cache_dir",
    "fetch_alignments",
    "fetch_msas",
    "key_paired_rows",
    "msa_cache_paths",
    "msa_keys",
    "paired_row_key",
    "resolve_msa_cache",
    "run_mmseqs2",
]

DEFAULT_HOST_URL = os.environ.get("MMSEQS_SERVICE_HOST_URL", "https://api.colabfold.com")
MSA_CACHE_ENV = "MUFOLD_MSA_CACHE"
USER_AGENT = f"mufold/{__version__}"


def default_host_url() -> str:
    """Resolve ``MMSEQS_SERVICE_HOST_URL`` at call time, falling back to ColabFold's public API."""
    return os.environ.get("MMSEQS_SERVICE_HOST_URL") or DEFAULT_HOST_URL


type PairingStrategy = Literal["greedy", "complete"]
type MsaCacheLike = str | os.PathLike[str] | bool | None

_FALSY_ENV = frozenset({"", "0", "false", "no", "off"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def default_msa_cache_dir() -> Path:
    """Default on-disk MSA cache directory: ``$XDG_CACHE_HOME/mufold/msa`` or ``~/.cache/mufold/msa``."""
    base = os.environ.get("XDG_CACHE_HOME", "")
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return root / "mufold" / "msa"


def resolve_msa_cache(cache: MsaCacheLike = None, *, default: bool = False) -> Path | None:
    """Resolve an explicit cache option or ``MUFOLD_MSA_CACHE`` environment variable."""
    if cache is False:
        return None
    if cache is True:
        return default_msa_cache_dir()
    if cache is not None:
        return Path(cache).expanduser()
    env = os.environ.get(MSA_CACHE_ENV)
    if env is None:
        return default_msa_cache_dir() if default else None
    normalized = env.strip().lower()
    if normalized in _FALSY_ENV:
        return None
    if normalized in _TRUTHY_ENV:
        return default_msa_cache_dir()
    return Path(env).expanduser()


# Numeric FASTA ids the service keys its results by; ColabFold starts at 101.
_FIRST_ID = 101
_REQUEST_ATTEMPTS = 5
_SUBMIT_ATTEMPTS = 60  # RATELIMIT / UNKNOWN resubmissions
_STATUS_ATTEMPTS = 720  # ~1.5 h of polling at 5-10 s


class MsaServerError(RuntimeError):
    pass


def _mode(*, pairing: bool, use_env: bool, use_filter: bool, strategy: PairingStrategy) -> str:
    if pairing:
        mode = "pairgreedy" if strategy == "greedy" else "paircomplete"
        return f"{mode}-env" if use_env else mode
    if use_filter:
        return "env" if use_env else "all"
    return "env-nofilter" if use_env else "nofilter"


def _result_files(*, pairing: bool, use_env: bool) -> list[str]:
    if pairing:
        return ["pair.a3m"]
    return ["uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"] if use_env else ["uniref.a3m"]


def _split_by_query(texts: Sequence[str]) -> dict[int, str]:
    blocks: dict[int, list[str]] = {}
    for text in texts:
        for chunk in text.split("\x00"):
            if not chunk.strip():
                continue
            first = chunk.lstrip("\n").split("\n", 1)[0]
            query_id = int(first[1:].strip())
            blocks.setdefault(query_id, []).append(chunk.strip("\n") + "\n")
    return {k: "".join(v) for k, v in blocks.items()}


def run_mmseqs2(
    seqs: Sequence[str],
    *,
    pairing: bool = False,
    use_env: bool = True,
    use_filter: bool = True,
    pairing_strategy: PairingStrategy = "greedy",
    host_url: str | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[str]:
    """Search the service; return one A3M text per input sequence, in input order."""
    resolved_host = default_host_url() if host_url is None else host_url
    unique = list(dict.fromkeys(seqs))
    mode = _mode(pairing=pairing, use_env=use_env, use_filter=use_filter, strategy=pairing_strategy)
    endpoint = "ticket/pair" if pairing else "ticket/msa"
    owned = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(30.0, connect=6.02))
    if http.headers.get("User-Agent", "").startswith("python-httpx/"):
        # httpx's default; the service asks clients to identify themselves.
        http.headers["User-Agent"] = USER_AGENT
    obs = active_progress()
    sig = active_signal()
    if sig is not None:
        sig.raise_if_aborted()

        def abortable_sleep(seconds: float) -> None:
            if sig.wait(seconds):
                sig.raise_if_aborted()

        sleep = abortable_sleep
    try:
        ticket = _submit_and_wait(http, resolved_host, endpoint, unique, mode, sleep, obs=obs)
        archive = _download_archive(http, f"{resolved_host}/result/download/{ticket}", sleep, obs=obs)
    finally:
        if owned:
            http.close()

    texts = []
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        names = set(tar.getnames())
        for name in _result_files(pairing=pairing, use_env=use_env):
            if name not in names:
                raise MsaServerError(f"result archive has no {name} (has {sorted(names)})")
            member = tar.extractfile(name)
            assert member is not None
            texts.append(member.read().decode())
    by_id = _split_by_query(texts)
    missing = [i for i in range(len(unique)) if _FIRST_ID + i not in by_id]
    if missing:
        raise MsaServerError(f"no alignment returned for queries {missing}")
    return [by_id[_FIRST_ID + unique.index(seq)] for seq in seqs]


def _request(
    http: httpx.Client, method: str, url: str, sleep: Callable[[float], None], **kwargs: object
) -> httpx.Response:
    for attempt in range(1, _REQUEST_ATTEMPTS + 1):
        check_aborted()
        try:
            response = http.request(method, url, **kwargs)  # ty: ignore[invalid-argument-type]
            response.raise_for_status()
            return response
        except httpx.HTTPError:
            if attempt == _REQUEST_ATTEMPTS:
                raise
            sleep(min(30, 2**attempt))
    raise AssertionError("unreachable")


def _json(response: httpx.Response) -> dict:
    try:
        return response.json()
    except ValueError:
        return {"status": "ERROR", "detail": response.text[:200]}


def _download_archive(
    http: httpx.Client,
    url: str,
    sleep: Callable[[float], None],
    *,
    obs: ProgressObserver | None = None,
) -> bytes:
    if obs is None and active_signal() is None:
        return _request(http, "GET", url, sleep).content
    receiver = obs or progress_observer()
    receiver.on_msa_status("downloading")
    for attempt in range(1, _REQUEST_ATTEMPTS + 1):
        check_aborted()
        try:
            with http.stream("GET", url) as response:
                response.raise_for_status()
                header = response.headers.get("Content-Length")
                total = int(header) if header and header.isdigit() else None
                buf = bytearray()
                receiver.on_msa_download(0, total)
                for chunk in response.iter_bytes():
                    check_aborted()
                    buf.extend(chunk)
                    receiver.on_msa_download(len(buf), total)
                return bytes(buf)
        except httpx.HTTPError:
            if attempt == _REQUEST_ATTEMPTS:
                raise
            sleep(min(30, 2**attempt))
    raise AssertionError("unreachable")


def _submit_and_wait(
    http: httpx.Client,
    host_url: str,
    endpoint: str,
    seqs: Sequence[str],
    mode: str,
    sleep: Callable[[float], None],
    *,
    obs: ProgressObserver | None = None,
) -> str:
    query = "".join(f">{_FIRST_ID + i}\n{seq}\n" for i, seq in enumerate(seqs))

    def submit() -> dict:
        response = _request(http, "POST", f"{host_url}/{endpoint}", sleep, data={"q": query, "mode": mode})
        return _json(response)

    if obs is not None:
        obs.on_msa_status("submitting", detail="paired" if endpoint.endswith("/pair") else "")
    out = submit()
    for _ in range(_SUBMIT_ATTEMPTS):
        status = out.get("status")
        if status not in ("UNKNOWN", "RATELIMIT"):
            break
        if obs is not None:
            obs.on_msa_status("rate limited" if status == "RATELIMIT" else "waiting")
        sleep(5 + random.randint(0, 5))
        out = submit()
    else:
        raise MsaServerError("the MSA server did not accept the job (rate limited)")
    _raise_for_status(out)

    ticket = out.get("id")
    if not ticket:
        raise MsaServerError(f"the MSA server returned no ticket: {out}")
    for _ in range(_STATUS_ATTEMPTS):
        status = out.get("status")
        if status not in ("UNKNOWN", "RUNNING", "PENDING"):
            break
        if obs is not None:
            obs.on_msa_status(str(status).lower())
        sleep(5 + random.randint(0, 5))
        out = _json(_request(http, "GET", f"{host_url}/ticket/{ticket}", sleep))
    else:
        raise MsaServerError(f"MSA job {ticket} did not finish")
    _raise_for_status(out)
    if out.get("status") != "COMPLETE":
        raise MsaServerError(f"unexpected MSA job status: {out}")
    return str(ticket)


def _raise_for_status(out: dict) -> None:
    match out.get("status"):
        case "ERROR":
            raise MsaServerError(f"the MSA server rejected the job; check the sequences are valid: {out}")
        case "MAINTENANCE":
            raise MsaServerError("the MSA server is under maintenance; try again later")


def key_paired_rows(a3m: str) -> str:
    sequences, headers = parse_fasta(a3m)
    lines = []
    for k, (seq, header) in enumerate(zip(sequences, headers, strict=True)):
        if k == 0:
            lines += [">query", seq]
            continue
        name, rest = [*header.split(maxsplit=1), ""][:2]
        # The species regex stops at the first underscore after the prefix, so
        # the accession must not contain one (UniRef accessions never do).
        accession = name.removeprefix("UniRef100_").replace("_", "-").replace("/", "-")
        lines += [f">UniRef100_{accession}_{k}/" + (f"\t{rest}" if rest else ""), seq]
    return "\n".join(lines) + "\n"


def paired_row_key(header: str) -> int:
    """The row key :func:`key_paired_rows` wrote into a header, or -1 if none."""
    parts = header.lstrip(">").split()
    name = parts[0] if parts else ""
    if not (name.startswith("UniRef100_") and name.endswith("/")):
        return -1
    key = name[:-1].rsplit("_", 1)[-1]
    return int(key) if key.isdigit() else -1


@dataclass(frozen=True, slots=True)
class ChainAlignments:
    unpaired: str | None
    paired: str | None


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_zst(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    try:
        return zstd.ZstdDecompressor().decompress(raw).decode("utf-8")
    except (zstd.ZstdError, UnicodeDecodeError):
        return None


def _write_zst(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = zstd.ZstdCompressor(level=3).compress(text.encode("utf-8"))
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(compressed)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _count_a3m_sequences(alignments: Collection[ChainAlignments]) -> int:
    total = 0
    for item in alignments:
        if item.unpaired:
            total += sum(1 for line in item.unpaired.splitlines() if line.startswith(">"))
    return total


def msa_keys(
    seqs: Sequence[str], *, pairing: bool = True, host_url: str | None = None
) -> dict[str, tuple[str, str | None]]:
    """Return ``{seq: (unpaired_key, paired_key)}``: digests of the MSA searches for ``seqs`` on ``host_url``.

    The unpaired key identifies one sequence's search; the paired key, shared by every chain, identifies the paired
    search over all distinct ``seqs`` (``None`` without pairing or with a single distinct sequence).
    """
    distinct = sorted(set(seqs))
    host_key = (default_host_url() if host_url is None else host_url).rstrip("/")
    paired = (
        _digest({"v": 1, "kind": "paired", "host": host_key, "seqs": distinct})
        if pairing and len(distinct) > 1
        else None
    )
    return {seq: (_digest({"v": 1, "kind": "unpaired", "host": host_key, "seq": seq}), paired) for seq in distinct}


def msa_cache_paths(
    seqs: Sequence[str],
    *,
    pairing: bool = True,
    host_url: str | None = None,
    cache: MsaCacheLike = None,
) -> dict[str, tuple[Path | None, Path | None]]:
    """Return ``{seq: (unpaired_cache_path, paired_cache_path)}`` for ``seqs``, or ``(None, None)`` if uncached."""
    keys = msa_keys(seqs, pairing=pairing, host_url=host_url)
    cache_dir = resolve_msa_cache(cache)
    if cache_dir is None:
        return dict.fromkeys(keys, (None, None))
    return {
        seq: (
            cache_dir / unpaired[:2] / f"{unpaired}.a3m.zst",
            cache_dir / paired[:2] / f"{paired}.json.zst" if paired else None,
        )
        for seq, (unpaired, paired) in keys.items()
    }


def fetch_alignments(
    seqs: Sequence[str],
    *,
    unpaired: Collection[str] | None = None,
    pairing: bool = True,
    host_url: str | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    cache: MsaCacheLike = None,
) -> dict[str, ChainAlignments]:
    resolved_host = default_host_url() if host_url is None else host_url
    distinct = sorted(set(seqs))
    cache_dir = resolve_msa_cache(cache)
    cache_paths = msa_cache_paths(distinct, pairing=pairing, host_url=resolved_host, cache=cache_dir)
    kwargs: dict[str, Any] = {"host_url": resolved_host, "client": client, "sleep": sleep}
    todo = [s for s in distinct if unpaired is None or s in unpaired]

    found: dict[str, str] = {}
    missing_unpaired: list[str] = []
    used_network = False
    for seq in todo:
        path = cache_paths[seq][0]
        hit = _read_zst(path) if path is not None else None
        if hit is not None:
            found[seq] = hit
        else:
            missing_unpaired.append(seq)
    if missing_unpaired:
        used_network = True
        fetched = dict(zip(missing_unpaired, run_mmseqs2(missing_unpaired, **kwargs), strict=True))
        found.update(fetched)
        for seq, a3m in fetched.items():
            path = cache_paths[seq][0]
            if path is not None:
                _write_zst(path, a3m)

    paired: dict[str, str] = {}
    if pairing and len(distinct) > 1:
        pair_path = cache_paths[distinct[0]][1]
        cached_pair = _read_zst(pair_path) if pair_path is not None else None
        if cached_pair is not None:
            try:
                loaded = json.loads(cached_pair)
                if isinstance(loaded, dict) and all(s in loaded for s in distinct):
                    paired = {s: str(loaded[s]) for s in distinct}
            except ValueError:
                paired = {}
        if not paired:
            used_network = True
            results = run_mmseqs2(distinct, pairing=True, use_env=False, **kwargs)
            paired = {s: key_paired_rows(a3m) for s, a3m in zip(distinct, results, strict=True)}
            if pair_path is not None:
                _write_zst(pair_path, json.dumps(paired))

    alignments = {s: ChainAlignments(found.get(s), paired.get(s)) for s in distinct}
    progress_observer().on_msa_complete(
        num_sequences=_count_a3m_sequences(alignments.values()),
        cached=cache_dir is not None and not used_network,
    )
    return alignments


def fetch_msas(
    job: "Assembly",
    *,
    pairing: bool = True,
    host_url: str | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    cache: MsaCacheLike = None,
) -> "Assembly":
    """Search the ColabFold MSA server for all protein entries in `job` without alignments."""
    from mufold.job import Protein, has_chain_break

    todo = [entry for entry in job.components if isinstance(entry, Protein) and not entry.has_msa()]
    if not todo:
        return job
    broken = [entry.sequence for entry in todo if has_chain_break(entry)]
    if broken:
        raise ValueError(
            f"cannot search for the alignment of {broken[0]!r}: it has chain breaks; supply its alignment over the "
            "whole string, or split it into one Protein entry per chain"
        )
    found = fetch_alignments(
        [e.sequence for e in todo],
        pairing=pairing,
        host_url=host_url,
        client=client,
        sleep=sleep,
        cache=cache,
    )
    return replace(
        job,
        components=tuple(
            replace(entry, unpaired_msa=found[entry.sequence].unpaired, paired_msa=found[entry.sequence].paired)
            if isinstance(entry, Protein) and not entry.has_msa()
            else entry
            for entry in job.components
        ),
    )
