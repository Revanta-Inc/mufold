"""``mufold predict --remote``: send ``run.yaml`` to the Mu fold jobs API, store each job document it returns as
``result.yaml``, and download the finished samples under the names a local run uses.
"""

import base64
import hashlib
import json
import time
from collections.abc import Callable, Collection, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from rich.console import Console
from rich.markup import escape

from mufold.api import sample_prefix
from mufold.auth import TOKEN_ENV, AuthError, access_token, token_from_env
from mufold.cli.progress import RichProgress
from mufold.cli.schema import PredictionJob, PredictionJobInput, write_document

__all__ = ["MsaFiles", "RemoteJobError", "msa_kinds", "new_client", "run_remote_job"]

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "canceled"})
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
ATTEMPTS = 5
PARALLEL_REQUESTS = 8
# A guard against creating jobs without end: a rerun moves past each failed or canceled job of its run folder.
MAX_JOBS_PER_RUN = 100


class RemoteJobError(RuntimeError):
    """The Mu API refused a request, or the job did not succeed."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _RetryableError(RemoteJobError):
    """The API answered with a status worth retrying."""


def new_client() -> httpx.Client:
    return httpx.Client(timeout=30.0)


def msa_kinds(client: httpx.Client, api_url: str, model: str) -> list[str]:
    """The kinds of MSA (``unpaired``, ``paired``) that ``model`` accepts on the API; raise if it takes none."""
    models = {entry["id"]: entry for entry in _Api(client, api_url).models()}
    if model not in models:
        raise ValueError(f"unknown model {model!r} on {urlsplit(api_url).netloc}; expected one of: {', '.join(models)}")
    features = models[model].get("features", [])
    if kinds := [kind for kind in ("unpaired", "paired") if f"{kind}_msa" in features]:
        return kinds
    raise ValueError(f"model {model!r} does not use MSA features; omit --msa")


class MsaFiles:
    """MSAs in the signed-in organization's files, under ``mufold/msa/``."""

    def __init__(self, client: httpx.Client, api_url: str) -> None:
        self._api = _Api(client, api_url)
        if (files := _files_domain(api_url)) is None:
            raise ValueError(f"--msa needs the API at mu.<domain>, where organizations keep their files; got {api_url}")
        organization = self._api.profile()["organization_id"]
        self._url = f"{urlsplit(api_url).scheme}://{organization}.{files}/tree/mufold/msa"

    def find(self, paths: Collection[str], on_done: Callable[[int, int], None]) -> dict[str, str | None]:
        """The file ID of each ``mufold/msa/<path>``, or ``None`` where there is no such file."""
        return _parallel(lambda path: self._api.file_id(f"{self._url}/{path}"), paths, on_done)

    def upload(self, a3ms: Mapping[str, str], on_done: Callable[[int, int], None]) -> dict[str, str]:
        """Upload each MSA to its ``mufold/msa/<path>`` and return their file IDs."""
        return _parallel(lambda path: self._api.upload(f"{self._url}/{path}", a3ms[path].encode()), a3ms, on_done)

    def read(self, path: str) -> str | None:
        """The text of ``mufold/msa/<path>``, or ``None`` where there is no such file."""
        return self._api.text(f"{self._url}/{path}")

    def create(self, path: str, text: str) -> str | None:
        """Upload ``text`` to ``mufold/msa/<path>`` and return its file ID, or ``None`` if a file is already there."""
        return self._api.create_file(f"{self._url}/{path}", text.encode())


def run_remote_job(
    job_input: PredictionJobInput,
    run_dir: Path,
    *,
    client: httpx.Client,
    api_url: str,
    run_name: str,
    console: Console,
    progress: RichProgress,
) -> tuple[PredictionJob, dict[str, Path]]:
    """Submit ``job_input``, follow it, and download its files; return the job and each file URL's local path.

    Running the same input in the same run folder again, within 24 hours, picks up the job the first run made, unless
    that job failed or was canceled. Ctrl-C cancels the job. A failed or canceled job raises ``RemoteJobError`` after
    ``result.yaml`` is written; any error leaves the address of the job's page.
    """
    result_yaml = run_dir / "result.yaml"
    api = _Api(client, api_url)
    document = _create(api, job_input.document(), run_name, result_yaml, console)
    job_id = document["id"]
    progress.note(f"Job [bold]{job_id}[/] on {urlsplit(api_url).netloc}")
    try:
        try:
            document = _follow(api, document, result_yaml, progress)
        except KeyboardInterrupt:
            _cancel(api, lambda: job_id, result_yaml, console)
            raise
        job = PredictionJob.model_validate(document)
        if job.status == "failed":
            error = f": {job.error.message}" if job.error else ""
            raise RemoteJobError(f"job {job_id} failed{error}")
        if job.status == "canceled":
            raise RemoteJobError(f"job {job_id} was canceled")
        structure_suffix = ".bcif" if job_input.output.structure_format == "bcif" else ".cif"
        return job, _download_files(api, job, run_dir, structure_suffix, progress)
    except Exception:
        console.print(f"See job {job_id} at {api_url}/fold/jobs/{job_id}", highlight=False)
        raise


def _create(
    api: "_Api", job_input: dict[str, Any], run_name: str, result_yaml: Path, console: Console
) -> dict[str, Any]:
    """Create the job, or find the one an earlier run of ``job_input`` in ``run_name`` made; store its document."""
    for attempt in range(MAX_JOBS_PER_RUN):
        request_id = _request_id(run_name, job_input, attempt)
        try:
            document = api.create(job_input, request_id)
        except KeyboardInterrupt:
            # The job can exist without its create having answered: creating it again with the request ID finds it.
            _cancel(api, lambda request_id=request_id: api.create(job_input, request_id)["id"], result_yaml, console)
            raise
        # A new job starts queued, so a failed or canceled one is an earlier run's: make another.
        if document["status"] not in ("failed", "canceled"):
            break
    write_document(document, result_yaml)
    return document


def _request_id(run_name: str, job_input: dict[str, Any], attempt: int) -> str:
    """The request ID of the ``attempt``-th job of ``job_input`` in the run folder ``run_name``."""
    digest = hashlib.sha256(json.dumps([run_name, job_input, attempt], sort_keys=True).encode()).digest()
    return "r-" + base64.b32encode(digest).decode().lower()[:26]


def _files_domain(api_url: str) -> str | None:
    """``files.<domain>`` for an API at ``mu.<domain>``: each organization keeps its files at a host under it."""
    label, _, domain = (urlsplit(api_url).hostname or "").partition(".")
    return f"files.{domain}" if label == "mu" and domain else None


def _takes_token(url: str, api_url: str) -> bool:
    """Whether ``url`` is on the API or one of its organizations' file hosts, the only hosts the token is sent to."""
    parts, api = urlsplit(url), urlsplit(api_url)
    if parts.scheme != api.scheme:
        return False
    host, files = parts.hostname or "", _files_domain(api_url)
    return parts.netloc == api.netloc or (files is not None and (host == files or host.endswith(f".{files}")))


class _Api:
    """Authenticated Mu API calls, retried on network errors and temporary server errors."""

    def __init__(self, client: httpx.Client, api_url: str) -> None:
        self.client = client
        self.api_url = api_url

    def create(self, job_input: dict[str, Any], request_id: str) -> dict[str, Any]:
        # The request ID makes retries safe: the API returns the job the first attempt created.
        return self._json("POST", f"{self.api_url}/v1/jobs", params={"request": request_id}, json=job_input)

    def events(self, job_id: str) -> Iterator[tuple[str, Any]]:
        """The job's server-sent events as ``(event, data)``, until the API ends the stream."""
        url = f"{self.api_url}/v1/jobs/{job_id}"
        headers = {**self._headers(), "Accept": "text/event-stream"}
        # The API sends a heartbeat every 30 seconds, so a minute without data means the connection is gone.
        with self.client.stream("GET", url, headers=headers, timeout=httpx.Timeout(30.0, read=60.0)) as response:
            if response.is_error:
                response.read()
                raise _error(response)
            event, data = "message", []
            for line in response.iter_lines():
                if line.startswith("event:"):
                    event = line.removeprefix("event:").strip()
                elif line.startswith("data:"):
                    data.append(line.removeprefix("data:").removeprefix(" "))
                elif not line:
                    if data:
                        yield event, json.loads("\n".join(data))
                    event, data = "message", []

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._json("POST", f"{self.api_url}/v1/jobs/{job_id}/cancel")

    def models(self) -> list[dict[str, Any]]:
        return self._json("GET", f"{self.api_url}/v1/models")["models"]

    def profile(self) -> dict[str, Any]:
        return self._json("GET", f"{self.api_url}/v1/me")

    def upload(self, url: str, content: bytes) -> str:
        """Upload ``content`` to the file path ``url`` and return its file ID."""
        try:
            return self._post_file(url, content)
        except RemoteJobError as error:
            # Another run uploaded the same MSA in the meantime, or a retried upload had already succeeded.
            if error.status_code == 409 and (file_id := self.file_id(url)):
                return file_id
            raise

    def create_file(self, url: str, content: bytes) -> str | None:
        """Upload ``content`` to the file path ``url`` and return its ID, or ``None`` if a file is already there."""
        try:
            return self._post_file(url, content)
        except RemoteJobError as error:
            if error.status_code == 409:
                return None
            raise

    def text(self, url: str) -> str | None:
        """The text of the file at the file path ``url``, or ``None`` if there is none."""

        def send() -> str | None:
            response = self.client.get(url, headers=self._headers())
            if response.status_code == 404:
                return None
            if response.is_error:
                raise _error(response)
            return response.text

        return _retry(send)

    def _post_file(self, url: str, content: bytes) -> str:
        headers = {"Content-Type": "application/octet-stream", "Accept": "application/json"}
        return self._json("POST", url, content=content, headers=headers)["id"]

    def file_id(self, url: str) -> str | None:
        """The ID of the file at the file path ``url``, or ``None`` if there is none."""

        def send() -> str | None:
            # A file path answers with its file ID as the ETag.
            response = self.client.head(url, headers={**self._headers(), "Accept-Encoding": "identity"})
            if response.status_code == 404:
                return None
            if response.is_error:
                raise _error(response)
            return response.headers["ETag"].strip('"')

        return _retry(send)

    def download(self, url: str, dest: Path, on_bytes: Callable[[int], None]) -> None:
        partial = dest.with_name(f"{dest.name}.part")

        def send() -> None:
            # A file elsewhere, such as at a signed URL, is fetched without the access token.
            headers = self._headers() if _takes_token(url, self.api_url) else {}
            with self.client.stream("GET", url, headers=headers, timeout=120.0) as response:
                if response.is_error:
                    response.read()
                    raise _error(response)
                with partial.open("wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
                        on_bytes(len(chunk))
            partial.replace(dest)

        _retry(send)

    def _json(self, method: str, url: str, *, headers: Mapping[str, str] | None = None, **kwargs: Any) -> Any:
        def send() -> Any:
            response = self.client.request(method, url, headers={**self._headers(), **(headers or {})}, **kwargs)
            if response.is_error:
                raise _error(response)
            return response.json()

        return _retry(send)

    def _headers(self) -> dict[str, str]:
        # Asked for on every request, so a session refreshes its access token during a long job.
        return {"Authorization": f"Bearer {access_token(self.client, self.api_url)}"}


def _retry[T](send: Callable[[], T]) -> T:
    for attempt in range(ATTEMPTS - 1):
        try:
            return send()
        except (httpx.TransportError, _RetryableError):
            time.sleep(min(2.0**attempt, 10.0))
    return send()


def _parallel[T, R](send: Callable[[T], R], items: Collection[T], on_done: Callable[[int, int], None]) -> dict[T, R]:
    """``send`` each item, ``PARALLEL_REQUESTS`` at a time; report how many of them are done after each."""
    results: dict[T, R] = {}
    on_done(0, len(items))
    with ThreadPoolExecutor(PARALLEL_REQUESTS) as pool:
        futures = {pool.submit(send, item): item for item in items}
        try:
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                on_done(len(results), len(items))
        except BaseException:
            # On an error or Ctrl-C, drop the requests not yet sent instead of waiting for them.
            pool.shutdown(cancel_futures=True)
            raise
    return results


def _follow(api: _Api, document: dict[str, Any], result_yaml: Path, progress: RichProgress) -> dict[str, Any]:
    """Follow the job's events until it finishes: store each new job document and show its status and progress."""
    progress.on_job_status(document["status"])
    failures = 0
    while document["status"] not in TERMINAL_STATUSES:
        try:
            received = False
            for event, data in api.events(document["id"]):
                received, failures = True, 0
                if event == "progress":
                    progress.on_prediction_progress(data["stage"], data["completed"], data["total"])
                elif event == "job" and data != document:
                    write_document(data, result_yaml)
                    if data["status"] != document["status"]:
                        progress.on_job_status(data["status"])
                    document = data
                    if document["status"] in TERMINAL_STATUSES:
                        break
            if not received:
                # Every stream starts with the job, so one that sent nothing is broken.
                raise _RetryableError(f"the event stream of job {document['id']} ended without any event")
        except (httpx.TransportError, _RetryableError):
            failures += 1
            if failures == ATTEMPTS:
                raise
        if document["status"] not in TERMINAL_STATUSES:
            # A stream also ends when its access token expires or after an hour: reconnecting picks up a fresh token.
            time.sleep(min(2.0**failures, 10.0))
    return document


def _cancel(api: _Api, find_job_id: Callable[[], str], result_yaml: Path, console: Console) -> None:
    job_id = ""
    try:
        job_id = find_job_id()
        write_document(api.cancel(job_id), result_yaml)
    except (httpx.HTTPError, RemoteJobError, AuthError) as exc:
        target = f"job {job_id}" if job_id else "the job"
        console.print(f"[yellow]Could not cancel {target}:[/] {escape(str(exc))}", highlight=False)
    else:
        console.print(f"Canceled job {job_id}.", highlight=False)


def _download_files(
    api: _Api, job: PredictionJob, run_dir: Path, structure_suffix: str, progress: RichProgress
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    if job.result is not None:
        for sample in job.result.samples:
            prefix = sample_prefix(sample.rank)
            files[sample.structure.url] = run_dir / f"{prefix}{structure_suffix}"
            if sample.confidence is not None:
                files[sample.confidence.url] = run_dir / f"{prefix}_pae.npz"
        if job.result.distogram is not None:
            files[job.result.distogram.url] = run_dir / "distogram.npz"
    _parallel(lambda url: api.download(url, files[url], progress.on_download_bytes), files, progress.on_download)
    return files


def _error(response: httpx.Response) -> RemoteJobError:
    """Turn the API's ``{error, body, issues}`` error into a ``RemoteJobError``."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        payload = {}
    message = str(payload.get("body") or payload.get("error") or f"HTTP {response.status_code}")
    if issues := payload.get("issues"):
        message += " (" + "; ".join(f"{issue.get('path') or '/'}: {issue.get('message')}" for issue in issues) + ")"
    if response.status_code == 401:
        message += f" Check {TOKEN_ENV}." if token_from_env() else " Run `mufold login`."
    request = response.request
    error = _RetryableError if response.status_code in RETRY_STATUSES else RemoteJobError
    return error(f"{request.method} {request.url.copy_with(query=None)}: {message}", response.status_code)
