import json
from collections.abc import Callable, Sequence
from io import StringIO
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
import pytest
import yaml
from rich.console import Console

import mufold.cli.predict as predict_mod
import mufold.cli.remote as remote
from mufold.auth import AuthError
from mufold.cli.predict import PredictRequest, run_predict_command
from mufold.cli.remote import RemoteJobError
from mufold.cli.schema import write_document
from mufold.msa_server import DEFAULT_HOST_URL, ChainAlignments, msa_cache_paths

API = "https://mu.test"
FILES = "https://org-1.files.test"
JOB_ID = "job-01kc0000000000000000000001"


def _job(status: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": JOB_ID,
        "kind": "prediction",
        "status": status,
        "model": "boltz2",
        "model_revision": "2026-11-01",
        "created_by": "u-1",
        "created_at": "2026-12-09T10:00:00Z",
        "resolved_chains": [{"component_index": 0, "kind": "protein", "chain_ids": ["A"]}],
        "resolved_options": {"seed": 0, "num_samples": 1},
        **extra,
    }


SUCCEEDED = _job(
    "succeeded",
    started_at="2026-12-09T10:00:05Z",
    completed_at="2026-12-09T10:01:00Z",
    result={
        "samples": [
            {
                "rank": 0,
                "mean_plddt": 91.5,
                "ptm": 0.9,
                "native": {"ranking_score": 0.9},
                "structure": {"id": "f-1", "url": f"{FILES}/files/f-1/download"},
                "confidence": {"id": "f-2", "url": f"{FILES}/files/f-2/download"},
            }
        ]
    },
)


Stream = list[tuple[str, Any]]


class FakeJobsApi:
    """The Mu API: each GET of the job answers with the next of ``streams``, a list of server-sent events."""

    def __init__(self, streams: list[Stream | BaseException]) -> None:
        self.streams = streams
        self.requests: list[httpx.Request] = []
        self.files: dict[str, str] = {}
        self.uploads: dict[str, bytes] = {}
        self.lock = Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            return self._respond(request)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/v1/jobs":
            return httpx.Response(202, json=_job("queued"))
        if request.method == "GET" and path == f"/v1/jobs/{JOB_ID}":
            stream = self.streams.pop(0)
            if isinstance(stream, BaseException):
                raise stream
            body = ": heartbeat\n\n" + "".join(
                f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in stream
            )
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=body)
        if request.method == "POST" and path == f"/v1/jobs/{JOB_ID}/cancel":
            return httpx.Response(200, json=_job("canceled", completed_at="2026-12-09T10:00:09Z"))
        if request.method == "GET" and path == "/v1/models":
            models = [
                {"id": "boltz2", "features": ["unpaired_msa", "paired_msa"]},
                {"id": "esmfold2:fast", "features": []},
            ]
            return httpx.Response(200, json={"models": models})
        if request.method == "GET" and path == "/v1/me":
            return httpx.Response(200, json={"user_id": "u-1", "handle": "mo", "organization_id": "org-1"})
        if request.method == "HEAD" and path in self.files:
            return httpx.Response(200, headers={"ETag": f'"{self.files[path]}"'})
        if request.method == "POST" and path.startswith("/tree/"):
            self.files[path] = f"f-{len(self.files) + 1}"
            self.uploads[path] = request.content
            return httpx.Response(201, json={"id": self.files[path], "path": path.removeprefix("/tree")})
        if path.startswith("/files/"):
            return httpx.Response(200, content=f"contents of {path}".encode())
        return httpx.Response(404, json={"error": "not_found", "body": "Not found."})


@pytest.fixture(autouse=True)
def signed_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("MU_TOKEN", "mu_at_test")
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)


def _use(monkeypatch: pytest.MonkeyPatch, api: Callable[[httpx.Request], httpx.Response]) -> None:
    monkeypatch.setattr(remote, "new_client", lambda: httpx.Client(transport=httpx.MockTransport(api)))


def _predict(tmp_path: Path, *, sequences: Sequence[str] = ("MKV",), **kwargs: Any) -> tuple[Any, str]:
    out = StringIO()
    request = PredictRequest(sequences=sequences, out=str(tmp_path), remote=True, api_url=API, **kwargs)
    return run_predict_command(request, console=Console(file=out, width=1000)), out.getvalue()


def test_remote_predict_stores_api_documents_and_downloads_samples(monkeypatch, tmp_path: Path):
    running = _job("running", started_at="2026-12-09T10:00:05Z")
    trunk = [("progress", {"stage": "trunk", "completed": done, "total": 4}) for done in (0, 2.5, 4)]
    # The first stream ends early, the second breaks off: both are followed by a new stream.
    api = FakeJobsApi(
        [[("job", _job("queued")), ("job", running), *trunk], httpx.ReadTimeout("idle"), [("job", SUCCEEDED)]]
    )
    _use(monkeypatch, api)

    job, output = _predict(tmp_path, name="r-01kc0000000000000000000000")

    run_dir = tmp_path / "r-01kc0000000000000000000000"
    create, *streams = [r for r in api.requests if r.url.host == "mu.test"]
    assert create.url.params["request"] == "r-01kc0000000000000000000000"
    assert json.loads(create.content) == yaml.safe_load((run_dir / "run.yaml").read_text())
    assert [r.headers["Accept"] for r in streams] == ["text/event-stream"] * 3
    assert all(r.headers["Authorization"] == "Bearer mu_at_test" for r in api.requests)
    for line in ("[job] queued", "[job] running", "[trunk] running (4 passes)...", "[trunk] done", "[job] succeeded"):
        assert line in output
    assert "[download] 2/2 files · 62 B" in output
    # Fields the CLI does not know are kept.
    assert yaml.safe_load((run_dir / "result.yaml").read_text()) == SUCCEEDED
    assert (run_dir / "a0001.bcif").read_bytes() == b"contents of /files/f-1/download"
    assert (run_dir / "a0001_pae.npz").read_bytes() == b"contents of /files/f-2/download"
    assert not list(run_dir.glob("*.part"))
    assert job.status == "succeeded"
    assert f"Job {JOB_ID} on mu.test" in output
    assert str(run_dir / "a0001.bcif") in output


def test_remote_predict_reports_a_failed_job(monkeypatch, tmp_path: Path):
    failed = _job("failed", error={"code": "out_of_memory", "message": "Out of GPU memory.", "retryable": False})
    _use(monkeypatch, FakeJobsApi([[("job", failed)]]))

    with pytest.raises(RemoteJobError, match="failed: Out of GPU memory"):
        _predict(tmp_path, name="run")

    assert yaml.safe_load((tmp_path / "run" / "result.yaml").read_text()) == failed


def test_ctrl_c_cancels_the_remote_job(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([KeyboardInterrupt()])
    _use(monkeypatch, api)

    with pytest.raises(KeyboardInterrupt):
        _predict(tmp_path, name="run")

    assert api.requests[-1].url.path == f"/v1/jobs/{JOB_ID}/cancel"
    assert yaml.safe_load((tmp_path / "run" / "result.yaml").read_text())["status"] == "canceled"


def test_remote_requests_are_retried_and_api_errors_are_readable(monkeypatch, tmp_path: Path):
    attempts = iter(
        [
            httpx.Response(503, json={"error": "unavailable", "body": "Try again."}),
            httpx.Response(
                400,
                json={
                    "error": "invalid_request",
                    "body": "Invalid job input.",
                    "issues": [{"path": "/model", "message": "Unknown model."}],
                },
            ),
        ]
    )
    _use(monkeypatch, lambda request: next(attempts))

    with pytest.raises(RemoteJobError, match=r"Invalid job input\. \(/model: Unknown model\.\)"):
        _predict(tmp_path, name="run")


def _fake_alignments(searches: list[bool]) -> Callable[..., dict[str, ChainAlignments]]:
    def fetch_alignments(seqs, *, pairing, host_url, cache):
        searches.append(pairing)
        return {s: ChainAlignments(f">u\n{s}\n", f">p\n{s}\n" if pairing else None) for s in sorted(set(seqs))}

    return fetch_alignments


def _cache_key(path: Path | None) -> str:
    assert path is not None
    return path.name.split(".")[0]


def test_remote_msas_are_uploaded_under_their_msa_cache_keys(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])
    _use(monkeypatch, api)
    searches: list[bool] = []
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments(searches))

    _, output = _predict(tmp_path, sequences=("MKV", "MKV", "GGS"), name="run", msa=True)

    # The organization's files are named like the local MSA cache's: by chain, and by complex for the paired search.
    cache = msa_cache_paths(["MKV", "GGS"], host_url=DEFAULT_HOST_URL, cache=tmp_path / "cache")
    unpaired, paired = {seq: _cache_key(paths[0]) for seq, paths in cache.items()}, _cache_key(cache["MKV"][1])

    def path(seq: str, kind: str) -> str:
        return (
            f"/tree/mufold/msa/{unpaired[seq][:2]}/{unpaired[seq]}.a3m"
            if kind == "unpaired"
            else f"/tree/mufold/msa/{paired[:2]}/{paired}/{unpaired[seq]}.a3m"
        )

    kinds = ("unpaired", "paired")
    assert api.uploads == {path(seq, kind): f">{kind[0]}\n{seq}\n".encode() for seq in ("MKV", "GGS") for kind in kinds}
    assert {r.url.host for r in api.requests if r.url.path.startswith("/tree/")} == {"org-1.files.test"}
    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    msas = [{kind: api.files[path(seq, kind)] for kind in kinds} for seq in ("MKV", "MKV", "GGS")]
    assert [c["msa"] for c in components] == msas
    assert searches == [True]
    assert "[msa] 4 uploaded" in output


def test_msas_the_organization_has_are_neither_searched_nor_uploaded(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])
    unpaired = _cache_key(msa_cache_paths(["MKV"], cache=tmp_path / "cache")["MKV"][0])
    api.files[f"/tree/mufold/msa/{unpaired[:2]}/{unpaired}.a3m"] = "f-shared"
    _use(monkeypatch, api)
    searches: list[bool] = []
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments(searches))

    _, output = _predict(tmp_path, name="run", msa=True)

    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    assert components[0]["msa"] == {"unpaired": "f-shared"}
    assert searches == []
    assert api.uploads == {}
    assert "[msa] 1 found" in output


def test_an_msa_uploaded_by_a_parallel_run_is_reused(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.startswith("/tree/"):
            api.files[request.url.path] = "f-parallel"  # The other run's upload landed first.
            return httpx.Response(409, json={"error": "path_conflict", "body": "Choose another path and upload again."})
        return api(request)

    _use(monkeypatch, handler)
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments([]))

    _predict(tmp_path, name="run", msa=True)

    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    assert components[0]["msa"] == {"unpaired": "f-parallel"}


def test_remote_predict_checks_flags_and_sign_in_before_creating_the_run(monkeypatch, tmp_path: Path):
    _use(monkeypatch, FakeJobsApi([]))
    with pytest.raises(ValueError, match="--remote does not support --weights, --kernel"):
        _predict(tmp_path, weights="model.pt", kernel="xla")
    with pytest.raises(ValueError, match="'esmfold2:fast' does not use MSA features"):
        _predict(tmp_path, name="run", model="esmfold2:fast", msa=True)
    assert not (tmp_path / "run").exists()

    monkeypatch.delenv("MU_TOKEN")
    with pytest.raises(AuthError, match="Not logged in"):
        _predict(tmp_path, name="run")
    assert not (tmp_path / "run").exists()


def test_a_failed_msa_lookup_drops_the_lookups_not_yet_sent(monkeypatch, tmp_path: Path):
    lookups: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            lookups.append(request)
            return httpx.Response(403, json={"error": "forbidden", "body": "No access to these files."})
        return FakeJobsApi([])(request)

    _use(monkeypatch, handler)
    monkeypatch.setattr(remote, "PARALLEL_REQUESTS", 1)
    sequences = ["MKV" + "G" * n for n in range(1, 6)]

    with pytest.raises(RemoteJobError, match="No access to these files"):
        _predict(tmp_path, sequences=sequences, name="run", msa=True)

    # 5 chains have 10 MSAs to look up; one more may already have been sent when the first failed.
    assert len(lookups) <= 2


def test_result_yaml_is_replaced_whole(monkeypatch, tmp_path: Path):
    result_yaml = tmp_path / "result.yaml"
    write_document(_job("queued"), result_yaml)
    write_document(_job("running"), result_yaml)
    (tmp_path / "plain.yaml").write_text("")

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_document(SUCCEEDED, result_yaml)

    # A write that fails leaves the previous document, with the permissions write_text gives, and no temporary file.
    assert yaml.safe_load(result_yaml.read_text()) == _job("running")
    assert result_yaml.stat().st_mode == (tmp_path / "plain.yaml").stat().st_mode
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plain.yaml", "result.yaml"]
