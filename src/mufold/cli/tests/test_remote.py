import json
import re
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
        "resolved_chains": [{"component_index": 0, "kind": "protein", "ids": ["A", "B"]}],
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
                "plddt": 91.5,
                "chains": {"A": {"plddt": 92.0}, "B": {"plddt": 91.0}},
                "chain_pairs": [
                    {"aligned": "A", "scored": "B", "ipsae": 0.74},
                    {"aligned": "B", "scored": "A", "ipsae": 0.66},
                ],
                "ptm": 0.9,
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
        if request.method == "GET" and path in self.uploads:
            return httpx.Response(200, content=self.uploads[path])
        if request.method == "POST" and path in self.files:
            return httpx.Response(409, json={"error": "path_conflict", "body": "Choose another path and upload again."})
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


def _predict(
    tmp_path: Path, *, sequences: Sequence[str] = ("MKV",), out: StringIO | None = None, **kwargs: Any
) -> tuple[Any, str]:
    out = out or StringIO()
    request = PredictRequest(sequences=sequences, out=str(tmp_path), remote=True, api_url=API, **kwargs)
    return run_predict_command(request, console=Console(file=out, width=1000)), out.getvalue()


def _posted_request_ids(api: FakeJobsApi) -> list[str]:
    return [r.url.params["request"] for r in api.requests if r.method == "POST" and r.url.path == "/v1/jobs"]


def test_remote_predict_stores_api_documents_and_downloads_samples(monkeypatch, tmp_path: Path):
    running = _job("running", started_at="2026-12-09T10:00:05Z")
    trunk = [("progress", {"stage": "trunk", "completed": done, "total": 4}) for done in (0, 2.5, 4)]
    # The first stream ends early, the second breaks off: both are followed by a new stream.
    api = FakeJobsApi(
        [[("job", _job("queued")), ("job", running), *trunk], httpx.ReadTimeout("idle"), [("job", SUCCEEDED)]]
    )
    _use(monkeypatch, api)
    sleeps: list[float] = []
    monkeypatch.setattr(remote.time, "sleep", sleeps.append)

    job, output = _predict(tmp_path, name="r-01kc0000000000000000000000")

    run_dir = tmp_path / "r-01kc0000000000000000000000"
    create, *streams = [r for r in api.requests if r.url.host == "mu.test"]
    assert re.fullmatch(r"r-[0-9a-z]{26}", create.url.params["request"])
    assert json.loads(create.content) == yaml.safe_load((run_dir / "run.yaml").read_text())
    assert [r.headers["Accept"] for r in streams] == ["text/event-stream"] * 3
    # A second wait before following an ended stream again, and longer after one that broke off.
    assert sleeps == [1.0, 2.0]
    assert all(r.headers["Authorization"] == "Bearer mu_at_test" for r in api.requests)
    for line in ("[job] queued", "[job] running", "[trunk] running (4 passes)...", "[trunk] done", "[job] succeeded"):
        assert line in output
    assert "[download] 2/2 ·  62 B" in output
    # Fields the CLI does not know are kept.
    assert yaml.safe_load((run_dir / "result.yaml").read_text()) == SUCCEEDED
    assert (run_dir / "a0001.bcif").read_bytes() == b"contents of /files/f-1/download"
    assert (run_dir / "a0001_pae.npz").read_bytes() == b"contents of /files/f-2/download"
    assert not list(run_dir.glob("*.part"))
    assert job.status == "succeeded"
    assert job.resolved_chains[0].ids == ["A", "B"]
    sample = job.result.samples[0]
    assert sample.plddt == 91.5
    assert sample.chains["A"].plddt == 92.0
    assert [(p.aligned, p.scored, p.ipsae) for p in sample.chain_pairs] == [("A", "B", 0.74), ("B", "A", 0.66)]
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


def test_ctrl_c_while_the_job_is_created_cancels_the_job_the_create_made(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([])

    def handler(request: httpx.Request) -> httpx.Response:
        response = api(request)
        if request.method == "POST" and request.url.path == "/v1/jobs" and len(_posted_request_ids(api)) == 1:
            raise KeyboardInterrupt  # The job exists, but its create has not answered yet.
        return response

    _use(monkeypatch, handler)
    out = StringIO()

    with pytest.raises(KeyboardInterrupt):
        _predict(tmp_path, name="run", out=out)

    first, again = _posted_request_ids(api)
    assert first == again
    assert api.requests[-1].url.path == f"/v1/jobs/{JOB_ID}/cancel"
    assert yaml.safe_load((tmp_path / "run" / "result.yaml").read_text())["status"] == "canceled"
    assert f"Canceled job {JOB_ID}." in out.getvalue()


def test_a_rerun_picks_up_its_job_and_makes_a_new_one_after_a_failed_or_canceled_one(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)] for _ in range(5)])
    finished: dict[str, dict[str, Any]] = {}  # Jobs, by request ID, that failed or were canceled.

    def handler(request: httpx.Request) -> httpx.Response:
        is_create = request.method == "POST" and request.url.path == "/v1/jobs"
        if is_create and (job := finished.get(request.url.params["request"])):
            api.requests.append(request)
            return httpx.Response(202, json=job)
        return api(request)

    _use(monkeypatch, handler)

    _predict(tmp_path, name="run")
    _predict(tmp_path, name="run")
    first, again = _posted_request_ids(api)
    assert first == again

    finished[first] = _job("canceled")
    _predict(tmp_path, name="run")
    assert _posted_request_ids(api)[2:] == [first, second := _posted_request_ids(api)[3]]
    assert second != first

    # Other inputs, or another run folder, make another job.
    _predict(tmp_path, name="run", seed=7)
    _predict(tmp_path, name="other")
    assert len(set(_posted_request_ids(api))) == 4


def test_the_access_token_goes_to_the_api_and_its_file_hosts_only(monkeypatch, tmp_path: Path):
    elsewhere = "https://storage.example/files/f-2/download?signature=s"
    job = json.loads(json.dumps(SUCCEEDED))
    job["result"]["samples"][0]["confidence"]["url"] = elsewhere
    api = FakeJobsApi([[("job", job)]])
    _use(monkeypatch, api)

    _predict(tmp_path, name="run")

    sent = {str(r.url): r.headers.get("Authorization") for r in api.requests if r.url.path.startswith("/files/")}
    assert sent == {f"{FILES}/files/f-1/download": "Bearer mu_at_test", elsewhere: None}
    assert (tmp_path / "run" / "a0001_pae.npz").read_bytes() == b"contents of /files/f-2/download"


@pytest.mark.parametrize(
    ("url", "takes_token"),
    [
        (f"{API}/v1/jobs", True),
        (f"{FILES}/files/f-1/download", True),
        ("https://files.test/tree/a3m", True),
        ("http://org-1.files.test/files/f-1/download", False),
        ("https://org-1.files.test.example/files/f-1/download", False),
        ("https://org-1-files.test/files/f-1/download", False),
        ("https://test/files/f-1/download", False),
    ],
)
def test_file_hosts_are_those_under_files_of_the_api_domain(url: str, takes_token: bool):
    assert remote._takes_token(url, API) is takes_token


@pytest.mark.parametrize(
    "api_url", ["https://revanta.bio", "https://api.mu.revanta.bio", "http://localhost:8787", "http://127.0.0.1:8000"]
)
def test_msas_need_the_api_at_mu_of_its_domain(api_url: str):
    api = FakeJobsApi([])
    with pytest.raises(ValueError, match=r"--msa needs the API at mu\.<domain>"):
        remote.MsaFiles(httpx.Client(transport=httpx.MockTransport(api)), api_url)
    assert api.requests == []


def test_a_stream_without_events_is_retried_with_backoff_then_given_up(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[] for _ in range(remote.ATTEMPTS)])
    _use(monkeypatch, api)
    sleeps: list[float] = []
    monkeypatch.setattr(remote.time, "sleep", sleeps.append)

    with pytest.raises(RemoteJobError, match="ended without any event"):
        _predict(tmp_path, name="run")

    assert sleeps == [2.0, 4.0, 8.0, 10.0]


def test_an_error_while_following_the_job_leaves_its_address(monkeypatch, tmp_path: Path):
    api = FakeJobsApi(
        [[("job", _job("running"))], AuthError("POST https://mu.test/v1/auth/refresh failed with HTTP 503.")]
    )
    _use(monkeypatch, api)
    out = StringIO()

    with pytest.raises(AuthError, match="HTTP 503"):
        _predict(tmp_path, name="run", out=out)

    assert f"See job {JOB_ID} at {API}/fold/jobs/{JOB_ID}" in out.getvalue()
    assert not any(r.url.path.endswith("/cancel") for r in api.requests)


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


def _msa_paths(tmp_path: Path, seqs: Sequence[str]) -> tuple[dict[str, str], str]:
    """Each sequence's unpaired MSA path in the organization's files, and the paired search's ``.json`` path."""
    cache = msa_cache_paths(seqs, host_url=DEFAULT_HOST_URL, cache=tmp_path / "cache")
    unpaired = {seq: _cache_key(paths[0]) for seq, paths in cache.items()}
    paired = _cache_key(cache[seqs[0]][1])
    return {seq: f"/tree/mufold/msa/{key[:2]}/{key}.a3m" for seq, key in unpaired.items()}, (
        f"/tree/mufold/msa/{paired[:2]}/{paired}.json"
    )


def _key(path: str) -> str:
    return path.rsplit("/", 1)[1].removesuffix(".a3m")


def test_remote_msas_are_uploaded_under_their_msa_cache_keys(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])
    _use(monkeypatch, api)
    searches: list[bool] = []
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments(searches))

    _, output = _predict(tmp_path, sequences=("MKV", "MKV", "GGS"), name="run", msa=True)

    # The organization's files are named like the local MSA cache's: by chain, and by complex for the paired search,
    # whose MSAs are named by a JSON file uploaded after them.
    unpaired, pairs = _msa_paths(tmp_path, ["MKV", "GGS"])
    folder = pairs.removesuffix(".json")
    paired = {
        seq: next(p for p in api.uploads if p.startswith(f"{folder}/") and _key(p) == _key(unpaired[seq]))
        for seq in unpaired
    }
    assert len({path.rsplit("/", 1)[0] for path in paired.values()}) == 1
    assert json.loads(api.uploads.pop(pairs)) == {_key(unpaired[seq]): api.files[path] for seq, path in paired.items()}
    assert api.uploads == {
        path: f">{kind[0]}\n{seq}\n".encode()
        for kind, paths in (("unpaired", unpaired), ("paired", paired))
        for seq, path in paths.items()
    }
    assert {r.url.host for r in api.requests if r.url.path.startswith("/tree/")} == {"org-1.files.test"}
    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    msas = {seq: {"unpaired": api.files[unpaired[seq]], "paired": api.files[paired[seq]]} for seq in unpaired}
    assert [c["msa"] for c in components] == [msas["MKV"], msas["MKV"], msas["GGS"]]
    assert searches == [True]
    assert "[msa] 4 uploaded" in output


def test_msas_the_organization_has_are_neither_searched_nor_uploaded(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])
    unpaired, pairs = _msa_paths(tmp_path, ["MKV", "GGS"])
    api.files |= {path: f"f-{seq}" for seq, path in unpaired.items()}
    # Paired MSAs left by a search whose list was never uploaded are not used.
    api.files[f"{pairs.removesuffix('.json')}/stale/{_key(unpaired['MKV'])}.a3m"] = "f-stale"
    api.uploads[pairs] = json.dumps({_key(path): f"f-{seq}-paired" for seq, path in unpaired.items()}).encode()
    _use(monkeypatch, api)
    searches: list[bool] = []
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments(searches))

    _, output = _predict(tmp_path, sequences=("MKV", "GGS"), name="run", msa=True)

    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    assert [c["msa"] for c in components] == [
        {"unpaired": f"f-{seq}", "paired": f"f-{seq}-paired"} for seq in ("MKV", "GGS")
    ]
    assert searches == []
    assert list(api.uploads) == [pairs]
    assert "[msa] 4 found" in output


def test_a_paired_search_named_first_by_a_parallel_run_is_used_whole(monkeypatch, tmp_path: Path):
    api = FakeJobsApi([[("job", SUCCEEDED)]])
    unpaired, pairs = _msa_paths(tmp_path, ["MKV", "GGS"])
    theirs = {seq: f"f-{seq}-theirs" for seq in unpaired}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == pairs:
            # The other run's search was named while this run uploaded its own.
            api.files[pairs] = "f-their-list"
            api.uploads[pairs] = json.dumps({_key(unpaired[seq]): file_id for seq, file_id in theirs.items()}).encode()
        return api(request)

    _use(monkeypatch, handler)
    monkeypatch.setattr(predict_mod, "fetch_alignments", _fake_alignments([]))

    _predict(tmp_path, sequences=("MKV", "GGS"), name="run", msa=True)

    components = yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["assembly"]["components"]
    assert [c["msa"]["paired"] for c in components] == [theirs["MKV"], theirs["GGS"]]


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

    # 5 chains have 5 unpaired MSAs to look up; one more may already have been sent when the first failed.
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
