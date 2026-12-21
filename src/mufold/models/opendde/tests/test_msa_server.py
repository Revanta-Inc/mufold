import io
import tarfile

import httpx
import pytest

from mufold import msa_server
from mufold.models.opendde.data.msa import species_ids
from mufold.msa import parse_fasta
from mufold.msa_server import (
    MsaServerError,
    fetch_alignments,
    key_paired_rows,
    paired_row_key,
    run_mmseqs2,
)

A, B = "MKTAYIAKQR", "GSHMLEDPVR"


def _archive(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


class FakeServer:
    def __init__(self, statuses: tuple[str, ...] = ("PENDING", "RUNNING", "COMPLETE")) -> None:
        self.statuses = list(statuses)
        self.submissions: list[tuple[str, dict[str, str]]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST":
            form = dict(httpx.QueryParams(request.content.decode()))
            self.submissions.append((path, form))
            self.queries = parse_fasta(form["q"])
            return httpx.Response(200, json={"status": self.statuses[0], "id": "t1"})
        if path == "/ticket/t1":
            self.statuses.pop(0)
            return httpx.Response(200, json={"status": self.statuses[0], "id": "t1"})
        if path == "/result/download/t1":
            seqs, ids = self.queries
            pairing = self.submissions[-1][0] == "/ticket/pair"
            if pairing:
                blocks = [
                    f">{i}\n{s}\n>UniRef100_P{i}\t9\n{s.lower()[:2]}{s}\n>UniRef100_Q{i}\t9\n" + "-" * len(s) + "\n"
                    for i, s in zip(ids, seqs, strict=True)
                ]
                return httpx.Response(200, content=_archive({"pair.a3m": "\x00".join(blocks)}))
            uniref = "\x00".join(f">{i}\n{s}\n>UniRef100_U{i}\t1\n{s}\n" for i, s in zip(ids, seqs, strict=True))
            env = "\x00".join(f">{i}\n{s}\n>env_{i}\t1\n{s[::-1]}\n" for i, s in zip(ids, seqs, strict=True))
            return httpx.Response(
                200,
                content=_archive({"uniref.a3m": uniref, "bfd.mgnify30.metaeuk30.smag30.a3m": env, "pdb70.m8": ""}),
            )
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def no_sleep(_: float) -> None:
    pass


def test_results_come_back_per_input_in_order_with_repeats_searched_once():
    server = FakeServer()
    texts = run_mmseqs2([B, A, B], client=server.client(), sleep=no_sleep)

    assert server.submissions[0][0] == "/ticket/msa"
    assert server.submissions[0][1]["mode"] == "env"
    assert parse_fasta(server.submissions[0][1]["q"])[0] == [B, A]
    assert texts[0] == texts[2]
    seqs, headers = parse_fasta(texts[1])
    assert seqs == [A, A, A, A[::-1]]
    assert headers[1].startswith("UniRef100_U")
    assert headers[3].startswith("env_")


def test_rate_limit_is_resubmitted():
    server = FakeServer(statuses=("RATELIMIT", "COMPLETE"))
    original = server.handler
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["n"] += 1
            if calls["n"] == 2:
                server.statuses = ["COMPLETE"]
        return original(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    run_mmseqs2([A], client=client, sleep=no_sleep)
    assert calls["n"] == 2


@pytest.mark.parametrize("status", ["ERROR", "MAINTENANCE"])
def test_server_refusals_raise(status):
    server = FakeServer(statuses=(status,))
    with pytest.raises(MsaServerError):
        run_mmseqs2([A], client=server.client(), sleep=no_sleep)


def test_fetch_returns_keyed_alignments_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server = FakeServer()
    found = fetch_alignments([A, B, A], client=server.client(), sleep=no_sleep)
    endpoints = [path for path, _ in server.submissions]
    assert endpoints == ["/ticket/msa", "/ticket/pair"]
    assert server.submissions[1][1]["mode"] == "pairgreedy"
    assert set(found) == {A, B}

    for seq in (A, B):
        alignment = found[seq]
        assert alignment.unpaired is not None
        assert alignment.paired is not None
        assert parse_fasta(alignment.unpaired)[0][0] == seq
        seqs, headers = parse_fasta(alignment.paired)
        assert headers[0] == "query"
        assert [paired_row_key(h) for h in headers] == [-1, 1, 2]
        assert seqs[2] == "-" * len(seq)
    assert list(tmp_path.iterdir()) == []


def test_only_the_requested_sequences_are_searched_alone():
    server = FakeServer()
    found = fetch_alignments([A, B], unpaired=[B], client=server.client(), sleep=no_sleep)
    submitted = parse_fasta(server.submissions[0][1]["q"])[0]
    assert submitted == [B]
    assert found[A].unpaired is None
    assert found[A].paired is not None


def test_a_single_distinct_sequence_is_not_paired():
    server = FakeServer()
    found = fetch_alignments([A, A], client=server.client(), sleep=no_sleep)
    assert [path for path, _ in server.submissions] == ["/ticket/msa"]
    assert found[A].paired is None


def test_row_keys_use_protenixs_header_convention():
    keyed = key_paired_rows(">101\nAC\n>UniRef100_P1\t5\t0.1\nAC\n>env_hit 7\nA-\n")
    _, headers = parse_fasta(keyed)
    assert headers == ["query", "UniRef100_P1_1/\t5\t0.1", "UniRef100_env-hit_2/\t7"]
    assert species_ids(headers) == ["", "1", "2"]
    assert [paired_row_key(h) for h in headers] == [-1, 1, 2]
    assert species_ids(["UniRef100_P1\t5\t0.1"]) == [""]


def test_client_sends_a_user_agent():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["ua"] = request.headers.get("user-agent")
        return httpx.Response(200, json={"status": "ERROR"})

    with pytest.raises(MsaServerError):
        run_mmseqs2([A], client=httpx.Client(transport=httpx.MockTransport(handler)), sleep=no_sleep)
    assert seen["ua"] == msa_server.USER_AGENT


def test_fetch_alignments_caches_by_default_without_explicit_client(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("MUFOLD_MSA_CACHE", raising=False)
    calls = 0

    def fake_run(seqs, *, pairing=False, **kwargs):
        nonlocal calls
        calls += 1
        return [f">101\n{s}\n>h1\n{s}\n" for s in seqs]

    monkeypatch.setattr(msa_server, "run_mmseqs2", fake_run)
    assert fetch_alignments([A])[A].unpaired == fetch_alignments([A])[A].unpaired
    assert calls == 1

    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("MUFOLD_MSA_CACHE", str(env_cache))
    fetch_alignments([A], cache=False)
    assert calls == 2
    assert not env_cache.exists()

    monkeypatch.setenv("MUFOLD_MSA_CACHE", "0")
    fetch_alignments([A])
    assert calls == 3
