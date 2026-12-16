import importlib
import threading
from types import SimpleNamespace

import pytest
import tensorferry.jax as tfj
from tensorferry import Pending

from mufold.msa_server import ChainAlignments


class NetworkReachedError(Exception):
    pass


@pytest.fixture
def downloads(monkeypatch):
    release = threading.Event()
    state = SimpleNamespace(loads=[], searched=False, waited=[])

    class Download(Pending):
        def result(self, timeout=None):
            assert state.searched, "weights were awaited before the MSA server request"
            state.waited.append(self)
            release.set()
            return super().result(timeout=5)

    def load(shape, source, **kwargs):
        def work(_):
            assert release.wait(10), "test did not release the checkpoint download"
            return shape

        pending = Download(work, shape=shape)
        state.loads.append(pending)
        return pending

    def server(sequences, **kwargs):
        assert state.loads
        assert all(not p.done() for p in state.loads)
        assert not state.waited
        state.searched = True
        return [f">query\n{seq}\n" for seq in sequences]

    state.server = server
    monkeypatch.setattr(tfj, "load", load)
    yield state
    release.set()
    for pending in state.loads:
        Pending.result(pending, timeout=5)


@pytest.mark.parametrize("profile", ["deepmind", "colabfold"])
@pytest.mark.parametrize("name", ["model_1_ptm", "model_1_multimer_v3"])
def test_alphafold2_searches_while_loading(monkeypatch, downloads, profile, name):
    af = importlib.import_module("mufold.models.alphafold2.inference")
    cf = importlib.import_module("mufold.models.alphafold2.colabfold.model")
    server = importlib.import_module("mufold.msa_server")

    def alignments(sequences, **kwargs):
        return {
            seq: ChainAlignments(a3m, None) for seq, a3m in zip(sequences, downloads.server(sequences), strict=True)
        }

    def network(*args, **kwargs):
        assert downloads.waited == downloads.loads
        raise NetworkReachedError

    monkeypatch.setattr(af, "run_mmseqs2", downloads.server)
    monkeypatch.setattr(af, "fetch_alignments", alignments)
    monkeypatch.setattr(server, "run_mmseqs2", downloads.server)
    monkeypatch.setattr(af, "_run_monomer", network)
    monkeypatch.setattr(af, "_run_multimer", network)
    monkeypatch.setattr(cf, "run_network", network)
    model = af.load_model(name, profile=profile, recycling_steps=0)
    assert isinstance(model, Pending)
    sequences = ["ACDE", "FGHI"] if "multimer" in name else "ACDE"
    with pytest.raises(NetworkReachedError):
        af.predict(model, sequences, fetch_msas=True)


def test_opendde_searches_while_loading(monkeypatch, downloads):
    opendde = importlib.import_module("mufold.models.opendde.inference")
    msa_server = importlib.import_module("mufold.msa_server")

    def alignments(sequences, **kwargs):
        return {
            seq: ChainAlignments(a3m, None) for seq, a3m in zip(sequences, downloads.server(sequences), strict=True)
        }

    monkeypatch.setattr(msa_server, "fetch_alignments", alignments)
    model = opendde.load_model()
    from mufold import Assembly, Protein, fetch_msas

    job = Assembly((Protein("ACDE"),), name="test")
    found = fetch_msas(job)
    first = found.components[0]
    assert isinstance(first, Protein)
    assert first.unpaired_msa == ">query\nACDE\n"
    assert not model.done()
    assert not downloads.waited
