from collections.abc import Sequence
from dataclasses import replace
from importlib import import_module
from io import StringIO
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from rich.console import Console
from tensorferry import DownloadProgress, Pending

from mufold import atom_array as struc
from mufold import cif as pdbx
from mufold.api import MODELS, LoadedModel, prepare_prediction, resolve_model, run_predict
from mufold.cli import main
from mufold.cli.predict import (
    PredictRequest,
    make_run_dir,
    new_ulid,
    resolve_chains,
    resolve_run_dir,
    run_predict_command,
)
from mufold.cli.progress import RichProgress
from mufold.cli.schema import PredictionJob, PredictionJobInput, ProteinComponent
from mufold.msa_server import fetch_alignments, resolve_msa_cache
from mufold.nn.linear import Linear
from mufold.nn.recycling import recycle
from mufold.nn.scan import scan_blocks
from mufold.nn.stages import StageCache, staged_executables
from mufold.prediction import RankedPrediction, Sample, make_sample
from mufold.progress import ProgressObserver, emit_trunk_block, track_progress
from mufold.sampling import StepDraws, edm_schedule, integrate, karras_schedule
from mufold.sequences import ResolvedInput


class _Recorder(ProgressObserver):
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []

    def on_msa_complete(self, num_sequences: int | None = None, *, cached: bool = False, skipped: bool = False) -> None:
        self.events.append(("msa_complete", num_sequences, cached, skipped))

    def on_compile_start(self, stage_names: Sequence[str], *, cached: bool = False, lazy: bool = False) -> None:
        self.events.append(("compile_start", tuple(stage_names), cached, lazy))

    def on_compile_stage_done(self, index: int, name: str, seconds: float) -> None:
        self.events.append(("compile_stage_done", index, name))

    def on_compile_done(self, *, cached: bool = False) -> None:
        self.events.append(("compile_done", cached))

    def on_stage_start(self, stage: str, *, total: int | None = None, unit: str = "") -> None:
        self.events.append(("stage_start", stage, total, unit))

    def on_stage_step(self, stage: str, completed: int | float, total: int) -> None:
        self.events.append(("stage_step", stage, completed, total))

    def on_stage_done(self, stage: str) -> None:
        self.events.append(("stage_done", stage))


def test_model_registry_matches_port_catalogs():
    for spec in MODELS.values():
        assert resolve_model(spec.spec) is spec
        if spec.weight_name is not None:
            catalog_mod = import_module(f"mufold.models.{spec.family}.catalog")
            assert spec.weight_name in catalog_mod.CATALOG
    with pytest.raises(ValueError, match="unknown model"):
        resolve_model("nonexistent:v99")


def test_resolve_chains_and_run_dir(tmp_path: Path, capsys):
    assert resolve_chains([" aaa ", " ggg "]) == [
        ResolvedInput(kind="protein", sequence="AAA"),
        ResolvedInput(kind="protein", sequence="GGG"),
    ]
    assert resolve_chains(("AAA",)) == [ResolvedInput(kind="protein", sequence="AAA")]
    with pytest.raises(ValueError, match="unsupported amino-acid"):
        resolve_chains(["AAA123"])
    with pytest.raises(ValueError, match="non-empty"):
        resolve_chains([])
    with pytest.raises(ValueError, match="empty"):
        resolve_chains(["AAA", ""])
    assert main(["predict", "smile:c1cc[nH]c1", "-o", str(tmp_path)]) == 1
    assert "c1cc[nH]c1" in capsys.readouterr().err

    u1 = new_ulid(timestamp_ms=1_700_000_000_000, randomness=bytes(10))
    u2 = new_ulid(timestamp_ms=1_700_000_000_001, randomness=bytes(10))
    assert len(u1) == 26
    assert u1 == u1.lower()
    assert u1 < u2

    run_dir, run_name = resolve_run_dir(str(tmp_path), None)
    assert run_name.startswith("r-")
    assert len(run_name) == 28
    assert run_dir == tmp_path / run_name

    run_dir, run_name = resolve_run_dir(str(tmp_path), "my_run")
    assert run_name == "my_run"
    assert run_dir == tmp_path / "my_run"

    with pytest.raises(ValueError, match="--name"):
        resolve_run_dir(str(tmp_path), "nested/bad")


def test_an_output_folder_made_for_a_run_is_ignored_by_git(tmp_path: Path):
    make_run_dir(tmp_path / "out" / "nested" / "r-1")
    assert (tmp_path / "out" / "nested" / ".gitignore").read_text() == "*\n"
    assert not (tmp_path / "out" / ".gitignore").exists()

    (tmp_path / "out" / "nested" / ".gitignore").write_text("kept\n")
    make_run_dir(tmp_path / "out" / "nested" / "r-2")
    assert (tmp_path / "out" / "nested" / ".gitignore").read_text() == "kept\n"

    make_run_dir(tmp_path / "r-3")
    assert (tmp_path / "r-3").is_dir()
    assert not (tmp_path / ".gitignore").exists()


def test_msa_disk_cache_avoids_second_network_call(monkeypatch, tmp_path: Path):
    import mufold.msa_server as msa_server

    calls: list[tuple[tuple[str, ...], bool]] = []

    def fake_mmseqs(seqs, *, pairing=False, **kwargs):
        calls.append((tuple(seqs), pairing))
        return [f">query\n{s}\n>hit1\n{s}\n" for s in seqs]

    monkeypatch.setattr(msa_server, "run_mmseqs2", fake_mmseqs)

    rec1 = _Recorder()
    with track_progress(rec1):
        first = fetch_alignments(["ACDE", "FGHI"], cache=tmp_path)
    assert len(calls) == 2  # unpaired + paired
    assert ("msa_complete", 4, False, False) in rec1.events

    rec2 = _Recorder()
    with track_progress(rec2):
        second = fetch_alignments(["ACDE", "FGHI"], cache=tmp_path)
    assert len(calls) == 2  # served fully from disk cache
    assert first == second
    assert ("msa_complete", 4, True, False) in rec2.events

    monkeypatch.setenv("MUFOLD_MSA_CACHE", "0")
    assert resolve_msa_cache(None, default=True) is None
    monkeypatch.setenv("MUFOLD_MSA_CACHE", str(tmp_path))
    assert resolve_msa_cache(None, default=False) == tmp_path


@pytest.mark.parametrize("use_mlx", [False, True])
def test_progress_context_emits_compile_and_per_step_callbacks(monkeypatch, use_mlx: bool):
    from highpairformer import jax as hpf_jax

    if not use_mlx:
        monkeypatch.setenv("HIGHPAIRFORMER_MLX", "0")
    elif hpf_jax.active_backend() != "mlx":
        pytest.skip("requires Apple Silicon MLX backend")

    class Toy(eqx.Module):
        layers: list[Linear]

    model = Toy([Linear(3, 3, key=k) for k in jax.random.split(jax.random.key(0), 2)])
    cache = StageCache()
    x = jnp.ones((3,), jnp.float32)

    def bind(static, statics):
        def trunk(params, inp):
            m = eqx.combine(params, static)
            return recycle(
                lambda c, _: scan_blocks(
                    m.layers,
                    c,
                    lambda layer, y: layer(y),
                    on_step=lambda idx, y: emit_trunk_block(idx, len(m.layers), y),
                ),
                inp,
                3,
                stop_gradient=True,
            )

        def diffusion(params, inp):
            sched = edm_schedule(karras_schedule(4))
            draws = StepDraws(
                jnp.zeros((4, 3), jnp.float32),
                jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (4, 3, 3)),
                jnp.zeros((4, 3), jnp.float32),
            )
            (coords, _), _ = integrate(
                lambda noisy, _level: noisy,
                inp,
                sched,
                draws,
                augment=lambda c, s, _: (c, s),
            )
            return coords

        return trunk, diffusion

    def plan(params, arrays):
        (inp,) = arrays
        return (lambda outs: (params, inp), lambda outs: (params, outs[0]))

    # Compile once outside progress context, then inside: signatures stay isolated.
    staged_executables(cache, model, (x,), {}, bind=bind, options=(None, None), plan=plan)
    assert len(cache) == 1

    rec = _Recorder()
    with track_progress(rec):
        trunk_fn, diff_fn = staged_executables(cache, model, (x,), {}, bind=bind, options=(None, None), plan=plan)
        assert len(cache) == 2
        params = eqx.filter(model, eqx.is_array)
        out = trunk_fn(params, x)
        coords = diff_fn(params, out)
        jax.block_until_ready(coords)

    assert any(e[0] == "compile_start" and not e[2] and e[3] == use_mlx for e in rec.events)
    assert ("compile_done", False) in rec.events
    trunk_steps = [e[2] for e in rec.events if e[:2] == ("stage_step", "trunk")]
    diff_steps = [e[2] for e in rec.events if e[:2] == ("stage_step", "diffusion")]
    assert trunk_steps == [0.5, 1.0, 1, 1.5, 2.0, 2, 2.5, 3.0, 3]
    assert diff_steps == [1, 2, 3, 4]


def _dummy_prediction(n_samples: int = 1) -> RankedPrediction:
    atoms = struc.AtomArray(4)
    atoms.chain_id = np.array(["A", "A", "A", "A"])
    atoms.res_id = np.array([1, 1, 2, 2])
    atoms.res_name = np.array(["ALA", "ALA", "ALA", "ALA"])
    atoms.atom_name = np.array(["N", "CA", "N", "CA"])
    atoms.element = np.array(["N", "C", "N", "C"])
    atoms.coord = np.zeros((4, 3), np.float32)

    samples = [
        make_sample(
            index=i,
            atoms=atoms,
            coords=np.full((4, 3), float(i + 1), np.float32),
            atom_token=np.array([0, 0, 1, 1], np.int64),
            token_mol_type=np.array(["protein", "protein"], dtype=object),
            plddt_token=np.array([0.80 + i * 0.05, 0.82 + i * 0.05], np.float32),
            pae=np.full((2, 2), 2.5 - 0.5 * i, np.float32),
            ptm=0.75 + 0.05 * i,
            ranking_score=0.75 + 0.05 * i,
        )
        for i in range(n_samples)
    ]

    class _Pred(RankedPrediction):
        distogram_distribution = None
        confidence = None
        job = None

        @property
        def ranking(self) -> np.ndarray:
            return np.arange(n_samples - 1, -1, -1, dtype=np.int64)

        def samples(self) -> list[Sample]:
            return samples

    return _Pred()


def test_predict_command_writes_bcif_and_pae_npz(monkeypatch, tmp_path: Path):
    import mufold.cli.predict as predict_mod
    from mufold.progress import active_progress

    def fake_start_load(spec, *, weights=None, precision=None, cache=None):
        pending: Pending[object] = Pending(lambda _: object(), shape=object())
        return LoadedModel(spec=spec, pending=pending)

    msa_calls: list[int] = []

    def fake_fetch_msas(job, *, host_url, cache):
        msa_calls.append(len(job.components))
        obs = active_progress()
        if obs is not None:
            obs.on_msa_complete(num_sequences=12, cached=True)
        return replace(job, components=[replace(e, unpaired_msa=f">query\n{e.sequence}\n") for e in job.components])

    def fake_run_predict(loaded, prepared, **kwargs):
        obs = active_progress()
        if obs is not None:
            obs.on_compile_start(("trunk", "sample", "confidence"))
            obs.on_compile_stage_start(0, "trunk")
            obs.on_compile_stage_done(0, "trunk", 0.1)
            obs.on_compile_done()
            stages = (("trunk", 2, "passes"), ("diffusion", 3, "steps"), ("confidence", 1, "samples"))
            for stage, total, unit in stages:
                obs.on_stage_start(stage, total=total, unit=unit)
                obs.on_stage_step(stage, total, total)
                obs.on_stage_done(stage)
        return _dummy_prediction(n_samples=prepared.num_samples or 1)

    monkeypatch.setattr(predict_mod, "start_load", fake_start_load)
    monkeypatch.setattr(predict_mod, "fetch_msas", fake_fetch_msas)
    monkeypatch.setattr(predict_mod, "run_predict", fake_run_predict)

    # Single sample with default r-<ulid> folder (MSA disabled by default) and RichProgress.
    buf = StringIO()
    console = Console(file=buf, force_terminal=True, width=100)
    returned = run_predict_command(
        PredictRequest(sequences=("AAAAAAAA",), model="opendde2:co", out=str(tmp_path)),
        console=console,
    )
    assert msa_calls == []
    run_dir = tmp_path / returned.id
    assert run_dir.name.startswith("r-")
    assert len(run_dir.name) == 28
    bcif_path = run_dir / "a0001.bcif"
    pae_path = run_dir / "a0001_pae.npz"
    assert bcif_path.is_file()
    assert pae_path.is_file()
    assert (run_dir / "run.yaml").is_file()
    assert (run_dir / "result.yaml").is_file()

    run_doc = PredictionJobInput.model_validate(yaml.safe_load((run_dir / "run.yaml").read_text()))
    assert run_doc.kind == "prediction"
    assert run_doc.model == "opendde2:co"
    assert [c.sequence for c in run_doc.assembly.components] == ["AAAAAAAA"]
    assert run_doc.assembly.components[0].msa is None
    assert run_doc.options.seed == 0
    assert run_doc.options.num_samples == 1
    assert run_doc.output.structure_format == "bcif"
    assert run_doc.output.include_confidence_arrays is True

    result_doc = PredictionJob.model_validate(yaml.safe_load((run_dir / "result.yaml").read_text()))
    assert result_doc == returned
    assert result_doc.id == run_dir.name
    assert result_doc.status == "succeeded"
    assert result_doc.model == "opendde2:co"
    assert result_doc.completed_at is not None
    assert [(g.component_index, g.kind, g.ids) for g in result_doc.resolved_chains] == [(0, "protein", ["A"])]
    assert result_doc.result is not None
    [sample] = result_doc.result.samples
    assert sample.rank == 0
    assert sample.structure.url == bcif_path.name
    assert sample.confidence is not None
    assert sample.confidence.url == pae_path.name
    assert sample.ptm == pytest.approx(0.75)

    structure = pdbx.get_structure(pdbx.BinaryCIFFile.read(bcif_path), model=1)
    assert len(structure) == 4
    with np.load(pae_path, allow_pickle=False) as archive:
        assert archive["pae"].shape == (2, 2)
        np.testing.assert_allclose(archive["pae"], 2.5)
        assert archive["plddt_token"].shape == (2,)

    # Multi-chain, multi-sample ranked export via CLI main() with --msa and --name override.
    code = main(
        [
            "predict",
            "AA",
            "GG",
            "-m",
            "boltz2",
            "--msa",
            "--samples",
            "2",
            "-o",
            str(tmp_path),
            "--name",
            "multi",
            "-q",
        ]
    )
    assert code == 0
    assert msa_calls == [2]
    multi_dir = tmp_path / "multi"
    assert (multi_dir / "a0001.bcif").is_file()
    assert (multi_dir / "a0001_pae.npz").is_file()
    assert (multi_dir / "a0002.bcif").is_file()
    assert (multi_dir / "a0002_pae.npz").is_file()
    multi_run = PredictionJobInput.model_validate(yaml.safe_load((multi_dir / "run.yaml").read_text()))
    assert [c.sequence for c in multi_run.assembly.components] == ["AA", "GG"]
    assert multi_run.metadata is None
    # Fetched MSAs are stored in the run folder and referenced by URLs relative to it.
    msa_refs = [c.msa.unpaired if c.msa else None for c in multi_run.assembly.components]
    assert msa_refs == [f"msa/{i}_unpaired.a3m" for i in range(2)]
    assert (multi_dir / "msa" / "1_unpaired.a3m").read_text() == ">query\nGG\n"
    multi_result = PredictionJob.model_validate(yaml.safe_load((multi_dir / "result.yaml").read_text()))
    assert [(g.component_index, g.kind, g.ids) for g in multi_result.resolved_chains] == [
        (0, "protein", ["A"]),
        (1, "protein", ["B"]),
    ]

    # PDB + UniProt specs resolve into sequences and record provenance in run.yaml.
    with monkeypatch.context() as mp:
        mp.setattr(
            predict_mod,
            "resolve_chains",
            lambda specs: [
                ResolvedInput(kind="protein", sequence="MQIF", source="pdb:1UBQ:A:1-4"),
                ResolvedInput(kind="protein", sequence="MEE", source="uniprot:P04637-2:1-3"),
            ],
        )
        ref_code = main(
            ["predict", "pdb:1UBQ:A:1-4", "uniprot:P04637-2:1-3", "-o", str(tmp_path), "--name", "refs", "-q"]
        )
    assert ref_code == 0
    ref_run = PredictionJobInput.model_validate(yaml.safe_load((tmp_path / "refs" / "run.yaml").read_text()))
    assert [c.sequence for c in ref_run.assembly.components] == ["MQIF", "MEE"]
    assert ref_run.metadata == {"source.0": "pdb:1UBQ:A:1-4", "source.1": "uniprot:P04637-2:1-3"}
    assert multi_result.result is not None
    assert [s.structure.url for s in multi_result.result.samples] == [
        "a0001.bcif",
        "a0002.bcif",
    ]
    assert [s.rank for s in multi_result.result.samples] == [0, 1]
    # a0001 should be the higher-scoring sample index 1 (PAE 2.0).
    with np.load(multi_dir / "a0001_pae.npz", allow_pickle=False) as top:
        np.testing.assert_allclose(top["pae"], 2.0)

    # Warn on Apple Silicon when mlx is not installed (unless quiet).
    warn_buf = StringIO()
    warn_console = Console(file=warn_buf, force_terminal=False, width=120)
    monkeypatch.setattr(predict_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(predict_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(predict_mod.importlib.util, "find_spec", lambda name: None if name == "mlx" else object())
    run_predict_command(
        PredictRequest(sequences=("AA",), model="boltz2", out=str(tmp_path), name="no_mlx", no_progress=True),
        console=warn_console,
    )
    assert '"mufold[mlx]"' in warn_buf.getvalue()

    quiet_buf = StringIO()
    run_predict_command(
        PredictRequest(sequences=("AA",), model="boltz2", out=str(tmp_path), name="no_mlx_q", quiet=True),
        console=Console(file=quiet_buf, force_terminal=False, width=120),
    )
    assert quiet_buf.getvalue() == ""

    # Failed run persists status=failed in result.yaml.
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(predict_mod, "run_predict", boom)
    with pytest.raises(RuntimeError, match="boom"):
        run_predict_command(
            PredictRequest(sequences=("AA",), model="boltz2", out=str(tmp_path), name="failed_run", quiet=True),
            console=console,
        )
    failed_doc = PredictionJob.model_validate(yaml.safe_load((tmp_path / "failed_run" / "result.yaml").read_text()))
    assert failed_doc.status == "failed"
    assert failed_doc.error is not None
    assert failed_doc.error.code == "execution_error"
    assert "boom" in failed_doc.error.message

    # Passing --msa with a single-sequence-only model fails cleanly.
    with pytest.raises(ValueError, match="does not use MSA features"):
        run_predict_command(
            PredictRequest(sequences=("AA",), model="esmfold2:fast", msa=True, out=str(tmp_path), quiet=True),
            console=console,
        )

    with pytest.raises(ValidationError):
        ProteinComponent(sequence="AA", ids=["A", "A"])
    with pytest.raises(ValidationError):
        ProteinComponent(sequence="AA", ids=["A"], copies=2)


def test_rich_progress_renders_all_stages():
    buf = StringIO()
    console = Console(file=buf, force_terminal=True, width=100)
    pending: Pending[int] = Pending(lambda _: 42, shape=0)
    pending.result()
    with RichProgress(console, header="mufold predict · boltz2 · 8 residues") as rp:
        rp.track_weights((pending,), DownloadProgress())
        rp.on_msa_complete(num_sequences=10, cached=True)
        rp.on_compile_start(("trunk", "sample", "confidence"))
        rp.on_compile_stage_start(0, "trunk")
        rp.on_compile_stage_done(0, "trunk", 0.2)
        rp.on_compile_done()
        for stage in ("trunk", "diffusion", "confidence"):
            rp.on_stage_start(stage, total=2, unit="steps")
            rp.on_stage_step(stage, 1, 2)
            rp.on_stage_done(stage)
    rendered = buf.getvalue()
    for token in ("Weights", "MSA", "Compile", "Predict", "trunk", "diffusion", "confidence"):
        assert token in rendered


def test_predict_command_abort_cancels_pending_and_writes_canceled_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import mufold.cli.predict as predict_mod
    from mufold.progress import AbortController, Aborted, check_aborted

    class FakePending:
        done = False
        cancelled = False

        def cancel(self) -> None:
            self.cancelled = True

        def result(self) -> object:
            return object()

        def close(self) -> None:
            pass

    pending = FakePending()
    controller = AbortController()

    def fake_run_predict(loaded, job, **kwargs):
        controller.abort("user requested stop")
        check_aborted()
        return _dummy_prediction()

    monkeypatch.setattr(
        predict_mod,
        "start_load",
        lambda spec, *, weights=None, precision=None, cache=None: LoadedModel(spec=spec, pending=pending),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(predict_mod, "run_predict", fake_run_predict)

    buf = StringIO()
    with pytest.raises(Aborted) as exc_info:
        run_predict_command(
            PredictRequest(sequences=("AA",), model="boltz2", out=str(tmp_path), name="aborted_run", quiet=True),
            console=Console(file=buf, force_terminal=False, width=100),
            signal=controller.signal,
        )
    assert exc_info.value.reason == "user requested stop"
    assert pending.cancelled
    result_doc = PredictionJob.model_validate(yaml.safe_load((tmp_path / "aborted_run" / "result.yaml").read_text()))
    assert result_doc.status == "canceled"


@pytest.mark.parametrize("model_spec", ["esmfold2", "promera2"])
def test_run_predict_embeds_soft_inputs_for_plm_models(monkeypatch, model_spec: str):
    from types import SimpleNamespace

    import mufold.registry as registry

    calls: dict[str, Any] = {}
    prepared = prepare_prediction(
        {
            "model": model_spec,
            "assembly": {
                "components": [{"kind": "protein", "sequence": "A", "soft_sequence": {"probabilities": [{"A": 1.0}]}}]
            },
            "options": {"seed": 7, "recycling_steps": 0},
        }
    )

    def embed(lm, job, *, precision=None, soft_inputs=None):
        calls["embed"] = soft_inputs
        return "hidden"

    def predict(pending, job, **kwargs):
        calls["predict"] = kwargs
        return "prediction"

    monkeypatch.setattr(registry, "import_module", lambda name: SimpleNamespace(embed=embed, predict=predict))
    loaded = SimpleNamespace(spec=resolve_model(model_spec), aux_pendings=[object()], pending=object())
    assert run_predict(loaded, prepared) == "prediction"
    assert calls["embed"] is prepared.soft_inputs
    assert calls["predict"]["soft_inputs"] is prepared.soft_inputs
    assert calls["predict"]["lm_hidden_states"] == "hidden"
    assert calls["predict"]["key"] == 7
    assert calls["predict"]["recycling_steps"] == 0


def test_predict_dna_rna_and_ligands(tmp_path: Path, monkeypatch):
    import mufold.cli.predict as predict_mod
    from mufold.cli.schema import DnaComponent, LigandComponent, RnaComponent
    from mufold.job import DNA, RNA, Ligand, Protein

    seen: dict[str, Any] = {}

    def fake_start_load(spec, *, weights=None, precision=None, cache=None):
        return LoadedModel(spec=spec, pending=Pending(lambda _: object(), shape=object()))

    def fake_fetch_msas(job, **kw):
        seen["msa_types"] = [type(s) for s in job.components]
        return replace(
            job,
            components=[
                replace(e, unpaired_msa=f">query\n{e.sequence}\n") if isinstance(e, (Protein, RNA)) else e
                for e in job.components
            ],
        )

    def fake_run_predict(loaded, prepared, **kwargs):
        seen["job"] = prepared.job
        return _dummy_prediction(n_samples=1)

    monkeypatch.setattr(predict_mod, "start_load", fake_start_load)
    monkeypatch.setattr(predict_mod, "fetch_msas", fake_fetch_msas)
    monkeypatch.setattr(predict_mod, "run_predict", fake_run_predict)

    code = main(
        [
            "predict",
            "ACDE",
            "dna:atcg",
            "rna:aucg",
            "smiles:CC(=O)O",
            "ccd:atp,mg",
            "--msa",
            "-o",
            str(tmp_path),
            "--name",
            "mixed",
            "-q",
        ]
    )
    assert code == 0
    assert [type(s) for s in seen["job"].components] == [Protein, DNA, RNA, Ligand, Ligand]
    assert seen["job"].components[3].smiles == "CC(=O)O"
    assert seen["job"].components[4].ccd == ("ATP", "MG")

    run_doc = PredictionJobInput.model_validate(yaml.safe_load((tmp_path / "mixed" / "run.yaml").read_text()))
    assert [type(c) for c in run_doc.assembly.components] == [
        ProteinComponent,
        DnaComponent,
        RnaComponent,
        LigandComponent,
        LigandComponent,
    ]
    result_doc = PredictionJob.model_validate(yaml.safe_load((tmp_path / "mixed" / "result.yaml").read_text()))
    assert [(g.component_index, g.kind) for g in result_doc.resolved_chains] == [
        (0, "protein"),
        (1, "dna"),
        (2, "rna"),
        (3, "ligand"),
        (4, "ligand"),
    ]
