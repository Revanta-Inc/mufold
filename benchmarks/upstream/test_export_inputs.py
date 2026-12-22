"""Regression tests for upstream.export_inputs and upstream runners."""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pytest

_BENCH_ROOT = str(Path(__file__).resolve().parents[1])
if _BENCH_ROOT not in sys.path:
    sys.path.insert(0, _BENCH_ROOT)

from mufold_bench.accuracy.manifest import EntitySpec, Manifest, TargetSpec  # noqa: E402
from upstream import run_upstream  # noqa: E402
from upstream._common import SampleOutput, is_seed_complete, normalize_plddt, write_seed_outputs  # noqa: E402
from upstream.af3_json import build_af3_command, collect_af3_samples  # noqa: E402
from upstream.bioemu2 import _build_system_and_msa  # noqa: E402
from upstream.boltz2 import build_boltz_command, collect_boltz_samples  # noqa: E402
from upstream.export_inputs import ALL_MODELS, export_models, model_slug, tinyprot_msa_cache_stem  # noqa: E402
from upstream.simplefold2 import collect_simplefold2_samples, sample_seeds_for_seed  # noqa: E402


def _write(root: Path, rel: str, text: str) -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return rel


def _target(
    tid: str, pdb: str, cat: str, tier: str, smoke: bool, tokens: int, entities: tuple[EntitySpec, ...], truth: str
) -> TargetSpec:
    return TargetSpec(tid, pdb, "1", "2020-01-01", 1.7, cat, tier, smoke, tid, tokens, entities, truth)


def _synthetic_manifest(c: Path) -> Manifest:
    mu = _write(
        c, "msas/t_mono/A_unpaired.a3m", ">101\nACDEFGHIK\n>UniRef100_X1\nACDEFGHIR\n>UniRef100_X2\nACDEFGHIK\n"
    )
    hau = _write(c, "msas/t_het/A_unpaired.a3m", ">101\nMKTAYIAK\n>UniRef100_U1\nMKTAYIAR\n")
    hap = _write(
        c, "msas/t_het/A_paired.a3m",
        ">query\nMKTAYIAK\n>UniRef100_AAA_1/\t50\nMKTAFIAK\n>UniRef100_BBB_2/\t48\nMKTAYVAK\n",
    )
    hcu = _write(c, "msas/t_het/C_unpaired.a3m", ">102\nGVLSPADK\n>UniRef100_U2\nGVLSPADR\n")
    hcp = _write(
        c, "msas/t_het/C_paired.a3m",
        ">query\nGVLSPADK\n>UniRef100_CCC_1/\t52\nGVLNPADK\n>UniRef100_DDD_2/\t49\nGVLSPAEK\n",
    )
    lu = _write(c, "msas/t_lig/A_unpaired.a3m", ">101\nIVGGYT\n")
    nu = _write(c, "msas/t_na/A_unpaired.a3m", ">101\nSTKKKP\n")
    targets = (
        _target(
            "t_mono", "TMON", "monomer", "anchor", True, 9,
            (EntitySpec("protein", ("A",), ("A",), sequence="ACDEFGHIK", msa_unpaired=mu),),
            _write(c, "truth/t_mono.bcif", "stub"),
        ),
        _target(
            "t_het", "THET", "multimer", "anchor", True, 24,
            (
                EntitySpec("protein", ("A", "B"), ("A", "B"), sequence="MKTAYIAK", msa_unpaired=hau, msa_paired=hap),
                EntitySpec("protein", ("C",), ("C",), sequence="GVLSPADK", msa_unpaired=hcu, msa_paired=hcp),
            ),
            _write(c, "truth/t_het.bcif", "stub"),
        ),
        _target(
            "t_lig", "TLIG", "protein_ligand", "challenging", False, 20,
            (
                EntitySpec("protein", ("A",), ("A",), sequence="IVGGYT", msa_unpaired=lu),
                EntitySpec(
                    "ligand", ("B",), ("B",), ccd="BEN", smiles=r"[H]/N=C(\c1ccccc1)/N",
                    use_smiles=False, n_heavy_atoms=9,
                ),
                EntitySpec(
                    "ligand", ("C",), ("C",), ccd="A1J5E", smiles="c1ccccc1C(=O)N",
                    use_smiles=True, n_heavy_atoms=10,
                ),
                EntitySpec("ligand", ("D",), ("D",), ccd="ZN", smiles="[Zn+2]", use_smiles=False, n_heavy_atoms=1),
            ),
            _write(c, "truth/t_lig.bcif", "stub"),
        ),
        _target(
            "t_na", "TNAC", "protein_nucleic", "challenging", False, 18,
            (
                EntitySpec("protein", ("A",), ("A",), sequence="STKKKP", msa_unpaired=nu),
                EntitySpec("dna", ("B",), ("B",), sequence="AATACC"),
                EntitySpec("rna", ("C",), ("C",), sequence="CAAGGU"),
            ),
            _write(c, "truth/t_na.bcif", "stub"),
        ),
    )
    return Manifest(1, "https://example.invalid", "test", "v1", targets)


def test_export_all_models_native_schemas(tmp_path: Path) -> None:
    cache_dir, out_dir = tmp_path / "cache", tmp_path / "inputs"
    summary = export_models(
        _synthetic_manifest(cache_dir), cache_dir=cache_dir, out_dir=out_dir,
        models=ALL_MODELS, seeds=(42, 43), local_only=True,
    )
    assert set(summary["models"]) == set(ALL_MODELS)
    assert summary["models"]["bioemu2"]["exported"] == 2
    assert summary["models"]["bioemu2"]["skipped"] == 2
    for m in ALL_MODELS:
        if m != "bioemu2":
            assert summary["models"][m]["exported"] == 4
            assert summary["models"][m]["skipped"] == 0

    rows_a = list(csv.reader((out_dir / "boltz2/msas/t_het/A.csv").read_text().splitlines()))
    rows_c = list(csv.reader((out_dir / "boltz2/msas/t_het/C.csv").read_text().splitlines()))
    assert rows_a[:2] == [["key", "sequence"], ["0", "MKTAYIAK"]]
    assert [r[0] for r in rows_a[2:4]] == ["1", "2"]
    assert [r[0] for r in rows_c[2:4]] == ["1", "2"]
    assert rows_a[-1] == ["-1", "MKTAYIAR"]
    mono_rows = list(csv.reader((out_dir / "boltz2/msas/t_mono/A.csv").read_text().splitlines()))
    assert mono_rows == [["key", "sequence"], ["0", "ACDEFGHIK"], ["-1", "ACDEFGHIR"]]

    lig_yaml = (out_dir / "boltz2/yaml/t_lig.yaml").read_text()
    assert 'ccd: "BEN"' in lig_yaml
    assert 'smiles: "c1ccccc1C(=O)N"' in lig_yaml
    assert 'ccd: "ZN"' in lig_yaml

    for fam in ("protenix2", "opendde2", "mol1"):
        jobs = json.loads((out_dir / fam / "jobs/t_het/seed_42.json").read_text())
        assert jobs[0]["modelSeeds"] == [42]
        prot = jobs[0]["sequences"][0]["proteinChain"]
        assert prot["count"] == 2
        assert prot["unpairedMsaPath"].endswith("A_unpaired.a3m")
        assert prot["pairedMsaPath"].endswith("A_paired.a3m")
        seqs = json.loads((out_dir / fam / "jobs/t_lig/seed_43.json").read_text())[0]["sequences"]
        assert seqs[1:] == [
            {"ligand": {"ligand": "CCD_BEN", "count": 1}},
            {"ligand": {"ligand": "c1ccccc1C(=O)N", "count": 1}},
            {"ion": {"ion": "ZN", "count": 1}},
        ]
        na_seqs = json.loads((out_dir / fam / "jobs/t_na/seed_42.json").read_text())[0]["sequences"]
        assert na_seqs[1:] == [
            {"dnaSequence": {"sequence": "AATACC", "count": 1}},
            {"rnaSequence": {"sequence": "CAAGGU", "count": 1}},
        ]

    esm_a = (out_dir / "esmfold2/msas/t_het/A.a3m").read_text()
    esm_c = (out_dir / "esmfold2/msas/t_het/C.a3m").read_text()
    for text in (esm_a, esm_c):
        assert "key=1" in text
        assert "key=2" in text
    assert "UniRef100_U1" in esm_a
    assert "UniRef100_U1 key=" not in esm_a
    fast = json.loads((out_dir / "esmfold2_fast/targets.json").read_text())
    assert fast["use_msa"] is False
    assert "msa_unpaired" not in fast["targets"][0]["entities"][0]

    pschema = json.loads((out_dir / "promera/schemas/t_het.json").read_text())
    assert pschema["A"]["entity_id"] == pschema["B"]["entity_id"] == 1
    assert pschema["C"]["entity_id"] == 2
    gz_p = out_dir / "promera/tinyprot_cache/msa" / f"{tinyprot_msa_cache_stem('MKTAYIAK')}.a3m.gz"
    promera_a3m = gzip.decompress(gz_p.read_bytes()).decode().splitlines()
    assert promera_a3m == [
        ">query", "MKTAYIAK",
        ">UniRef100_AAA", "MKTAFIAK",
        ">UniRef100_BBB", "MKTAYVAK",
        ">UniRef100_U1", "MKTAYIAR",
    ]

    bio = json.loads((out_dir / "bioemu2/targets.json").read_text())
    assert [t["target_id"] for t in bio["targets"]] == ["t_mono", "t_het"]
    assert {t["target_id"] for t in bio["skipped_targets"]} == {"t_lig", "t_na"}

    sf2_lig = json.loads((out_dir / "simplefold2/queries/t_lig.json").read_text())["queries"]["t_lig"]["chains"]
    assert sf2_lig[0]["molecule_type"] == "protein"
    assert sf2_lig[0]["main_msa_file_paths"][0].endswith("A_unpaired.a3m")
    assert sf2_lig[1:] == [
        {"molecule_type": "ligand", "chain_ids": ["B"], "ccd_codes": ["BEN"]},
        {"molecule_type": "ligand", "chain_ids": ["C"], "smiles": "c1ccccc1C(=O)N"},
        {"molecule_type": "ligand", "chain_ids": ["D"], "ccd_codes": ["ZN"]},
    ]
    sf2_na = json.loads((out_dir / "simplefold2/queries/t_na.json").read_text())["queries"]["t_na"]["chains"]
    assert sf2_na[1:] == [
        {"molecule_type": "dna", "chain_ids": ["B"], "sequence": "AATACC"},
        {"molecule_type": "rna", "chain_ids": ["C"], "sequence": "CAAGGU"},
    ]


def test_seed_output_normalization_ranking_and_resume(tmp_path: Path) -> None:
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "preds"
    raw_dir.mkdir()
    cifs = [raw_dir / f"raw_{i}.cif" for i in range(3)]
    for i, p in enumerate(cifs):
        p.write_text(f"data_sample_{i}\n")

    assert not is_seed_complete(out_dir, "1ubq", 42, 3)
    conf_path = write_seed_outputs(
        out_dir, target_id="1ubq", model="boltz2", precision="fp32", seed=42, wall_s=12.3456,
        samples=[
            SampleOutput(cifs[0], 0, 0.71, 0.70, None, 82.5),
            SampleOutput(cifs[1], 1, 0.95, 0.94, None, 96.0),
            SampleOutput(cifs[2], 2, 0.83, 0.82, None, 0.88),
        ],
    )
    assert is_seed_complete(out_dir, "1ubq", 42, 3)
    assert not is_seed_complete(out_dir, "1ubq", 42, 2)
    conf = json.loads(conf_path.read_text())
    assert (conf["model"], conf["wall_s"]) == ("boltz2", 12.346)
    assert [s["source_index"] for s in conf["samples"]] == [1, 2, 0]
    assert [s["mean_plddt"] for s in conf["samples"]] == [0.96, 0.88, 0.825]
    assert (out_dir / "1ubq/seed_42/sample_0.cif").read_text() == "data_sample_1\n"
    assert normalize_plddt(91.2) == pytest.approx(0.912)
    assert normalize_plddt(0.912) == pytest.approx(0.912)


def test_upstream_collectors_and_dry_run_all_models(tmp_path: Path) -> None:
    bwork = tmp_path / "boltz_work"
    bp = bwork / "boltz_results_1ubq/predictions/1ubq"
    bp.mkdir(parents=True)
    (bp / "1ubq_model_0.cif").write_text("data_m0\n")
    (bp / "confidence_1ubq_model_0.json").write_text(
        json.dumps({"confidence_score": 0.91, "ptm": 0.9, "iptm": 0.0, "complex_plddt": 0.95})
    )
    bs = collect_boltz_samples(bwork, "1ubq")
    assert len(bs) == 1
    assert bs[0].ranking_score == pytest.approx(0.91)
    assert bs[0].mean_plddt == pytest.approx(0.95)
    fcmd = build_boltz_command(
        tmp_path / "1ubq.yaml", bwork, precision="fp32", seed=42, num_samples=5, recycling_steps=3, sampling_steps=200,
    )
    assert "-c" in fcmd
    assert "32-true" in fcmd[2]

    awork = tmp_path / "af3_work"
    ap = awork / "1ubq/seed_42/predictions"
    ap.mkdir(parents=True)
    (ap / "1ubq_seed_42_sample_0.cif").write_text("data_a0\n")
    (ap / "1ubq_seed_42_summary_confidence_sample_0.json").write_text(
        json.dumps({"ranking_score": 0.88, "ptm": 0.87, "iptm": 0.85, "plddt": 91.0})
    )
    assert collect_af3_samples(awork, "1ubq", 42)[0].ptm == pytest.approx(0.87)
    pcmd = build_af3_command(
        "protenix2", tmp_path / "batch.json", awork, precision="fp32",
        seeds=(42, 43), num_samples=5, cycles=10, steps=200, model_name="protenix-v2",
    )
    assert "--dtype" in pcmd
    assert "fp32" in pcmd
    assert "42,43" in pcmd

    cache_dir, inputs_dir = tmp_path / "cache", tmp_path / "inputs"
    export_models(_synthetic_manifest(cache_dir), cache_dir=cache_dir, out_dir=inputs_dir, seeds=(42,), local_only=True)
    assert run_upstream.main(["--list-models"]) == 0
    for model in ALL_MODELS:
        for prec in ("bf16", "fp32"):
            assert run_upstream.main([
                "--model", model, "--precision", prec, "--inputs-dir", str(inputs_dir),
                "--out-dir", str(tmp_path / "out" / f"{model_slug(model)}_{prec}"),
                "--seeds", "42", "--resume", "--dry-run",
            ]) == 0


def test_upstream_runners_batch_targets_into_minimal_subprocesses(tmp_path: Path, monkeypatch) -> None:
    cache_dir, inputs_dir = tmp_path / "cache", tmp_path / "inputs"
    export_models(
        _synthetic_manifest(cache_dir), cache_dir=cache_dir, out_dir=inputs_dir, seeds=(42, 43), local_only=True
    )

    def _run_model(model: str, out: Path) -> int:
        return run_upstream.main([
            "--model", model, "--inputs-dir", str(inputs_dir), "--out-dir", str(out),
            "--seeds", "42,43", "--num-samples", "1",
        ])

    # 1. AF3 family (protenix2): 4 targets x 2 seeds -> 1 single CLI invocation.
    af3_calls: list[list[str]] = []

    def fake_af3(cmd: list[str], *, check: bool, env: dict[str, str]) -> None:
        del check, env
        af3_calls.append(cmd)
        work = Path(cmd[cmd.index("--out_dir") + 1])
        seeds = [int(s) for s in cmd[cmd.index("--seeds") + 1].split(",")]
        for e in json.loads(Path(cmd[cmd.index("--input") + 1]).read_text()):
            for s in seeds:
                pdir = work / e["name"] / f"seed_{s}" / "predictions"
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{e['name']}_seed_{s}_sample_0.cif").write_text(f"data_{e['name']}_{s}\n")
                conf = {"ranking_score": 0.9, "ptm": 0.9, "plddt": 90.0}
                (pdir / f"{e['name']}_seed_{s}_summary_confidence_sample_0.json").write_text(json.dumps(conf))

    monkeypatch.setattr("upstream.af3_json.subprocess.run", fake_af3)
    af3_out = tmp_path / "out_protenix2"
    assert _run_model("protenix2", af3_out) == 0
    assert len(af3_calls) == 1
    assert (af3_out / "t_mono/seed_42/sample_0.cif").read_text() == "data_t_mono_42\n"
    assert (af3_out / "t_na/seed_43/sample_0.cif").read_text() == "data_t_na_43\n"

    # 2. Boltz-2: 4 targets x 2 seeds -> 2 CLI invocations (1 per seed).
    boltz_calls: list[list[str]] = []

    def fake_boltz(cmd: list[str], *, check: bool) -> None:
        del check
        boltz_calls.append(cmd)
        stage, work = Path(cmd[cmd.index("predict") + 1]), Path(cmd[cmd.index("--out_dir") + 1])
        seed = cmd[cmd.index("--seed") + 1]
        for yml in sorted(stage.glob("*.yaml")):
            pdir = work / f"boltz_results_{stage.name}/predictions/{yml.stem}"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{yml.stem}_model_0.cif").write_text(f"data_{yml.stem}_{seed}\n")
            conf = {"confidence_score": 0.85, "ptm": 0.85, "complex_plddt": 0.9}
            (pdir / f"confidence_{yml.stem}_model_0.json").write_text(json.dumps(conf))

    monkeypatch.setattr("upstream.boltz2.subprocess.run", fake_boltz)
    boltz_out = tmp_path / "out_boltz2"
    assert _run_model("boltz2", boltz_out) == 0
    assert len(boltz_calls) == 2
    assert (boltz_out / "t_het/seed_43/sample_0.cif").read_text() == "data_t_het_43\n"

    # 3. Promera: 4 targets x 2 seeds -> 2 CLI invocations (1 per seed).
    promera_calls: list[list[str]] = []

    def fake_promera(cmd: list[str], *, check: bool, env: dict[str, str]) -> None:
        del check, env
        promera_calls.append(cmd)
        kv = dict(a.split("=", 1) for a in cmd if "=" in a)
        for js in sorted(Path(kv["input"]).glob("*.json")):
            tdir = Path(kv["output"]) / js.stem
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{js.stem}_0.cif").write_text(f"data_{js.stem}_{kv['seed']}\n")
            (tdir / f"{js.stem}_0_conf.json").write_text(json.dumps({"ptm": 0.88, "plddt": 0.91}))

    monkeypatch.setattr("upstream.promera.subprocess.run", fake_promera)
    promera_out = tmp_path / "out_promera"
    assert _run_model("promera", promera_out) == 0
    assert len(promera_calls) == 2
    assert (promera_out / "t_lig/seed_42/sample_0.cif").read_text() == "data_t_lig_42\n"


def test_bioemu2_build_system_and_msa_passes_paired_a3m(tmp_path: Path) -> None:
    class _MSA:
        def __init__(self, unpaired_a3m: dict[str, str], paired_a3m: dict[str, str] | None = None) -> None:
            self.unpaired_a3m, self.paired_a3m = dict(unpaired_a3m), (dict(paired_a3m) if paired_a3m else None)

    class _Protein:
        def __init__(self, *, sequence: str, asym_ids: list[str]) -> None:
            self.sequence, self.asym_ids = sequence, list(asym_ids)

    class _System:
        def __init__(self, proteins: list[_Protein]) -> None:
            self.proteins = proteins

    class _FakeBioemu:
        MSA, Protein, System = _MSA, _Protein, _System

        def __init__(self) -> None:
            self.calls: list[Path | dict[str, Path]] = []

        def get_msa(self, system: _System, *, source: Path | dict[str, Path]) -> _MSA:
            self.calls.append(source)
            if isinstance(source, Path):
                return _MSA(dict.fromkeys([c for p in system.proteins for c in p.asym_ids], source.read_text()))
            return _MSA({cid: p.read_text() for cid, p in source.items()})

    f = {k: tmp_path / f"{k}.a3m" for k in ("au", "ap", "cu", "cp")}
    txt = {
        "au": ">q\nMKTAYIAK\n>u1\nMKTAYIAR\n", "ap": ">q\nMKTAYIAK\n>p1\nMKTAFIAK\n",
        "cu": ">q\nGVLSPADK\n>u2\nGVLSPADR\n", "cp": ">q\nGVLSPADK\n>p2\nGVLNPADK\n",
    }
    for k, v in txt.items():
        f[k].write_text(v)

    fake = _FakeBioemu()
    ent_a = {"kind": "protein", "chain_ids": ["A"], "sequence": "MKTAYIAK", "msa_unpaired": str(f["au"])}
    _, mono = _build_system_and_msa({"entities": [ent_a]}, fake)
    assert fake.calls == [f["au"]]
    assert mono.unpaired_a3m == {"A": txt["au"]}
    assert mono.paired_a3m is None

    fake = _FakeBioemu()
    ent_ab = {**ent_a, "chain_ids": ["A", "B"], "msa_paired": str(f["ap"])}
    ent_c = {
        "kind": "protein", "chain_ids": ["C"], "sequence": "GVLSPADK",
        "msa_unpaired": str(f["cu"]), "msa_paired": str(f["cp"]),
    }
    _, het = _build_system_and_msa({"entities": [ent_ab, ent_c]}, fake)
    assert len(fake.calls) == 2
    assert het.unpaired_a3m == {"A": txt["au"], "B": txt["au"], "C": txt["cu"]}
    assert het.paired_a3m == {"A": txt["ap"], "B": txt["ap"], "C": txt["cp"]}

    ent_c_unp = {k: v for k, v in ent_c.items() if k != "msa_paired"}
    with pytest.raises(ValueError, match="paired MSAs"):
        _build_system_and_msa({"entities": [{**ent_a, "msa_paired": str(f["ap"])}, ent_c_unp]}, _FakeBioemu())


def test_promera_merges_shared_sequence_paired_msas_and_skips_dummies(tmp_path: Path) -> None:
    cache_dir, out_dir = tmp_path / "cache", tmp_path / "inputs"
    seq = "MKTAYIAK"
    u = _write(
        cache_dir,
        "msas/shared/unp.a3m",
        f">101\n{seq}\n>UniRef100_U1\t99\nMKTAYIAR\n>UniRef100_DUP\nMKTAFIAK\n",
    )
    p1 = _write(
        cache_dir,
        "msas/t1/A_paired.a3m",
        f">query\n{seq}\n>UniRef100_DUMMY_1/\t0\n--------\n>UniRef100_B1Q236-2_32/\t50\nMKTAFIAK\n",
    )
    p2 = _write(
        cache_dir,
        "msas/t2/A_paired.a3m",
        f">query\n{seq}\n>UniRef100_B1Q236-2_1/\t50\nMKTAFIAK\n>UniRef100_EXTRA_2/\t48\nMKTAYVAK\n",
    )
    truth = _write(cache_dir, "truth/t.bcif", "stub")
    e1 = EntitySpec("protein", ("A",), ("A",), sequence=seq, msa_unpaired=u, msa_paired=p1)
    e2 = EntitySpec("protein", ("A",), ("A",), sequence=seq, msa_paired=p2)
    manifest = Manifest(
        1,
        "https://example.invalid",
        "test",
        "v1",
        (
            _target("t1", "T1", "multimer", "anchor", True, 8, (e1,), truth),
            _target("t2", "T2", "multimer", "anchor", True, 8, (e2,), truth),
        ),
    )
    export_models(manifest, cache_dir=cache_dir, out_dir=out_dir, models=("promera",), seeds=(42,), local_only=True)
    assert json.loads((out_dir / "promera/schemas/t2.json").read_text())["A"]["use_msa"] is True
    gz = out_dir / "promera/tinyprot_cache/msa" / f"{tinyprot_msa_cache_stem(seq)}.a3m.gz"
    assert gzip.decompress(gz.read_bytes()).decode().splitlines() == [
        ">query",
        seq,
        ">UniRef100_B1Q236-2",
        "MKTAFIAK",
        ">UniRef100_EXTRA",
        "MKTAYVAK",
        ">UniRef100_U1\t99",
        "MKTAYIAR",
    ]


def test_simplefold2_sample_collector(tmp_path: Path) -> None:
    s_seeds = sample_seeds_for_seed(42, 2)
    assert s_seeds == [4200, 4201]
    for idx, s in enumerate(s_seeds):
        sdir = tmp_path / "1ubq" / f"seed_{s}"
        sdir.mkdir(parents=True)
        (sdir / f"1ubq_seed_{s}_sample_0.cif").write_text(f"data_1ubq_{s}\n")
        conf = {"ranking_score": 0.8 + 0.1 * idx, "ptm": 0.85, "iptm": None, "avg_plddt": 91.2}
        (sdir / f"1ubq_seed_{s}_confidences.json").write_text(json.dumps(conf))

    samples = collect_simplefold2_samples(tmp_path, "1ubq", sample_seeds=s_seeds)
    assert [s.source_index for s in samples] == [0, 1]
    assert [s.ranking_score for s in samples] == pytest.approx([0.8, 0.9])
    assert samples[0].ptm == pytest.approx(0.85)
    assert samples[0].mean_plddt == pytest.approx(91.2)
