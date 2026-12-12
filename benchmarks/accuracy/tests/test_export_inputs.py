"""Regression tests for benchmarks/accuracy/export_inputs.py and upstream runners."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.accuracy.export_inputs import (
    ALL_MODELS,
    export_models,
    model_slug,
    tinyprot_msa_cache_stem,
)
from benchmarks.accuracy.manifest import EntitySpec, Manifest, TargetSpec
from benchmarks.accuracy.upstream import run_upstream
from benchmarks.accuracy.upstream._common import (
    SampleOutput,
    is_seed_complete,
    normalize_plddt,
    write_seed_outputs,
)
from benchmarks.accuracy.upstream.af3_json import build_af3_command, collect_af3_samples
from benchmarks.accuracy.upstream.bioemu2 import _build_system_and_msa
from benchmarks.accuracy.upstream.boltz2 import build_boltz_command, collect_boltz_samples


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_cached(cache_dir: Path, rel: str, text: str) -> tuple[str, str]:
    path = cache_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return rel, _sha256(path)


def _synthetic_manifest(cache_dir: Path) -> Manifest:
    """Create a 4-target manifest covering monomer, heteromer (paired+unpaired), ligand+ion+SMILES, and DNA/RNA."""
    # 1. Monomer
    m_truth, m_tsha = _write_cached(cache_dir, "truth/t_mono.bcif", "stub")
    m_u, m_usha = _write_cached(
        cache_dir,
        "msas/t_mono/A_unpaired.a3m",
        ">101\nACDEFGHIK\n>UniRef100_X1\nACDEFGHIR\n>UniRef100_X2\nACDEFGHIK\n",
    )
    t_mono = TargetSpec(
        target_id="t_mono",
        pdb_id="TMON",
        assembly_id="1",
        release_date="2020-01-01",
        resolution=1.5,
        category="monomer",
        tier="anchor",
        smoke=True,
        description="Synthetic monomer",
        num_tokens=9,
        entities=(
            EntitySpec(
                kind="protein",
                chain_ids=("A",),
                source_asym_ids=("A",),
                sequence="ACDEFGHIK",
                msa_unpaired=m_u,
            ),
        ),
        truth_path=m_truth,
        files_sha256={m_truth: m_tsha, m_u: m_usha},
    )

    # 2. Heteromer (homomeric A/B + chain C, paired + unpaired MSAs)
    h_truth, h_tsha = _write_cached(cache_dir, "truth/t_het.bcif", "stub")
    h_au, h_ausha = _write_cached(
        cache_dir,
        "msas/t_het/A_unpaired.a3m",
        ">101\nMKTAYIAK\n>UniRef100_U1\nMKTAYIAR\n",
    )
    h_ap, h_apsha = _write_cached(
        cache_dir,
        "msas/t_het/A_paired.a3m",
        ">query\nMKTAYIAK\n>UniRef100_AAA_1/\t50\nMKTAFIAK\n>UniRef100_BBB_2/\t48\nMKTAYVAK\n",
    )
    h_cu, h_cusha = _write_cached(
        cache_dir,
        "msas/t_het/C_unpaired.a3m",
        ">102\nGVLSPADK\n>UniRef100_U2\nGVLSPADR\n",
    )
    h_cp, h_cpsha = _write_cached(
        cache_dir,
        "msas/t_het/C_paired.a3m",
        ">query\nGVLSPADK\n>UniRef100_CCC_1/\t52\nGVLNPADK\n>UniRef100_DDD_2/\t49\nGVLSPAEK\n",
    )
    t_het = TargetSpec(
        target_id="t_het",
        pdb_id="THET",
        assembly_id="1",
        release_date="2020-01-01",
        resolution=1.8,
        category="multimer",
        tier="anchor",
        smoke=True,
        description="Synthetic heterotrimer",
        num_tokens=24,
        entities=(
            EntitySpec(
                kind="protein",
                chain_ids=("A", "B"),
                source_asym_ids=("A", "B"),
                sequence="MKTAYIAK",
                msa_unpaired=h_au,
                msa_paired=h_ap,
            ),
            EntitySpec(
                kind="protein",
                chain_ids=("C",),
                source_asym_ids=("C",),
                sequence="GVLSPADK",
                msa_unpaired=h_cu,
                msa_paired=h_cp,
            ),
        ),
        truth_path=h_truth,
        files_sha256={
            h_truth: h_tsha,
            h_au: h_ausha,
            h_ap: h_apsha,
            h_cu: h_cusha,
            h_cp: h_cpsha,
        },
    )

    # 3. Protein + CCD ligand + SMILES ligand + ion
    l_truth, l_tsha = _write_cached(cache_dir, "truth/t_lig.bcif", "stub")
    l_u, l_usha = _write_cached(cache_dir, "msas/t_lig/A_unpaired.a3m", ">101\nIVGGYT\n")
    t_lig = TargetSpec(
        target_id="t_lig",
        pdb_id="TLIG",
        assembly_id="1",
        release_date="2025-11-01",
        resolution=1.7,
        category="protein_ligand",
        tier="challenging",
        smoke=False,
        description="Synthetic protein-ligand-ion",
        num_tokens=20,
        entities=(
            EntitySpec(
                kind="protein",
                chain_ids=("A",),
                source_asym_ids=("A",),
                sequence="IVGGYT",
                msa_unpaired=l_u,
            ),
            EntitySpec(
                kind="ligand",
                chain_ids=("B",),
                source_asym_ids=("B",),
                ccd="BEN",
                smiles=r"[H]/N=C(\c1ccccc1)/N",
                use_smiles=False,
                n_heavy_atoms=9,
            ),
            EntitySpec(
                kind="ligand",
                chain_ids=("C",),
                source_asym_ids=("C",),
                ccd="A1J5E",
                smiles="c1ccccc1C(=O)N",
                use_smiles=True,
                n_heavy_atoms=10,
            ),
            EntitySpec(
                kind="ligand",
                chain_ids=("D",),
                source_asym_ids=("D",),
                ccd="ZN",
                smiles="[Zn+2]",
                use_smiles=False,
                n_heavy_atoms=1,
            ),
        ),
        truth_path=l_truth,
        files_sha256={l_truth: l_tsha, l_u: l_usha},
    )

    # 4. Protein + DNA + RNA
    n_truth, n_tsha = _write_cached(cache_dir, "truth/t_na.bcif", "stub")
    n_u, n_usha = _write_cached(cache_dir, "msas/t_na/A_unpaired.a3m", ">101\nSTKKKP\n")
    t_na = TargetSpec(
        target_id="t_na",
        pdb_id="TNAC",
        assembly_id="1",
        release_date="2025-07-01",
        resolution=1.9,
        category="protein_nucleic",
        tier="challenging",
        smoke=False,
        description="Synthetic protein-DNA-RNA",
        num_tokens=18,
        entities=(
            EntitySpec(
                kind="protein",
                chain_ids=("A",),
                source_asym_ids=("A",),
                sequence="STKKKP",
                msa_unpaired=n_u,
            ),
            EntitySpec(kind="dna", chain_ids=("B",), source_asym_ids=("B",), sequence="AATACC"),
            EntitySpec(kind="rna", chain_ids=("C",), source_asym_ids=("C",), sequence="CAAGGU"),
        ),
        truth_path=n_truth,
        files_sha256={n_truth: n_tsha, n_u: n_usha},
    )

    return Manifest(
        schema_version=1,
        bundle_url="https://example.invalid",
        r2_bucket="test",
        r2_prefix="v1",
        targets=(t_mono, t_het, t_lig, t_na),
    )


def test_export_all_models_native_schemas(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "inputs"
    manifest = _synthetic_manifest(cache_dir)
    seeds = (42, 43)

    summary = export_models(
        manifest,
        cache_dir=cache_dir,
        out_dir=out_dir,
        models=ALL_MODELS,
        seeds=seeds,
        local_only=True,
    )
    assert set(summary["models"]) == set(ALL_MODELS)
    assert summary["models"]["bioemu2"]["exported"] == 2
    assert summary["models"]["bioemu2"]["skipped"] == 2
    for model in ALL_MODELS:
        if model != "bioemu2":
            assert summary["models"][model]["exported"] == 4
            assert summary["models"][model]["skipped"] == 0

    # --- Boltz-2: YAML + paired/unpaired key,sequence CSV ---
    het_csv_a = out_dir / "boltz2" / "msas" / "t_het" / "A.csv"
    het_csv_c = out_dir / "boltz2" / "msas" / "t_het" / "C.csv"
    rows_a = list(csv.reader(het_csv_a.read_text(encoding="utf-8").splitlines()))
    rows_c = list(csv.reader(het_csv_c.read_text(encoding="utf-8").splitlines()))
    assert rows_a[0] == ["key", "sequence"]
    assert rows_a[1] == ["0", "MKTAYIAK"]
    assert [r[0] for r in rows_a[2:4]] == ["1", "2"]
    assert [r[0] for r in rows_c[2:4]] == ["1", "2"]
    assert rows_a[-1] == ["-1", "MKTAYIAR"]

    # Monomer deduplicates exact query repeat.
    mono_csv = out_dir / "boltz2" / "msas" / "t_mono" / "A.csv"
    mono_rows = list(csv.reader(mono_csv.read_text(encoding="utf-8").splitlines()))
    assert mono_rows == [["key", "sequence"], ["0", "ACDEFGHIK"], ["-1", "ACDEFGHIR"]]

    # Boltz-2 YAML parses cleanly (with PyYAML if installed) and preserves CCD vs SMILES.
    lig_yaml_text = (out_dir / "boltz2" / "yaml" / "t_lig.yaml").read_text(encoding="utf-8")
    assert 'ccd: "BEN"' in lig_yaml_text
    assert 'smiles: "c1ccccc1C(=O)N"' in lig_yaml_text
    assert 'ccd: "ZN"' in lig_yaml_text
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        pass
    else:
        parsed = yaml.safe_load(lig_yaml_text)
        assert parsed["version"] == 1
        assert len(parsed["sequences"]) == 4

    # --- AF3 / Protenix JSON families (protenix2, opendde2, mol1) ---
    for fam in ("protenix2", "opendde2", "mol1"):
        seed_job_path = out_dir / fam / "jobs" / "t_het" / "seed_42.json"
        jobs = json.loads(seed_job_path.read_text(encoding="utf-8"))
        assert len(jobs) == 1
        assert jobs[0]["modelSeeds"] == [42]
        prot_a = jobs[0]["sequences"][0]["proteinChain"]
        assert prot_a["count"] == 2
        assert prot_a["unpairedMsaPath"].endswith("A_unpaired.a3m")
        assert prot_a["pairedMsaPath"].endswith("A_paired.a3m")

        lig_jobs = json.loads((out_dir / fam / "jobs" / "t_lig" / "seed_43.json").read_text(encoding="utf-8"))
        seqs = lig_jobs[0]["sequences"]
        assert seqs[1] == {"ligand": {"ligand": "CCD_BEN", "count": 1}}
        assert seqs[2] == {"ligand": {"ligand": "c1ccccc1C(=O)N", "count": 1}}
        assert seqs[3] == {"ion": {"ion": "ZN", "count": 1}}

        na_jobs = json.loads((out_dir / fam / "jobs" / "t_na" / "seed_42.json").read_text(encoding="utf-8"))
        assert na_jobs[0]["sequences"][1] == {"dnaSequence": {"sequence": "AATACC", "count": 1}}
        assert na_jobs[0]["sequences"][2] == {"rnaSequence": {"sequence": "CAAGGU", "count": 1}}

    # --- ESMFold2 keyed A3M vs ESMFold2:fast ---
    esm_a3m_a = (out_dir / "esmfold2" / "msas" / "t_het" / "A.a3m").read_text(encoding="utf-8")
    esm_a3m_c = (out_dir / "esmfold2" / "msas" / "t_het" / "C.a3m").read_text(encoding="utf-8")
    assert "key=1" in esm_a3m_a
    assert "key=2" in esm_a3m_a
    assert "key=1" in esm_a3m_c
    assert "key=2" in esm_a3m_c
    assert "UniRef100_U1" in esm_a3m_a
    assert "UniRef100_U1 key=" not in esm_a3m_a

    fast_data = json.loads((out_dir / "esmfold2_fast" / "targets.json").read_text(encoding="utf-8"))
    assert fast_data["use_msa"] is False
    assert "msa_unpaired" not in fast_data["targets"][0]["entities"][0]

    # --- Promera tinyprot schema + SHA-256 gzipped MSA cache ---
    promera_schema = json.loads((out_dir / "promera" / "schemas" / "t_het.json").read_text(encoding="utf-8"))
    assert promera_schema["A"]["entity_id"] == promera_schema["B"]["entity_id"] == 1
    assert promera_schema["C"]["entity_id"] == 2
    stem_a = tinyprot_msa_cache_stem("MKTAYIAK")
    gz_path = out_dir / "promera" / "tinyprot_cache" / "msa" / f"{stem_a}.a3m.gz"
    assert gz_path.is_file()
    assert "MKTAYIAR" in gzip.decompress(gz_path.read_bytes()).decode("utf-8")

    # --- BioEmu2 protein-only filtering ---
    bioemu_data = json.loads((out_dir / "bioemu2" / "targets.json").read_text(encoding="utf-8"))
    assert [t["target_id"] for t in bioemu_data["targets"]] == ["t_mono", "t_het"]
    assert {t["target_id"] for t in bioemu_data["skipped_targets"]} == {"t_lig", "t_na"}


def test_seed_output_normalization_ranking_and_resume(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    out_dir = tmp_path / "preds"

    # Deliberately supply samples out of rank order + pLDDT on [0, 100] scale.
    cifs = []
    for i in range(3):
        p = raw_dir / f"raw_{i}.cif"
        p.write_text(f"data_sample_{i}\n", encoding="utf-8")
        cifs.append(p)

    assert not is_seed_complete(out_dir, "1ubq", 42, 3)
    conf_path = write_seed_outputs(
        out_dir,
        target_id="1ubq",
        model="boltz2",
        precision="fp32",
        seed=42,
        wall_s=12.3456,
        samples=[
            SampleOutput(cifs[0], 0, ranking_score=0.71, ptm=0.70, iptm=None, mean_plddt=82.5),
            SampleOutput(cifs[1], 1, ranking_score=0.95, ptm=0.94, iptm=None, mean_plddt=96.0),
            SampleOutput(cifs[2], 2, ranking_score=0.83, ptm=0.82, iptm=None, mean_plddt=0.88),
        ],
    )
    assert is_seed_complete(out_dir, "1ubq", 42, 3)

    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    assert conf["seed"] == 42
    assert conf["precision"] == "fp32"
    assert conf["wall_s"] == 12.346
    assert [s["source_index"] for s in conf["samples"]] == [1, 2, 0]
    assert [s["mean_plddt"] for s in conf["samples"]] == [0.96, 0.88, 0.825]
    assert (out_dir / "1ubq" / "seed_42" / "sample_0.cif").read_text(encoding="utf-8") == "data_sample_1\n"
    assert normalize_plddt(91.2) == pytest.approx(0.912)
    assert normalize_plddt(0.912) == pytest.approx(0.912)


def test_upstream_collectors_and_dry_run_all_models(tmp_path: Path) -> None:
    # Verify Boltz-2 collector + fp32 command builder.
    boltz_work = tmp_path / "boltz_work"
    pred_dir = boltz_work / "boltz_results_1ubq" / "predictions" / "1ubq"
    pred_dir.mkdir(parents=True)
    (pred_dir / "1ubq_model_0.cif").write_text("data_m0\n", encoding="utf-8")
    (pred_dir / "confidence_1ubq_model_0.json").write_text(
        json.dumps({"confidence_score": 0.91, "ptm": 0.9, "iptm": 0.0, "complex_plddt": 0.95}),
        encoding="utf-8",
    )
    b_samples = collect_boltz_samples(boltz_work, "1ubq")
    assert len(b_samples) == 1
    assert b_samples[0].ranking_score == pytest.approx(0.91)
    assert b_samples[0].mean_plddt == pytest.approx(0.95)
    fp32_cmd = build_boltz_command(
        tmp_path / "1ubq.yaml",
        boltz_work,
        precision="fp32",
        seed=42,
        num_samples=5,
        recycling_steps=3,
        sampling_steps=200,
    )
    assert "-c" in fp32_cmd
    assert "32-true" in fp32_cmd[2]

    # Verify AF3 collector + command builder.
    af3_work = tmp_path / "af3_work"
    af3_pred = af3_work / "1ubq" / "seed_42" / "predictions"
    af3_pred.mkdir(parents=True)
    (af3_pred / "1ubq_seed_42_sample_0.cif").write_text("data_a0\n", encoding="utf-8")
    (af3_pred / "1ubq_seed_42_summary_confidence_sample_0.json").write_text(
        json.dumps({"ranking_score": 0.88, "ptm": 0.87, "iptm": 0.85, "plddt": 91.0}),
        encoding="utf-8",
    )
    a_samples = collect_af3_samples(af3_work, "1ubq", 42)
    assert len(a_samples) == 1
    assert a_samples[0].ptm == pytest.approx(0.87)
    p_cmd = build_af3_command(
        "protenix2",
        tmp_path / "seed_42.json",
        af3_work,
        precision="fp32",
        seed=42,
        num_samples=5,
        cycles=10,
        steps=200,
        model_name="protenix-v2",
    )
    assert "--dtype" in p_cmd
    assert "fp32" in p_cmd

    # End-to-end dry-run through run_upstream for all 8 models in both bf16 and fp32.
    cache_dir = tmp_path / "cache"
    inputs_dir = tmp_path / "inputs"
    export_models(_synthetic_manifest(cache_dir), cache_dir=cache_dir, out_dir=inputs_dir, seeds=(42,), local_only=True)
    assert run_upstream.main(["--list-models"]) == 0
    for model in ALL_MODELS:
        for prec in ("bf16", "fp32"):
            rc = run_upstream.main(
                [
                    "--model",
                    model,
                    "--precision",
                    prec,
                    "--inputs-dir",
                    str(inputs_dir),
                    "--out-dir",
                    str(tmp_path / "out" / f"{model_slug(model)}_{prec}"),
                    "--seeds",
                    "42",
                    "--resume",
                    "--dry-run",
                ]
            )
            assert rc == 0


def test_bioemu2_build_system_and_msa_passes_paired_a3m(tmp_path: Path) -> None:
    """Heteromers with msa_paired must populate both unpaired_a3m and paired_a3m on bioemu.MSA."""

    class _FakeMSA:
        def __init__(self, unpaired_a3m: dict[str, str], paired_a3m: dict[str, str] | None = None) -> None:
            self.unpaired_a3m = dict(unpaired_a3m)
            self.paired_a3m = dict(paired_a3m) if paired_a3m is not None else None

    class _FakeProtein:
        def __init__(self, *, sequence: str, asym_ids: list[str]) -> None:
            self.sequence = sequence
            self.asym_ids = list(asym_ids)

    class _FakeSystem:
        def __init__(self, proteins: list[_FakeProtein]) -> None:
            self.proteins = proteins

    class _FakeBioemu:
        def __init__(self) -> None:
            self.get_msa_calls: list[Path | dict[str, Path]] = []

        MSA = _FakeMSA
        Protein = _FakeProtein
        System = _FakeSystem

        def get_msa(self, system: _FakeSystem, *, source: Path | dict[str, Path]) -> _FakeMSA:
            self.get_msa_calls.append(source)
            if isinstance(source, Path):
                text = source.read_text(encoding="utf-8")
                cids = [cid for p in system.proteins for cid in p.asym_ids]
                return _FakeMSA(dict.fromkeys(cids, text))
            return _FakeMSA({cid: p.read_text(encoding="utf-8") for cid, p in source.items()})

    a_unp = tmp_path / "A_unpaired.a3m"
    a_pair = tmp_path / "A_paired.a3m"
    c_unp = tmp_path / "C_unpaired.a3m"
    c_pair = tmp_path / "C_paired.a3m"
    a_unp.write_text(">q\nMKTAYIAK\n>u1\nMKTAYIAR\n", encoding="utf-8")
    a_pair.write_text(">query\nMKTAYIAK\n>p1\nMKTAFIAK\n", encoding="utf-8")
    c_unp.write_text(">q\nGVLSPADK\n>u2\nGVLSPADR\n", encoding="utf-8")
    c_pair.write_text(">query\nGVLSPADK\n>p2\nGVLNPADK\n", encoding="utf-8")

    # 1. Monomer (unpaired only): single Path passed to get_msa, paired_a3m stays None.
    fake = _FakeBioemu()
    _, mono_msa = _build_system_and_msa(
        {
            "entities": [
                {"kind": "protein", "chain_ids": ["A"], "sequence": "MKTAYIAK", "msa_unpaired": str(a_unp)},
            ]
        },
        fake,
    )
    assert fake.get_msa_calls == [a_unp]
    assert mono_msa.unpaired_a3m == {"A": a_unp.read_text(encoding="utf-8")}
    assert mono_msa.paired_a3m is None

    # 2. Heteromer (paired + unpaired): both unpaired_a3m and paired_a3m populated for all chains.
    fake = _FakeBioemu()
    _, het_msa = _build_system_and_msa(
        {
            "entities": [
                {
                    "kind": "protein",
                    "chain_ids": ["A", "B"],
                    "sequence": "MKTAYIAK",
                    "msa_unpaired": str(a_unp),
                    "msa_paired": str(a_pair),
                },
                {
                    "kind": "protein",
                    "chain_ids": ["C"],
                    "sequence": "GVLSPADK",
                    "msa_unpaired": str(c_unp),
                    "msa_paired": str(c_pair),
                },
            ]
        },
        fake,
    )
    assert len(fake.get_msa_calls) == 2
    assert het_msa.unpaired_a3m == {
        "A": a_unp.read_text(encoding="utf-8"),
        "B": a_unp.read_text(encoding="utf-8"),
        "C": c_unp.read_text(encoding="utf-8"),
    }
    assert het_msa.paired_a3m == {
        "A": a_pair.read_text(encoding="utf-8"),
        "B": a_pair.read_text(encoding="utf-8"),
        "C": c_pair.read_text(encoding="utf-8"),
    }

    # 3. Partial paired MSAs raise ValueError instead of silently dropping paired rows.
    fake = _FakeBioemu()
    with pytest.raises(ValueError, match="paired MSAs"):
        _build_system_and_msa(
            {
                "entities": [
                    {
                        "kind": "protein",
                        "chain_ids": ["A"],
                        "sequence": "MKTAYIAK",
                        "msa_unpaired": str(a_unp),
                        "msa_paired": str(a_pair),
                    },
                    {"kind": "protein", "chain_ids": ["C"], "sequence": "GVLSPADK", "msa_unpaired": str(c_unp)},
                ]
            },
            fake,
        )
