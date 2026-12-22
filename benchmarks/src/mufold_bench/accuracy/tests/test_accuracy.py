"""Regression tests for mufold_bench.accuracy manifest, scorer, and regression gates."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from mufold_bench import cli
from mufold_bench._store import ACCURACY_TABLE, upsert_parquet
from mufold_bench.accuracy import run
from mufold_bench.accuracy.manifest import DEFAULT_MANIFEST_PATH, build_job, load_manifest
from mufold_bench.accuracy.report import render_comparison
from mufold_bench.accuracy.score import _find_prediction_groups, accuracy_record_to_rows, score_structure


def _annotate_chain(
    coords: np.ndarray,
    *,
    chain_id: str,
    entity_id: str,
    mol_type: str,
    res_ids: np.ndarray,
    res_names: np.ndarray,
    atom_names: np.ndarray,
    elements: np.ndarray,
    hetero: bool,
) -> struc.AtomArray:
    n = len(coords)
    arr = struc.AtomArray(n)
    arr.coord = coords.astype(np.float32)
    arr.chain_id = np.full(n, chain_id, dtype="U4")
    arr.res_id = res_ids
    arr.ins_code = np.full(n, "", dtype="U1")
    arr.res_name = res_names
    arr.hetero = np.full(n, hetero, dtype=bool)
    arr.atom_name = atom_names
    arr.element = elements
    arr.set_annotation("entity_id", np.full(n, entity_id, dtype="U4"))
    arr.set_annotation("mol_type", np.full(n, mol_type, dtype="U8"))
    arr.set_annotation("label_asym_id", np.full(n, chain_id, dtype="U4"))
    arr.set_annotation("label_seq_id", res_ids.copy())
    return arr


def _make_helix_chain(chain_id: str, entity_id: str, n_res: int, *, offset: np.ndarray) -> struc.AtomArray:
    """Create a physically spaced synthetic alpha-helix backbone (N, CA, C, O) with zero clashes."""
    names = tuple(("ALA", "LEU", "VAL", "ILE", "GLY", "SER")[i % 6] for i in range(n_res))
    local = np.array([[-0.55, -0.55, -0.60], [0.0, 0.0, 0.0], [0.55, 0.50, 0.60], [0.95, 1.05, 0.40]])
    r = np.arange(n_res, dtype=np.float64)
    theta = r * (100.0 * math.pi / 180.0)
    ca = np.stack([2.3 * np.cos(theta), 2.3 * np.sin(theta), 1.5 * r], axis=-1) + offset
    coords = (ca[:, None, :] + local[None, :, :]).reshape(-1, 3)
    return _annotate_chain(
        coords,
        chain_id=chain_id,
        entity_id=entity_id,
        mol_type="protein",
        res_ids=np.repeat(np.arange(1, n_res + 1, dtype=np.int64), 4),
        res_names=np.repeat(np.array(names, dtype="U3"), 4),
        atom_names=np.tile(np.array(["N", "CA", "C", "O"], dtype="U4"), n_res),
        elements=np.tile(np.array(["N", "C", "C", "O"], dtype="U2"), n_res),
        hetero=False,
    )


def _make_benzamidine_ligand(chain_id: str, entity_id: str, center: np.ndarray) -> struc.AtomArray:
    """Create a 9-heavy-atom benzamidine (benzene ring + amidine) with exact C2/amidine symmetry."""
    pts = [[1.39 * math.cos(i * math.pi / 3), 1.39 * math.sin(i * math.pi / 3), 0.0] for i in range(6)] + [
        [2.87, 0.0, 0.0],
        [3.52, 1.15, 0.0],
        [3.52, -1.15, 0.0],
    ]
    return _annotate_chain(
        np.asarray(pts, dtype=np.float64) + center,
        chain_id=chain_id,
        entity_id=entity_id,
        mol_type="ligand",
        res_ids=np.ones(9, dtype=np.int64),
        res_names=np.full(9, "BEN", dtype="U3"),
        atom_names=np.array(["C1", "C2", "C3", "C4", "C5", "C6", "C7", "N1", "N2"], dtype="U4"),
        elements=np.array(["C", "C", "C", "C", "C", "C", "C", "N", "N"], dtype="U2"),
        hetero=True,
    )


def test_manifest_job_construction(tmp_path: Path) -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    for target in manifest.targets:
        job_no_msa = build_job(manifest, target, cache_dir=tmp_path, use_msa=False, local_only=True)
        assert len(job_no_msa.components) == len(target.entities)

        rels = [target.truth_path, *(p for e in target.entities for p in (e.msa_unpaired, e.msa_paired) if p)]
        for rel in rels:
            f = tmp_path / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b">query\nAAAA\n" if rel.endswith(".a3m") else b"dummy")
        job_msa = build_job(manifest, target, cache_dir=tmp_path, use_msa=True, local_only=True)
        assert all(entry.has_msa() for entry in job_msa.components if entry.entity_type == "protein")


def test_self_score_swapped_homodimer_and_symmetric_ligand() -> None:
    chain_a = _make_helix_chain("A", "1", 24, offset=np.array([0.0, 0.0, 0.0]))
    chain_b = _make_helix_chain("B", "1", 24, offset=np.array([6.5, 0.0, 0.0]))
    truth_dimer = struc.concatenate([chain_a, chain_b])
    assert isinstance(truth_dimer, struc.AtomArray)

    pred_a, pred_b = chain_b.copy(), chain_a.copy()
    for arr, cid in ((pred_a, "A"), (pred_b, "B")):
        arr.chain_id = np.full(len(arr), cid, dtype="U4")
        arr.set_annotation("label_asym_id", np.full(len(arr), cid, dtype="U4"))
    pred_dimer = struc.concatenate([pred_a, pred_b])
    assert isinstance(pred_dimer, struc.AtomArray)
    R = Rotation.from_rotvec([0.5, 0.9, -0.5]).as_matrix()
    pred_dimer.coord = (pred_dimer.coord @ R.T + np.array([17.0, -9.0, 4.5])).astype(np.float32)

    score = score_structure(truth_dimer, pred_dimer)
    assert score.finite_coords
    assert score.clash_count == 0
    assert score.lddt_ca == pytest.approx(1.0, abs=1e-5)
    assert score.tm_score == pytest.approx(1.0, abs=1e-5)
    assert score.ca_rmsd == pytest.approx(0.0, abs=1e-4)
    assert score.dockq == pytest.approx(1.0, abs=1e-5)
    assert score.i_lddt == pytest.approx(1.0, abs=1e-5)
    assert score.chain_map == {"A": "B", "B": "A"}

    protein = _make_helix_chain("A", "1", 25, offset=np.array([0.0, 0.0, 0.0]))
    lig_true = _make_benzamidine_ligand("B", "2", center=np.array([6.0, 2.0, 15.0]))
    truth_pl = struc.concatenate([protein, lig_true])
    assert isinstance(truth_pl, struc.AtomArray)

    lig_pred = lig_true[[0, 5, 4, 3, 2, 1, 6, 8, 7]].copy()
    lig_pred.atom_name = lig_true.atom_name.copy()
    pred_pl = struc.concatenate([protein.copy(), lig_pred])
    assert isinstance(pred_pl, struc.AtomArray)
    pred_pl.coord = (pred_pl.coord @ R.T + np.array([-5.0, 12.0, 3.0])).astype(np.float32)

    pl_score = score_structure(truth_pl, pred_pl)
    assert pl_score.ligand_rmsd == pytest.approx(0.0, abs=1e-4)
    assert pl_score.lddt_pli == pytest.approx(1.0, abs=1e-5)
    assert pl_score.clash_count == 0


def test_monotonic_degradation_under_coordinate_noise() -> None:
    truth = struc.concatenate([
        _make_helix_chain("A", "1", 32, offset=np.array([0.0, 0.0, 0.0])),
        _make_benzamidine_ligand("B", "2", center=np.array([6.5, 1.0, 20.0])),
    ])
    assert isinstance(truth, struc.AtomArray)
    noise = np.random.default_rng(1234).standard_normal(truth.coord.shape).astype(np.float32)

    scores = []
    for sigma in (0.0, 0.5, 2.0, 5.0):
        pred = truth.copy()
        pred.coord = truth.coord + sigma * noise
        scores.append(score_structure(truth, pred))

    for a, b in itertools.pairwise(scores):
        assert a.lddt_ca > b.lddt_ca
        assert a.tm_score > b.tm_score
        assert a.ca_rmsd < b.ca_rmsd
        assert a.ligand_rmsd is not None
        assert b.ligand_rmsd is not None
        assert a.ligand_rmsd < b.ligand_rmsd


def _mock_rec(
    target_id: str,
    *,
    tier: str = "anchor",
    category: str = "monomer",
    seed: int = 42,
    lddt: float = 0.92,
    tm: float = 0.95,
    dockq: float | None = None,
    ligand_rmsd: float | None = None,
    ptm: float = 0.93,
    finite: bool = True,
    clashes: int = 0,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "status": "ok",
        "target_id": target_id,
        "tier": tier,
        "category": category,
        "seed": seed,
        "top1": {
            "lddt_ca": lddt, "tm_score": tm, "dockq": dockq, "ligand_rmsd": ligand_rmsd,
            "ptm": ptm, "mean_plddt": lddt, "finite_coords": finite, "clash_count": clashes,
        },
        "best5": {"lddt_ca": lddt, "tm_score": tm},
    }
    if samples is not None:
        rec["samples"] = samples
    return rec


def _seed_recs(tid: str, seeds: tuple[int, ...], samples: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
    return [_mock_rec(tid, seed=s, samples=samples, **kw) for s in seeds]


def test_regression_gates_pass_and_fail() -> None:
    baseline = [
        _mock_rec("1ubq", lddt=0.95, tm=0.96, ptm=0.94),
        _mock_rec("4hhb", category="multimer", lddt=0.92, tm=0.94, dockq=0.88, ptm=0.92),
        _mock_rec("3ptb", category="protein_ligand", lddt=0.94, tm=0.95, ligand_rmsd=0.8, ptm=0.93),
        _mock_rec("9xto", tier="challenging", lddt=0.70, tm=0.72, ptm=0.70),
    ]
    good = [
        _mock_rec("1ubq", lddt=0.948, tm=0.958, ptm=0.935),
        _mock_rec("4hhb", category="multimer", lddt=0.918, tm=0.938, dockq=0.87, ptm=0.915),
        _mock_rec("3ptb", category="protein_ligand", lddt=0.938, tm=0.948, ligand_rmsd=1.1, ptm=0.925),
        _mock_rec("9xto", tier="challenging", lddt=0.69, tm=0.71, ptm=0.70),
    ]
    rep = render_comparison(baseline, good)
    assert rep.passed
    assert "PASS" in rep.markdown

    # All-sample degradation hidden by unchanged top1 -> FAIL on All-sample TM-score.
    base_s = [_mock_rec("1ubq", lddt=0.95, tm=0.96, ptm=0.94, samples=[{"lddt_ca": 0.95, "tm_score": 0.96}] * 5)]
    bad_s = [
        _mock_rec(
            "1ubq", lddt=0.95, tm=0.96, ptm=0.94,
            samples=[{"lddt_ca": 0.95, "tm_score": 0.96}] + [{"lddt_ca": 0.95, "tm_score": 0.90}] * 4,
        )
    ]
    gates_all = render_comparison(base_s, bad_s).gates
    assert any(g.tier == "Anchor" and g.name == "All-sample TM-score" and not g.passed for g in gates_all)

    bad_lig = [
        *good[:2],
        _mock_rec("3ptb", category="protein_ligand", lddt=0.94, tm=0.95, ligand_rmsd=2.4, ptm=0.93),
        good[3],
    ]
    gates_lig = render_comparison(baseline, bad_lig).gates
    assert any(g.tier == "Anchor" and "Ligand" in g.name and not g.passed for g in gates_lig)

    bad_conf = [*good[:3], _mock_rec("9xto", tier="challenging", lddt=0.70, tm=0.72, ptm=0.84)]
    gates_conf = render_comparison(baseline, bad_conf).gates
    assert any(g.tier == "Challenging" and "Confidence" in g.name and not g.passed for g in gates_conf)


def _write_scores(path: Path, n_targets: int, *, model: str = "boltz2", ca_rmsd: float = 0.5, samples: int = 1) -> str:
    sample = {
        "lddt_ca": 0.9, "tm_score": 0.95, "ca_rmsd": ca_rmsd, "clash_count": 0, "ptm": 0.9, "mean_plddt": 0.9,
    }
    rows = [
        row
        for t in load_manifest().targets[:n_targets]
        for row in accuracy_record_to_rows({
            "target_id": t.target_id, "tier": t.tier, "category": t.category, "num_tokens": t.num_tokens, "seed": 42,
            "model": model, "precision": "bf16", "device": "cpu", "hpf_backend": "", "samples": [sample] * samples,
        })
    ]
    upsert_parquet(path, rows, ACCURACY_TABLE)
    return str(path)


@pytest.mark.parametrize(
    ("n_targets", "ca_rmsd", "flags", "failed"),
    [
        (24, 0.5, [], ()),
        (1, 0.5, ["--targets", "1ubq"], ()),
        (1, 0.5, [], ("Candidate coverage",)),
        (0, 0.5, [], ("Candidate coverage",)),
        (24, math.inf, [], ("Finite",)),
    ],
)
def test_report_gates_on_missing_and_nonfinite_targets(tmp_path: Path, capsys, n_targets, ca_rmsd, flags, failed):
    base = _write_scores(tmp_path / "base.parquet", 24)
    cand = _write_scores(tmp_path / "cand.parquet", n_targets, ca_rmsd=ca_rmsd)
    rc = cli.main(["report", "accuracy", "--candidate", cand, "--baseline", base, "--model", "boltz2", *flags])
    assert rc == bool(failed)
    fail_lines = [line for line in capsys.readouterr().out.splitlines() if "FAIL" in line]
    assert all(any(name in line for line in fail_lines) for name in failed)


def test_report_rejects_several_models_in_one_file(tmp_path: Path):
    pq = _write_scores(tmp_path / "scores.parquet", 24)
    _write_scores(tmp_path / "scores.parquet", 24, model="opendde")
    with pytest.raises(ValueError, match=r"model \(boltz2, opendde\)"):
        cli.main(["report", "accuracy", "--candidate", pq, "--baseline", pq])


@pytest.mark.parametrize("num_samples", [2, 3])
def test_run_resume_repeats_targets_with_another_sample_count(tmp_path: Path, monkeypatch, num_samples: int):
    def load(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("model loaded")

    monkeypatch.setattr(run, "collect_runtime_info", lambda: {"device": "cpu", "hpf_backend": ""})
    monkeypatch.setattr(run, "start_load", load)
    out = _write_scores(tmp_path / "scores.parquet", 24, samples=2)
    argv = ["--models", "boltz2", "--precision", "bf16", "--resume", "--out", out, "--num-samples", str(num_samples)]
    if num_samples == 2:
        assert run.main(argv) == 0
    else:
        with pytest.raises(RuntimeError, match="model loaded"):
            run.main(argv)


def test_prediction_groups_follow_confidence_json(tmp_path: Path):
    sdir = tmp_path / "1ubq" / "seed_0"
    sdir.mkdir(parents=True)
    names = [f"sample_{i}.cif" for i in range(12)]
    for name in names:
        (sdir / name).touch()
    target = load_manifest().by_id("1ubq")
    with pytest.raises(ValueError, match="top-1 sample is unknown"):
        _find_prediction_groups(tmp_path, target)

    for meta, expected in (
        ({"ranking": list(range(12))}, names),
        ({"samples": [{"file": n} for n in names[:3]], "ranking": [2, 0, 1]}, names[:3]),
    ):
        (sdir / "confidence.json").write_text(json.dumps(meta))
        [group] = _find_prediction_groups(tmp_path, target)
        assert (group.seed, [p.name for p in group.files]) == (0, expected)


def test_per_target_shift_gate_catches_sign_cancellation_and_respects_tier_budgets() -> None:
    seeds = (42, 43, 44)
    kw = {"lddt": 0.90, "tm": 0.80, "ptm": 0.85}
    base_c = _seed_recs("t_up", seeds, [{"lddt_ca": 0.90, "tm_score": 0.80}] * 5, **kw) + _seed_recs(
        "t_dn", seeds, [{"lddt_ca": 0.90, "tm_score": 0.80}] * 5, **kw
    )
    cand_c = _seed_recs("t_up", seeds, [{"lddt_ca": 0.90, "tm_score": 0.90}] * 5, **kw) + _seed_recs(
        "t_dn", seeds, [{"lddt_ca": 0.90, "tm_score": 0.70}] * 5, **kw
    )
    rep_c = render_comparison(base_c, cand_c)
    assert not rep_c.passed
    assert any(g.tier == "Anchor" and g.name == "All-sample TM-score" and g.passed for g in rep_c.gates)
    assert any(g.tier == "Anchor" and g.name == "Per-target |d|" and not g.passed for g in rep_c.gates)
    assert {s.target_id for s in rep_c.shifts} == {"t_up", "t_dn"}
    assert "| Tier | Target | Metric | Candidate | Baseline | Delta |" in rep_c.markdown

    rep_ok = render_comparison(
        [_mock_rec("t_ok", category="multimer", lddt=0.90, tm=0.85, dockq=0.75, ptm=0.85)],
        [_mock_rec("t_ok", category="multimer", lddt=0.90, tm=0.89, dockq=0.83, ptm=0.85)],
    )
    assert rep_ok.passed
    assert rep_ok.shifts == ()

    base_ch = [
        _mock_rec("c1", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.60, ptm=0.80),
        _mock_rec("c2", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.60, ptm=0.80),
    ]
    c1_up = _mock_rec("c1", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.75, ptm=0.80)
    c2_up = _mock_rec("c2", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.75, ptm=0.80)
    rep1 = render_comparison(base_ch, [c1_up, base_ch[1]])
    assert any(g.tier == "Challenging" and g.name == "Per-target |d|" and g.passed for g in rep1.gates)
    assert {s.target_id for s in rep1.shifts} == {"c1"}
    rep2 = render_comparison(base_ch, [c1_up, c2_up])
    assert any(g.tier == "Challenging" and g.name == "Per-target |d|" and not g.passed for g in rep2.gates)
    assert {s.target_id for s in rep2.shifts} == {"c1", "c2"}


def test_bimodal_per_target_gate_allows_upper_site_and_catches_lower_collapse() -> None:
    seeds = (42, 43, 44, 45, 46)
    ab_kw = {"tier": "anchor", "category": "antibody_antigen", "lddt": 0.92, "ptm": 0.85}

    def ab_samples(tms: tuple[float, ...] | list[float]) -> list[dict[str, float]]:
        return [{"lddt_ca": 0.92, "tm_score": v, "dockq": 0.35 if v < 0.8 else 0.90} for v in tms]

    base_bi = _seed_recs("1vfb", seeds, ab_samples((0.68, 0.68, 0.68, 0.98, 0.98)), tm=0.80, dockq=0.55, **ab_kw)
    cand_hi = _seed_recs("1vfb", seeds, ab_samples([0.98] * 5), tm=0.98, dockq=0.90, **{**ab_kw, "ptm": 0.95})
    cand_lo = _seed_recs("1vfb", seeds, ab_samples([0.68] * 5), tm=0.68, dockq=0.35, **ab_kw)
    cand_jit = _seed_recs("1vfb", seeds, ab_samples((0.68, 0.68, 0.68, 0.68, 0.98)), tm=0.74, dockq=0.46, **ab_kw)

    def shift_ok(rep: Any) -> bool:
        return next(g.passed for g in rep.gates if g.tier == "Anchor" and g.name == "Per-target |d|")

    # 1. Upper-site improvement -> PASS.
    rep_hi = render_comparison(base_bi, cand_hi)
    assert shift_ok(rep_hi)
    assert rep_hi.shifts == ()

    # 2. Collapse to lower site (loses upper mode) -> FAIL.
    rep_lo = render_comparison(base_bi, cand_lo)
    assert not shift_ok(rep_lo)
    assert {s.target_id for s in rep_lo.shifts} == {"1vfb"}

    # 3. 1-sample bimodal jitter (upper mode 0.98 intact, < 2.5 SE) -> PASS.
    rep_jit = render_comparison(base_bi, cand_jit)
    assert shift_ok(rep_jit)
    assert rep_jit.shifts == ()

    # 4. Tight unimodal baseline on sites=2 (2lzm) + noisy regressed candidate -> MUST FAIL.
    base_tight = _seed_recs("2lzm", seeds, [{"lddt_ca": 0.98, "tm_score": 0.98}] * 5, lddt=0.98, tm=0.98, ptm=0.95)
    cand_noisy = _seed_recs(
        "2lzm", seeds, [{"lddt_ca": 0.98, "tm_score": v} for v in (0.76, 0.80, 0.91, 0.96, 0.97)],
        lddt=0.98, tm=0.88, ptm=0.95,
    )
    rep_noisy = render_comparison(base_tight, cand_noisy)
    assert not shift_ok(rep_noisy)
    assert {s.target_id for s in rep_noisy.shifts} == {"2lzm"}

    # 5. Tight lower-site baseline on sites=2 (1vfb) + tight upper-site candidate -> PASS.
    rep_escape = render_comparison(cand_lo, cand_hi)
    assert shift_ok(rep_escape)
    assert rep_escape.shifts == ()
