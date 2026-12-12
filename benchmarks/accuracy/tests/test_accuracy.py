"""Regression tests for benchmarks/accuracy manifest, scorer, and regression gates."""

from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path
from typing import Any

import biotite.structure as struc
import numpy as np
import pytest

from benchmarks.accuracy.manifest import DEFAULT_MANIFEST_PATH, build_job, load_manifest
from benchmarks.accuracy.report import evaluate_gates, render_comparison
from benchmarks.accuracy.score import score_structure


def _rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    u = axis / np.linalg.norm(axis)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _make_helix_chain(
    chain_id: str,
    entity_id: str,
    n_res: int,
    *,
    offset: np.ndarray,
    res_names: tuple[str, ...] | None = None,
) -> struc.AtomArray:
    """Create a physically spaced synthetic alpha-helix backbone (N, CA, C, O) with zero clashes."""
    names = res_names or tuple(["ALA", "LEU", "VAL", "ILE", "GLY", "SER"][i % 6] for i in range(n_res))
    atom_names = ("N", "CA", "C", "O")
    elements = ("N", "C", "C", "O")
    local_offsets = (
        np.array([-0.55, -0.55, -0.60]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.55, 0.50, 0.60]),
        np.array([0.95, 1.05, 0.40]),
    )
    n_atoms = n_res * 4
    arr = struc.AtomArray(n_atoms)
    coords = np.zeros((n_atoms, 3), dtype=np.float32)
    res_ids = np.zeros(n_atoms, dtype=np.int64)
    rnames = np.empty(n_atoms, dtype="U3")
    anames = np.empty(n_atoms, dtype="U4")
    elems = np.empty(n_atoms, dtype="U2")

    idx = 0
    for r in range(n_res):
        theta = r * (100.0 * math.pi / 180.0)
        ca = np.array([2.3 * math.cos(theta), 2.3 * math.sin(theta), 1.5 * r], dtype=np.float64) + offset
        for aname, el, loff in zip(atom_names, elements, local_offsets, strict=True):
            coords[idx] = (ca + loff).astype(np.float32)
            res_ids[idx] = r + 1
            rnames[idx] = names[r]
            anames[idx] = aname
            elems[idx] = el
            idx += 1

    arr.coord = coords
    arr.chain_id = np.full(n_atoms, chain_id, dtype="U4")
    arr.res_id = res_ids
    arr.ins_code = np.full(n_atoms, "", dtype="U1")
    arr.res_name = rnames
    arr.hetero = np.zeros(n_atoms, dtype=bool)
    arr.atom_name = anames
    arr.element = elems
    arr.set_annotation("entity_id", np.full(n_atoms, entity_id, dtype="U4"))
    arr.set_annotation("mol_type", np.full(n_atoms, "protein", dtype="U8"))
    arr.set_annotation("label_asym_id", np.full(n_atoms, chain_id, dtype="U4"))
    arr.set_annotation("label_seq_id", res_ids.copy())
    return arr


def _make_benzamidine_ligand(chain_id: str, entity_id: str, center: np.ndarray) -> struc.AtomArray:
    """Create a realistic 9-heavy-atom benzamidine (benzene ring + amidine) with exact C2/amidine symmetry."""
    # Benzene ring in XY plane (r = 1.39 A) with C1 at (+1.39, 0), plus amidine C7 at (+2.87, 0) and N1/N2.
    angles = [0.0, math.pi / 3, 2 * math.pi / 3, math.pi, 4 * math.pi / 3, 5 * math.pi / 3]
    pts = [[1.39 * math.cos(a), 1.39 * math.sin(a), 0.0] for a in angles]
    pts.append([2.87, 0.0, 0.0])  # C7
    pts.append([3.52, 1.15, 0.0])  # N1
    pts.append([3.52, -1.15, 0.0])  # N2
    coords = np.asarray(pts, dtype=np.float32) + center.astype(np.float32)
    anames = np.array(["C1", "C2", "C3", "C4", "C5", "C6", "C7", "N1", "N2"], dtype="U4")
    elems = np.array(["C", "C", "C", "C", "C", "C", "C", "N", "N"], dtype="U2")
    n = len(coords)
    arr = struc.AtomArray(n)
    arr.coord = coords
    arr.chain_id = np.full(n, chain_id, dtype="U4")
    arr.res_id = np.ones(n, dtype=np.int64)
    arr.ins_code = np.full(n, "", dtype="U1")
    arr.res_name = np.full(n, "BEN", dtype="U3")
    arr.hetero = np.ones(n, dtype=bool)
    arr.atom_name = anames
    arr.element = elems
    arr.set_annotation("entity_id", np.full(n, entity_id, dtype="U4"))
    arr.set_annotation("mol_type", np.full(n, "ligand", dtype="U8"))
    arr.set_annotation("label_asym_id", np.full(n, chain_id, dtype="U4"))
    arr.set_annotation("label_seq_id", np.ones(n, dtype=np.int64))
    return arr


def test_manifest_schema_and_job_construction(tmp_path: Path) -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    assert len(manifest.targets) == 24
    assert sum(t.tier == "anchor" for t in manifest.targets) == 14
    assert sum(t.tier == "challenging" for t in manifest.targets) == 10
    assert sum(t.smoke for t in manifest.targets) == 5
    assert all(t.tier == "anchor" for t in manifest.targets if t.smoke)
    assert len(manifest.select(suite="smoke")) == 5

    # Verify offline Job construction across all 24 targets (with dummy verified MSA files).
    for target in manifest.targets:
        assert 60 <= target.num_tokens <= 750
        assert target.resolution <= 2.5
        assert target.truth_path in target.files_sha256

        # Build job without MSA (esmfold2:fast mode) directly offline.
        job_no_msa = build_job(manifest, target, cache_dir=tmp_path, use_msa=False, local_only=True)
        assert job_no_msa.name == target.target_id
        assert len(job_no_msa.sequences) == len(target.entities)

        # Populate synthetic files matching target's paths (without checksum verification via a modified copy)
        # to verify MSA attachment wiring cleanly offline.
        patched_sha: dict[str, str] = {}
        for rel in target.files_sha256:
            f = tmp_path / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            content = b">query\nAAAA\n" if rel.endswith(".a3m") else b"dummy"
            f.write_bytes(content)
            patched_sha[rel] = hashlib.sha256(content).hexdigest()
        patched_target = type(target)(
            **{
                **{k: getattr(target, k) for k in target.__slots__ if k != "files_sha256"},
                "files_sha256": patched_sha,
            }
        )
        job_msa = build_job(manifest, patched_target, cache_dir=tmp_path, use_msa=True, local_only=True)
        for entry in job_msa.sequences:
            if entry.entity_type == "protein":
                assert entry.has_msa()


def test_self_score_swapped_homodimer_and_symmetric_ligand() -> None:
    # 1. Homodimer with chains A <-> B swapped AND rigidly rotated/translated.
    chain_a = _make_helix_chain("A", "1", 24, offset=np.array([0.0, 0.0, 0.0]))
    chain_b = _make_helix_chain("B", "1", 24, offset=np.array([6.5, 0.0, 0.0]))
    truth_dimer = struc.concatenate([chain_a, chain_b])
    assert isinstance(truth_dimer, struc.AtomArray)

    pred_a = chain_b.copy()
    pred_a.chain_id = np.full(len(pred_a), "A", dtype="U4")
    pred_a.set_annotation("label_asym_id", np.full(len(pred_a), "A", dtype="U4"))
    pred_b = chain_a.copy()
    pred_b.chain_id = np.full(len(pred_b), "B", dtype="U4")
    pred_b.set_annotation("label_asym_id", np.full(len(pred_b), "B", dtype="U4"))
    pred_dimer = struc.concatenate([pred_a, pred_b])
    assert isinstance(pred_dimer, struc.AtomArray)
    R = _rotation_matrix(np.array([1.0, 2.0, -1.0]), 1.15)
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

    # 2. Protein + benzamidine with 180-deg phenyl flip AND swapped amidine nitrogens -> 0.000 A RMSD.
    protein = _make_helix_chain("A", "1", 25, offset=np.array([0.0, 0.0, 0.0]))
    lig_true = _make_benzamidine_ligand("B", "2", center=np.array([6.0, 2.0, 15.0]))
    truth_pl = struc.concatenate([protein, lig_true])
    assert isinstance(truth_pl, struc.AtomArray)

    # Permute ring C2<->C6, C3<->C5 AND swap N1<->N2 (exact symmetry automorphism, shuffled atom order).
    sym_perm = [0, 5, 4, 3, 2, 1, 6, 8, 7]
    lig_pred = lig_true[sym_perm].copy()
    lig_pred.atom_name = lig_true.atom_name.copy()  # Deliberately swap atom names too!
    pred_pl = struc.concatenate([protein.copy(), lig_pred])
    assert isinstance(pred_pl, struc.AtomArray)
    pred_pl.coord = (pred_pl.coord @ R.T + np.array([-5.0, 12.0, 3.0])).astype(np.float32)

    pl_score = score_structure(truth_pl, pred_pl)
    assert pl_score.ligand_rmsd == pytest.approx(0.0, abs=1e-4)
    assert pl_score.lddt_pli == pytest.approx(1.0, abs=1e-5)
    assert pl_score.clash_count == 0


def test_monotonic_degradation_under_coordinate_noise() -> None:
    protein = _make_helix_chain("A", "1", 32, offset=np.array([0.0, 0.0, 0.0]))
    lig = _make_benzamidine_ligand("B", "2", center=np.array([6.5, 1.0, 20.0]))
    truth = struc.concatenate([protein, lig])
    assert isinstance(truth, struc.AtomArray)

    rng = np.random.default_rng(1234)
    unit_noise = rng.standard_normal(truth.coord.shape).astype(np.float32)

    scores = []
    for sigma in (0.0, 0.5, 2.0, 5.0):
        pred = truth.copy()
        pred.coord = truth.coord + sigma * unit_noise
        scores.append(score_structure(truth, pred))

    for earlier, later in itertools.pairwise(scores):
        assert earlier.lddt_ca > later.lddt_ca
        assert earlier.tm_score > later.tm_score
        assert earlier.ca_rmsd < later.ca_rmsd
        assert earlier.ligand_rmsd is not None
        assert later.ligand_rmsd is not None
        assert earlier.ligand_rmsd < later.ligand_rmsd


def _mock_record(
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
            "lddt_ca": lddt,
            "tm_score": tm,
            "dockq": dockq,
            "ligand_rmsd": ligand_rmsd,
            "ptm": ptm,
            "mean_plddt": lddt,
            "finite_coords": finite,
            "clash_count": clashes,
        },
        "best5": {"lddt_ca": lddt, "tm_score": tm},
    }
    if samples is not None:
        rec["samples"] = samples
    return rec


def test_regression_gates_pass_and_fail() -> None:
    baseline = [
        _mock_record("1ubq", tier="anchor", category="monomer", lddt=0.95, tm=0.96, ptm=0.94),
        _mock_record("4hhb", tier="anchor", category="multimer", lddt=0.92, tm=0.94, dockq=0.88, ptm=0.92),
        _mock_record("3ptb", tier="anchor", category="protein_ligand", lddt=0.94, tm=0.95, ligand_rmsd=0.8, ptm=0.93),
        _mock_record("9xto", tier="challenging", category="monomer", lddt=0.70, tm=0.72, ptm=0.70),
    ]
    # Small acceptable jitter -> PASS.
    good_cand = [
        _mock_record("1ubq", tier="anchor", category="monomer", lddt=0.948, tm=0.958, ptm=0.935),
        _mock_record("4hhb", tier="anchor", category="multimer", lddt=0.918, tm=0.938, dockq=0.87, ptm=0.915),
        _mock_record(
            "3ptb", tier="anchor", category="protein_ligand", lddt=0.938, tm=0.948, ligand_rmsd=1.1, ptm=0.925
        ),
        _mock_record("9xto", tier="challenging", category="monomer", lddt=0.69, tm=0.71, ptm=0.70),
    ]
    rep = render_comparison(baseline, good_cand)
    assert rep.passed
    assert "PASS" in rep.markdown
    assert len([g for g in rep.gates if g.tier == "Anchor"]) == 7

    # All-sample degradation hidden by unchanged top1 -> FAIL on All-sample TM-score.
    base_samples = [
        _mock_record(
            "1ubq",
            tier="anchor",
            category="monomer",
            lddt=0.95,
            tm=0.96,
            ptm=0.94,
            samples=[{"lddt_ca": 0.95, "tm_score": 0.96} for _ in range(5)],
        ),
    ]
    cand_bad_samples = [
        _mock_record(
            "1ubq",
            tier="anchor",
            category="monomer",
            lddt=0.95,
            tm=0.96,
            ptm=0.94,
            samples=[{"lddt_ca": 0.95, "tm_score": 0.96}] + [{"lddt_ca": 0.95, "tm_score": 0.90} for _ in range(4)],
        ),
    ]
    gates_all, _ = evaluate_gates(base_samples, cand_bad_samples)
    assert any(g.tier == "Anchor" and g.name == "All-sample TM-score" and not g.passed for g in gates_all)

    # Anchor ligand regression (> 2.0 A) -> FAIL.
    bad_lig = list(good_cand)
    bad_lig[2] = _mock_record(
        "3ptb", tier="anchor", category="protein_ligand", lddt=0.94, tm=0.95, ligand_rmsd=2.4, ptm=0.93
    )
    gates, _ = evaluate_gates(baseline, bad_lig)
    assert any(g.tier == "Anchor" and "Ligand" in g.name and not g.passed for g in gates)

    # Challenging false-confidence jump (+0.12 > +0.05) -> FAIL.
    bad_conf = list(good_cand)
    bad_conf[3] = _mock_record("9xto", tier="challenging", category="monomer", lddt=0.70, tm=0.72, ptm=0.84)
    gates_conf, _ = evaluate_gates(baseline, bad_conf)
    assert any(g.tier == "Challenging" and "Confidence" in g.name and not g.passed for g in gates_conf)

    # Non-finite coordinates -> FAIL.
    bad_nan = list(good_cand)
    bad_nan[0] = _mock_record("1ubq", tier="anchor", category="monomer", lddt=0.0, tm=0.0, finite=False)
    gates_nan, _ = evaluate_gates(baseline, bad_nan)
    assert any(g.tier == "Anchor" and "Finite" in g.name and not g.passed for g in gates_nan)


def test_per_target_shift_gate_catches_sign_cancellation_and_respects_tier_budgets() -> None:
    seeds = (42, 43, 44)

    # 1. Sign-canceling per-target all-sample shifts (+0.10 on t_up, -0.10 on t_dn):
    #    tier mean delta is 0.0 (All-sample TM-score passes), yet Per-target |d| MUST FAIL.
    base_cancel = [
        _mock_record(
            tid,
            tier="anchor",
            seed=s,
            lddt=0.90,
            tm=0.80,
            ptm=0.85,
            samples=[{"lddt_ca": 0.90, "tm_score": 0.80} for _ in range(5)],
        )
        for tid in ("t_up", "t_dn")
        for s in seeds
    ]
    cand_cancel = [
        _mock_record(
            "t_up",
            tier="anchor",
            seed=s,
            lddt=0.90,
            tm=0.80,
            ptm=0.85,
            samples=[{"lddt_ca": 0.90, "tm_score": 0.90} for _ in range(5)],
        )
        for s in seeds
    ] + [
        _mock_record(
            "t_dn",
            tier="anchor",
            seed=s,
            lddt=0.90,
            tm=0.80,
            ptm=0.85,
            samples=[{"lddt_ca": 0.90, "tm_score": 0.70} for _ in range(5)],
        )
        for s in seeds
    ]
    rep_cancel = render_comparison(base_cancel, cand_cancel)
    assert not rep_cancel.passed
    assert any(g.tier == "Anchor" and g.name == "All-sample TM-score" and g.passed for g in rep_cancel.gates)
    assert any(g.tier == "Anchor" and g.name == "Per-target |d|" and not g.passed for g in rep_cancel.gates)
    assert {s.target_id for s in rep_cancel.shifts} == {"t_up", "t_dn"}
    assert "| Tier | Target | Metric | Candidate | Baseline | Delta |" in rep_cancel.markdown

    # 2. Within fixed cutoffs (|d_tm|=0.04 <= 0.05, |d_dockq|=0.08 <= 0.10) -> PASS.
    base_ok = [_mock_record("t_ok", tier="anchor", category="multimer", lddt=0.90, tm=0.85, dockq=0.75, ptm=0.85)]
    cand_ok = [_mock_record("t_ok", tier="anchor", category="multimer", lddt=0.90, tm=0.89, dockq=0.83, ptm=0.85)]
    rep_ok = render_comparison(base_ok, cand_ok)
    assert rep_ok.passed
    assert rep_ok.shifts == ()

    # 3. Challenging budget allows <= 1 flagged target, fails at 2.
    base_ch = [
        _mock_record("c1", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.60, ptm=0.80),
        _mock_record("c2", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.60, ptm=0.80),
    ]
    cand_ch_one = [
        _mock_record("c1", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.75, ptm=0.80),
        _mock_record("c2", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.60, ptm=0.80),
    ]
    rep_ch_one = render_comparison(base_ch, cand_ch_one)
    assert any(g.tier == "Challenging" and g.name == "Per-target |d|" and g.passed for g in rep_ch_one.gates)
    assert {s.target_id for s in rep_ch_one.shifts} == {"c1"}

    cand_ch_two = [
        _mock_record("c1", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.75, ptm=0.80),
        _mock_record("c2", tier="challenging", category="multimer", lddt=0.80, tm=0.80, dockq=0.75, ptm=0.80),
    ]
    rep_ch_two = render_comparison(base_ch, cand_ch_two)
    assert any(g.tier == "Challenging" and g.name == "Per-target |d|" and not g.passed for g in rep_ch_two.gates)
    assert {s.target_id for s in rep_ch_two.shifts} == {"c1", "c2"}
