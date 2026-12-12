"""Curate and build the frozen structural accuracy benchmark bundle (local cache + R2 upload)."""

from __future__ import annotations

import argparse
import gzip
import io
import string
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import httpx
import numpy as np
from rdkit import Chem

from benchmarks.accuracy._r2 import (
    DEFAULT_BUCKET,
    DEFAULT_PREFIX,
    DEFAULT_PUBLIC_URL,
    R2Config,
    load_r2_config,
    r2_put_file,
    sha256_file,
)
from benchmarks.accuracy.manifest import (
    DEFAULT_MANIFEST_PATH,
    SCHEMA_VERSION,
    Category,
    EntityKind,
    EntitySpec,
    Manifest,
    TargetSpec,
    Tier,
    default_cache_dir,
    save_manifest,
)
from mufold.cif import write_bcif
from mufold.msa_server import fetch_alignments, resolve_msa_cache

RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
RCSB_CHEMCOMP_URL = "https://data.rcsb.org/rest/v1/core/chemcomp/{code}"

_POLY_KIND_MAP: dict[str, Literal["protein", "dna", "rna"]] = {
    "polypeptide(l)": "protein",
    "polypeptide(d)": "protein",
    "polydeoxyribonucleotide": "dna",
    "polyribonucleotide": "rna",
}


@dataclass(frozen=True, slots=True)
class TargetSeed:
    """Curated RCSB seed definition for one benchmark target."""

    target_id: str
    pdb_id: str
    category: Category
    tier: Tier
    smoke: bool
    description: str
    assembly_id: str = "1"
    keep_ligands: tuple[str, ...] = ()
    use_smiles_ligands: tuple[str, ...] = ()


CURATED_TARGETS: tuple[TargetSeed, ...] = (
    # --- Monomers (4 Anchor / 2 Challenging) ---
    TargetSeed("1ubq", "1UBQ", "monomer", "anchor", True, "Human ubiquitin (classic single-domain monomer)"),
    TargetSeed("2lzm", "2LZM", "monomer", "anchor", False, "Bacteriophage T4 lysozyme (alpha+beta monomer)"),
    TargetSeed("1ako", "1AKO", "monomer", "anchor", False, "E. coli exonuclease III (beta-sandwich enzyme)"),
    TargetSeed("1omp", "1OMP", "monomer", "anchor", False, "E. coli maltose-binding protein (two-domain hinge)"),
    TargetSeed("9xto", "9XTO", "monomer", "challenging", False, "De novo designed Trp-binding protein (orphan MSA)"),
    TargetSeed("9t71", "9T71", "monomer", "challenging", False, "AtDUC1 deubiquitinase domain (post-cutoff)"),
    # --- Protein-Protein Multimers (3 Anchor / 3 Challenging) ---
    TargetSeed("4hhb", "4HHB", "multimer", "anchor", True, "Human deoxyhemoglobin alpha2-beta2 heterotetramer"),
    TargetSeed("1brs", "1BRS", "multimer", "anchor", False, "Barnase-barstar heterodimer"),
    TargetSeed("1tim", "1TIM", "multimer", "anchor", False, "Chicken triosephosphate isomerase homodimer"),
    TargetSeed("32ro", "32RO", "multimer", "challenging", False, "VP30 C-terminal domain homodimer (post-cutoff)"),
    TargetSeed("35aw", "35AW", "multimer", "challenging", False, "THOR-1/SIF-1 heterodimer (post-cutoff)"),
    TargetSeed("11uz", "11UZ", "multimer", "challenging", False, "Tde/Tdi effector-immunity heterodimer (post-cutoff)"),
    # --- Antibody-Antigen (2 Anchor / 2 Challenging) ---
    TargetSeed("1vfb", "1VFB", "antibody_antigen", "anchor", True, "D1.3 Fv antibody + hen egg-white lysozyme"),
    TargetSeed("1dqj", "1DQJ", "antibody_antigen", "anchor", False, "HyHEL-63 Fab antibody + hen egg-white lysozyme"),
    TargetSeed("8vtd", "8VTD", "antibody_antigen", "challenging", False, "Vibostolimab Fab + TIGIT (post-cutoff)"),
    TargetSeed("9yio", "9YIO", "antibody_antigen", "challenging", False, "5B3 Fab + PvRipr EGF7-8 (post-cutoff)"),
    # --- Protein-Ligand / Ion (4 Anchor / 2 Challenging) ---
    TargetSeed(
        "3ptb",
        "3PTB",
        "protein_ligand",
        "anchor",
        True,
        "Bovine beta-trypsin + benzamidine + Ca2+",
        keep_ligands=("BEN", "CA"),
    ),
    TargetSeed(
        "1azm",
        "1AZM",
        "protein_ligand",
        "anchor",
        False,
        "Human carbonic anhydrase II + acetazolamide + Zn2+",
        keep_ligands=("AZM", "ZN"),
    ),
    TargetSeed(
        "1s3v",
        "1S3V",
        "protein_ligand",
        "anchor",
        False,
        "Human DHFR + tetrahydroquinazoline antifolate (TQD)",
        keep_ligands=("TQD",),
    ),
    TargetSeed(
        "2hyy",
        "2HYY",
        "protein_ligand",
        "anchor",
        False,
        "Human Abl kinase domain + imatinib (STI)",
        keep_ligands=("STI",),
    ),
    TargetSeed(
        "9xjt",
        "9XJT",
        "protein_ligand",
        "challenging",
        False,
        "Human WDR5 + tasisulam (P7M, post-cutoff)",
        keep_ligands=("P7M",),
    ),
    TargetSeed(
        "29xb",
        "29XB",
        "protein_ligand",
        "challenging",
        False,
        "Human METTL21A + HK474 inhibitor (A1J5E, post-cutoff)",
        keep_ligands=("A1J5E",),
        use_smiles_ligands=("A1J5E",),
    ),
    # --- Protein-Nucleic Acid (1 Anchor / 1 Challenging) ---
    TargetSeed("1lmb", "1LMB", "protein_nucleic", "anchor", True, "Lambda repressor dimer + 20bp operator dsDNA"),
    TargetSeed("9rvp", "9RVP", "protein_nucleic", "challenging", False, "TMEV 2A protein + 34nt RNA (post-cutoff)"),
)


def _chain_label_generator() -> list[str]:
    singles = list(string.ascii_uppercase)
    doubles = [f"{a}{b}" for a in string.ascii_uppercase for b in string.ascii_uppercase]
    return singles + doubles


def _download_raw_cif(pdb_id: str, cache_dir: Path, client: httpx.Client) -> str:
    raw_path = cache_dir / "raw" / f"{pdb_id.upper()}.cif.gz"
    if not raw_path.is_file():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        resp = client.get(RCSB_CIF_URL.format(pdb_id=pdb_id.upper()))
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)
    return gzip.decompress(raw_path.read_bytes()).decode("utf-8")


def _fetch_ligand_smiles(code: str, client: httpx.Client) -> str:
    resp = client.get(RCSB_CHEMCOMP_URL.format(code=code))
    resp.raise_for_status()
    payload = resp.json()
    descs = payload.get("pdbx_chem_comp_descriptor") or []
    for preferred in ("OpenEye OEToolkits", "CACTVS", "ACDLabs"):
        for item in descs:
            if item.get("type") == "SMILES_CANONICAL" and item.get("program") == preferred and item.get("descriptor"):
                return str(item["descriptor"])
    for item in descs:
        if "SMILES" in str(item.get("type", "")) and item.get("descriptor"):
            return str(item["descriptor"])
    raise ValueError(f"could not resolve SMILES for CCD code {code!r} from RCSB")


def _extract_release_and_resolution(block: pdbx.CIFBlock) -> tuple[str, float]:
    release_date = "unknown"
    if "pdbx_audit_revision_history" in block and "revision_date" in block["pdbx_audit_revision_history"]:
        dates = block["pdbx_audit_revision_history"]["revision_date"].as_array(str)
        if len(dates):
            release_date = str(dates[0])
    resolution = 0.0
    for cat, col in (("refine", "ls_d_res_high"), ("em_3d_reconstruction", "resolution")):
        if cat in block and col in block[cat]:
            raw = str(block[cat][col].as_array(str)[0])
            if raw not in (".", "?"):
                resolution = round(float(raw), 2)
                break
    return release_date, resolution


def _count_a3m_depth(a3m_text: str) -> int:
    return sum(1 for line in a3m_text.splitlines() if line.startswith(">"))


def _clean_atom_array(
    parts: list[struc.AtomArray],
    *,
    chain_ids: list[str],
    entity_ids: list[str],
    mol_types: list[EntityKind],
    label_seq_ids: list[np.ndarray],
) -> struc.AtomArray:
    """Assemble cleaned chains into a canonical AtomArray ready for ``mufold.cif.write_bcif``."""
    rebuilt: list[struc.AtomArray] = []
    for sub, cid, eid, mtype, lseq in zip(parts, chain_ids, entity_ids, mol_types, label_seq_ids, strict=True):
        n = len(sub)
        arr = struc.AtomArray(n)
        arr.coord = np.asarray(sub.coord, dtype=np.float32)
        arr.chain_id = np.full(n, cid, dtype=str)
        arr.res_id = lseq.astype(np.int64) if mtype != "ligand" else np.ones(n, dtype=np.int64)
        arr.ins_code = np.full(n, "", dtype=str)
        arr.res_name = np.asarray(sub.res_name, dtype=str)
        arr.hetero = np.full(n, mtype == "ligand", dtype=bool)
        arr.atom_name = np.asarray(sub.atom_name, dtype=str)
        arr.element = np.asarray(sub.element, dtype=str)
        arr.set_annotation("entity_id", np.full(n, eid, dtype=str))
        arr.set_annotation("mol_type", np.full(n, mtype, dtype=str))
        arr.set_annotation("label_asym_id", np.full(n, cid, dtype=str))
        arr.set_annotation("label_seq_id", arr.res_id.copy())
        arr.set_annotation("occupancy", np.ones(n, dtype=np.float64))
        if "b_factor" in sub.get_annotation_categories():
            arr.set_annotation("b_factor", np.asarray(sub.get_annotation("b_factor"), dtype=np.float64))
        else:
            arr.set_annotation("b_factor", np.zeros(n, dtype=np.float64))
        if "charge" in sub.get_annotation_categories():
            arr.set_annotation("charge", np.asarray(sub.get_annotation("charge"), dtype=np.int64))
        else:
            arr.set_annotation("charge", np.zeros(n, dtype=np.int64))
        rebuilt.append(arr)
    combined = struc.concatenate(rebuilt)
    assert isinstance(combined, struc.AtomArray)
    return combined


def prepare_target(
    seed: TargetSeed,
    cache_dir: Path,
    *,
    client: httpx.Client,
    skip_msa: bool = False,
    smiles_cache: dict[str, str] | None = None,
) -> TargetSpec:
    """Build cleaned ``truth/<id>.bcif`` and frozen MSAs for one curated target."""
    cif_text = _download_raw_cif(seed.pdb_id, cache_dir, client)
    cif = pdbx.CIFFile.read(io.StringIO(cif_text))
    block = cif.block
    release_date, resolution = _extract_release_and_resolution(block)

    poly_cat = block["entity_poly"]
    ep_seqs: dict[str, str] = {}
    ep_kinds: dict[str, Literal["protein", "dna", "rna"]] = {}
    for eid, ptype, seq in zip(
        poly_cat["entity_id"].as_array(str),
        poly_cat["type"].as_array(str),
        poly_cat["pdbx_seq_one_letter_code_can"].as_array(str),
        strict=True,
    ):
        kind = _POLY_KIND_MAP.get(str(ptype).strip().lower())
        if kind is not None:
            ep_seqs[str(eid)] = "".join(str(seq).split()).upper()
            ep_kinds[str(eid)] = kind

    asm = pdbx.get_assembly(
        cif,
        assembly_id=seed.assembly_id,
        model=1,
        altloc="occupancy",
        extra_fields=["label_entity_id", "label_asym_id", "label_seq_id", "b_factor", "charge"],
    )
    assert isinstance(asm, struc.AtomArray)
    # Strip hydrogens and waters.
    asm = asm[(asm.element != "H") & (asm.element != "D") & (asm.res_name != "HOH") & (asm.res_name != "DOD")]

    eids_arr = asm.get_annotation("label_entity_id").astype(str)
    lasyms_arr = asm.get_annotation("label_asym_id").astype(str)
    lseqs_arr = asm.get_annotation("label_seq_id").astype(str)

    # Group polymer chain instances by RCSB label_entity_id in order of appearance.
    poly_groups: dict[str, list[tuple[str, struc.AtomArray, np.ndarray]]] = {}
    seen_poly_asyms: set[str] = set()
    for start in struc.get_chain_starts(asm, extra_categories=["label_asym_id"]):
        eid = str(eids_arr[start])
        lasym = str(lasyms_arr[start])
        if eid not in ep_seqs or lasym in seen_poly_asyms:
            continue
        seen_poly_asyms.add(lasym)
        mask = (eids_arr == eid) & (lasyms_arr == lasym)
        sub = asm[mask]
        raw_lseqs = lseqs_arr[mask]
        valid = np.array([s.isdigit() for s in raw_lseqs], dtype=bool)
        if not valid.all():
            sub = sub[valid]
            raw_lseqs = raw_lseqs[valid]
        lseq_int = raw_lseqs.astype(np.int64)
        poly_groups.setdefault(eid, []).append((lasym, sub, lseq_int))

    # Group kept ligands by CCD code in seed.keep_ligands order.
    lig_groups: list[tuple[str, list[tuple[str, struc.AtomArray]]]] = []
    for code in seed.keep_ligands:
        lmask = (asm.res_name == code) & (~np.isin(eids_arr, list(ep_seqs)))
        lsub = asm[lmask]
        if len(lsub) == 0:
            raise ValueError(f"{seed.pdb_id}: requested ligand {code!r} not found in assembly {seed.assembly_id}")
        l_asyms = lsub.get_annotation("label_asym_id").astype(str)
        unique_asyms = list(dict.fromkeys(l_asyms.tolist()))
        instances = [(la, lsub[l_asyms == la]) for la in unique_asyms]
        lig_groups.append((code, instances))

    labels = iter(_chain_label_generator())
    parts: list[struc.AtomArray] = []
    part_cids: list[str] = []
    part_eids: list[str] = []
    part_mtypes: list[EntityKind] = []
    part_lseqs: list[np.ndarray] = []

    raw_entities: list[EntitySpec] = []
    entity_counter = 0
    total_tokens = 0

    for eid, instances in poly_groups.items():
        entity_counter += 1
        kind = ep_kinds[eid]
        seq = ep_seqs[eid]
        cids: list[str] = []
        src_asyms: list[str] = []
        for lasym, sub, lseq_int in instances:
            cid = next(labels)
            cids.append(cid)
            src_asyms.append(lasym)
            parts.append(sub)
            part_cids.append(cid)
            part_eids.append(str(entity_counter))
            part_mtypes.append(kind)
            part_lseqs.append(lseq_int)
        total_tokens += len(seq) * len(cids)
        raw_entities.append(
            EntitySpec(
                kind=kind,
                chain_ids=tuple(cids),
                source_asym_ids=tuple(src_asyms),
                sequence=seq,
            )
        )

    smi_map = smiles_cache if smiles_cache is not None else {}
    for code, instances in lig_groups:
        entity_counter += 1
        if code not in smi_map:
            smi_map[code] = _fetch_ligand_smiles(code, client)
        smi = smi_map[code]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"{seed.pdb_id}: RDKit could not parse SMILES {smi!r} for {code!r}")
        n_heavy = int(mol.GetNumHeavyAtoms())
        cids = []
        src_asyms = []
        for lasym, sub in instances:
            cid = next(labels)
            cids.append(cid)
            src_asyms.append(lasym)
            parts.append(sub)
            part_cids.append(cid)
            part_eids.append(str(entity_counter))
            part_mtypes.append("ligand")
            part_lseqs.append(np.ones(len(sub), dtype=np.int64))
        total_tokens += n_heavy * len(cids)
        raw_entities.append(
            EntitySpec(
                kind="ligand",
                chain_ids=tuple(cids),
                source_asym_ids=tuple(src_asyms),
                ccd=code,
                smiles=smi,
                use_smiles=code in seed.use_smiles_ligands,
                n_heavy_atoms=n_heavy,
            )
        )

    truth_atoms = _clean_atom_array(
        parts,
        chain_ids=part_cids,
        entity_ids=part_eids,
        mol_types=part_mtypes,
        label_seq_ids=part_lseqs,
    )
    truth_rel = f"truth/{seed.target_id}.bcif"
    truth_file = cache_dir / truth_rel
    truth_file.parent.mkdir(parents=True, exist_ok=True)
    write_bcif(truth_atoms, truth_file, name=seed.target_id)

    files_sha: dict[str, str] = {truth_rel: sha256_file(truth_file)}

    # Fetch and freeze MSAs for protein entities.
    final_entities: list[EntitySpec] = []
    protein_entities = [e for e in raw_entities if e.kind == "protein" and e.sequence is not None]
    alignments = {}
    if not skip_msa and protein_entities:
        distinct_seqs = list(dict.fromkeys(e.sequence for e in protein_entities if e.sequence is not None))
        msa_cache = resolve_msa_cache(None, default=True)
        alignments = fetch_alignments(
            distinct_seqs,
            pairing=len(distinct_seqs) > 1,
            client=client,
            cache=msa_cache,
        )

    for entity in raw_entities:
        if entity.kind == "protein" and not skip_msa and entity.sequence is not None and entity.sequence in alignments:
            aln = alignments[entity.sequence]
            tag = entity.chain_ids[0]
            msa_unpaired_rel: str | None = None
            msa_paired_rel: str | None = None
            depth_unpaired: int | None = None
            depth_paired: int | None = None
            if aln.unpaired is not None:
                msa_unpaired_rel = f"msas/{seed.target_id}/{tag}_unpaired.a3m"
                out_u = cache_dir / msa_unpaired_rel
                out_u.parent.mkdir(parents=True, exist_ok=True)
                out_u.write_text(aln.unpaired, encoding="utf-8")
                files_sha[msa_unpaired_rel] = sha256_file(out_u)
                depth_unpaired = _count_a3m_depth(aln.unpaired)
            if aln.paired is not None:
                msa_paired_rel = f"msas/{seed.target_id}/{tag}_paired.a3m"
                out_p = cache_dir / msa_paired_rel
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(aln.paired, encoding="utf-8")
                files_sha[msa_paired_rel] = sha256_file(out_p)
                depth_paired = _count_a3m_depth(aln.paired)
            final_entities.append(
                EntitySpec(
                    kind=entity.kind,
                    chain_ids=entity.chain_ids,
                    source_asym_ids=entity.source_asym_ids,
                    sequence=entity.sequence,
                    msa_unpaired=msa_unpaired_rel,
                    msa_paired=msa_paired_rel,
                    msa_depth_unpaired=depth_unpaired,
                    msa_depth_paired=depth_paired,
                )
            )
        else:
            final_entities.append(entity)

    return TargetSpec(
        target_id=seed.target_id,
        pdb_id=seed.pdb_id,
        assembly_id=seed.assembly_id,
        release_date=release_date,
        resolution=resolution,
        category=seed.category,
        tier=seed.tier,
        smoke=seed.smoke,
        description=seed.description,
        num_tokens=total_tokens,
        entities=tuple(final_entities),
        truth_path=truth_rel,
        files_sha256=files_sha,
    )


def upload_bundle(
    manifest: Manifest,
    manifest_path: Path,
    cache_dir: Path,
    cfg: R2Config,
    *,
    client: httpx.Client | None = None,
) -> int:
    """Upload ``manifest.json`` and every frozen truth/MSA file in ``manifest`` to R2."""
    owned = client is None
    http = client or httpx.Client(timeout=120.0)
    uploaded = 0
    try:
        r2_put_file(cfg, "manifest.json", manifest_path, client=http)
        uploaded += 1
        for target in manifest.targets:
            for rel, expected_sha in sorted(target.files_sha256.items()):
                local = cache_dir / rel
                if not local.is_file():
                    raise FileNotFoundError(f"cannot upload missing local bundle file {local}")
                actual = r2_put_file(cfg, rel, local, client=http)
                if actual != expected_sha:
                    raise ValueError(f"checksum mismatch while uploading {rel}: {actual} != {expected_sha}")
                uploaded += 1
    finally:
        if owned:
            http.close()
    return uploaded


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare frozen structural accuracy benchmark truth .bcif and MSAs.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Local bundle cache directory.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Output manifest.json path.")
    parser.add_argument("--targets", type=str, default=None, help="Comma-separated subset of target IDs.")
    parser.add_argument("--skip-msa", action="store_true", help="Skip MSA fetching (truth structures only).")
    parser.add_argument("--upload", action="store_true", help="Upload frozen bundle and manifest.json to R2.")
    parser.add_argument("--bucket", type=str, default=DEFAULT_BUCKET, help="R2 bucket name.")
    parser.add_argument("--prefix", type=str, default=DEFAULT_PREFIX, help="R2 object key prefix.")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file with AWS_* R2 credentials.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cache_dir = default_cache_dir() if args.cache_dir is None else args.cache_dir.expanduser()
    seeds = CURATED_TARGETS
    if args.targets:
        wanted = {t.strip().lower() for t in args.targets.split(",") if t.strip()}
        seeds = tuple(s for s in CURATED_TARGETS if s.target_id.lower() in wanted or s.pdb_id.lower() in wanted)
        if not seeds:
            raise SystemExit(f"No curated targets matched {args.targets!r}")

    built: list[TargetSpec] = []
    smiles_cache: dict[str, str] = {}
    with httpx.Client(timeout=60.0, follow_redirects=True, headers={"User-Agent": "mufold-accuracy/0.1"}) as client:
        for idx, seed in enumerate(seeds, start=1):
            print(
                f"[{idx:02d}/{len(seeds):02d}] Preparing {seed.target_id} "
                f"({seed.pdb_id}, {seed.category}/{seed.tier})...",
                flush=True,
            )
            spec = prepare_target(seed, cache_dir, client=client, skip_msa=args.skip_msa, smiles_cache=smiles_cache)
            msa_summary = ", ".join(
                f"{e.chain_ids[0]}:u={e.msa_depth_unpaired or 0}"
                + (f"/p={e.msa_depth_paired}" if e.msa_depth_paired is not None else "")
                for e in spec.entities
                if e.kind == "protein"
            )
            print(
                f"        -> {spec.num_tokens} tokens, res={spec.resolution:.2f}A, "
                f"rel={spec.release_date}, files={len(spec.files_sha256)}, msa=[{msa_summary}]",
                flush=True,
            )
            built.append(spec)

        manifest = Manifest(
            schema_version=SCHEMA_VERSION,
            bundle_url=DEFAULT_PUBLIC_URL,
            r2_bucket=args.bucket,
            r2_prefix=args.prefix,
            targets=tuple(built),
        )
        saved = save_manifest(manifest, args.manifest)
        print(f"Wrote manifest ({len(built)} targets) to {saved}", flush=True)

        if args.upload:
            cfg = load_r2_config(env_file=args.env_file, bucket=args.bucket, prefix=args.prefix)
            n_files = upload_bundle(manifest, saved, cache_dir, cfg, client=client)
            print(f"Uploaded {n_files} files to r2://{cfg.bucket}/{cfg.prefix}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
