from dataclasses import dataclass

import numpy as np

from mufold.atom_array import AtomArray, get_residue_starts, mse_to_met
from mufold.models.proton_potts._surface import psea_sse, shrake_rupley_sasa
from mufold.models.proton_potts.hbonds import HBond, find_hbonds

METAL_CUT = 3.5
METALS = ("ZN", "CU", "FE", "MN", "NI", "CO", "MG", "CA", "CD", "HG")
CLASSES = {
    "acidic": "ASP GLU",
    "basic": "LYS ARG",
    "polar": "SER THR ASN GLN CYS",
    "aromatic": "PHE TRP TYR",
    "aliphatic": "ALA VAL LEU ILE MET",
    "glypro": "GLY PRO",
    "his": "HIS",
}
CLASS = {rn: label for label, names in CLASSES.items() for rn in names.split()}
RING = ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")
AROM_RINGS = {"PHE": RING, "TYR": RING, "TRP": ("CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2")}
# a-priori charge sites of the fitted field: residue -> (atoms, charge)
CHARGE = {
    "HIS": (("ND1", "NE2"), 1.0),
    "LYS": (("NZ",), 1.0),
    "ARG": (("NE", "NH1", "NH2"), 1.0),
    "ASP": (("OD1", "OD2"), -0.5),
    "GLU": (("OE1", "OE2"), -0.5),
}
# H-bond partner classes, by atom and by (residue, atom)
PCLS = ("carboxylate", "bbcarbonyl", "bbamide", "cation", "hydroxyl", "amide", "sulfur", "hisN", "other")
CARBOX_O, CATION_N = ("OD1", "OD2", "OE1", "OE2"), ("NZ", "NE", "NH1", "NH2")
BY_RESIDUE = {
    "hydroxyl": {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")},
    "amide": {("ASN", "OD1"), ("GLN", "OE1")},
    "sulfur": {("CYS", "SG"), ("MET", "SD")},
    "hisN": {("HIS", "ND1"), ("HIS", "NE2")},
}
# functional atoms of each titratable kind, as (residue, atom) -> slot
SLOTS = {
    "his": {("HIS", "ND1"): "nd1", ("HIS", "NE2"): "ne2"},
    "acid": {("ASP", "OD1"): "o1", ("ASP", "OD2"): "o2", ("GLU", "OE1"): "o1", ("GLU", "OE2"): "o2"},
}


@dataclass(frozen=True)
class FeatureTable:
    kind: str  # "his" or "acid"
    chain: np.ndarray
    res_id: np.ndarray
    ins_code: np.ndarray
    res_name: np.ndarray
    columns: dict[str, np.ndarray]


def _partner_class(resn: str, atom: str) -> str:
    if atom in CARBOX_O:
        return "carboxylate"
    if atom in ("O", "OXT"):
        return "bbcarbonyl"
    if atom == "N":
        return "bbamide"
    if atom in CATION_N:
        return "cation"
    return next((label for label, members in BY_RESIDUE.items() if (resn, atom) in members), "other")


class _Structure:
    def __init__(self, atoms: AtomArray) -> None:
        atoms = mse_to_met(atoms)
        element = np.char.upper(np.char.strip(atoms.element.astype(str)))
        self.metals = atoms.coord[np.isin(element, METALS)]
        protein = atoms[~np.isin(element, ("H", "D")) & np.isin(atoms.res_name, tuple(CLASS))]
        self.protein, self.xyz, self.name, self.resn = protein, protein.coord, protein.atom_name, protein.res_name
        self.chain = np.array([str(c).strip() or "A" for c in protein.chain_id])
        self.starts = get_residue_starts(protein)
        self.res = np.cumsum(np.isin(np.arange(len(protein)), self.starts)) - 1
        self.residue_name, self.residue_chain = self.resn[self.starts], self.chain[self.starts]
        self.res_class = np.array([list(CLASSES).index(CLASS[r]) for r in self.residue_name])
        self.is_sc = ~np.isin(self.name, ("N", "CA", "C", "O", "OXT"))
        pairs = list(zip(self.resn, self.name, strict=True))
        self.masks = {
            "carbox": np.isin(self.name, CARBOX_O),
            "cation": np.isin(self.name, CATION_N),
            "bbO": np.isin(self.name, ("O", "OXT")),
            "bbN": self.name == "N",
            **{label: np.array([p in members for p in pairs]) for label, members in BY_RESIDUE.items()},
        }
        self.sasa = np.nan_to_num(shrake_rupley_sasa(self.xyz, protein.element))
        ca_coords = np.full((len(self.starts), 3), np.nan, dtype=np.float64)
        ca_idx = np.flatnonzero(self.name == "CA")
        ca_coords[self.res[ca_idx]] = self.xyz[ca_idx]
        self.sse = psea_sse(ca_coords, protein.res_id[self.starts], self.residue_chain)
        centroids = [
            self.xyz[(self.res == r) & np.isin(self.name, AROM_RINGS[self.residue_name[r]])]
            for r in np.flatnonzero(np.isin(self.residue_name, tuple(AROM_RINGS)))
        ]
        self.rings = np.array([ring.mean(0) for ring in centroids if len(ring) >= 5]).reshape(-1, 3)
        site = np.array([r in CHARGE and a in CHARGE[r][0] for r, a in zip(self.resn, self.name, strict=True)])
        self.site_xyz = self.xyz[site]
        self.site_residue, self.site_first = np.unique(self.res[site], return_index=True)
        self.site_charge = np.array([CHARGE[self.residue_name[r]][1] for r in self.site_residue])

    @staticmethod
    def nearest(points: list[np.ndarray], source: np.ndarray) -> float:
        """Minimum distance from any point to ``source`` coordinates; 99.0 when there are none."""
        return float(min(np.linalg.norm(source - p, axis=1).min() for p in points)) if len(source) else 99.0

    def common(self, rec: dict, residue: int, center: np.ndarray) -> None:
        dist = np.linalg.norm(self.xyz - center, axis=1)
        for r in (4, 6, 8, 10, 12):
            rec[f"dens{r}"] = float((dist < r).sum())
        rec["sc_frac8"] = float(self.is_sc[dist < 8].mean()) if (dist < 8).any() else 0.0
        for r in (6, 8, 10):
            seen = np.unique(self.res[dist < r])
            counts = dict(
                zip(CLASSES, np.bincount(self.res_class[seen[seen != residue]], minlength=len(CLASSES)), strict=True)
            )
            rec |= {f"n_{c}{r}": float(n) for c, n in counts.items()}
            rec[f"n_res{r}"] = float(sum(counts.values()))
            rec[f"net_q{r}"] = float(counts["basic"] - counts["acidic"])
        rec["sse"] = str(self.sse[residue])
        rec["rel_pos"] = float(residue) / max(len(self.starts), 1)
        rec["chain_len"] = float((self.residue_chain == self.residue_chain[residue]).sum())
        for off in (-2, -1, 1, 2):
            j = residue + off
            rec[f"seq{off:+d}"] = CLASS[self.residue_name[j]] if 0 <= j < len(self.starts) else "none"

    def phi(self, rec: dict, residue: int, points: dict[str, np.ndarray]) -> None:
        keep = self.site_residue != residue
        for tag, point in points.items():
            nearest = np.minimum.reduceat(np.linalg.norm(self.site_xyz - point, axis=1), self.site_first)
            for rc in (6, 8):
                use = keep & (nearest <= rc)
                rec[f"phi_{tag}_{rc}"] = float((self.site_charge[use] / nearest[use]).sum())
        for rc in (6, 8):
            a, b = (rec[f"phi_{tag}_{rc}"] for tag in points)
            rec[f"phi_min_{rc}"], rec[f"phi_max_{rc}"], rec[f"phi_diff_{rc}"] = min(a, b), max(a, b), abs(a - b)


def _bond_rows(
    s: _Structure, bonds: list[HBond], slots: dict[tuple[str, str], str], default_only: bool
) -> dict[int, set[tuple]]:
    rows: dict[int, set[tuple]] = {}
    for b in (b for b in bonds if not (default_only and b.override)):
        for atom, other, role in ((b.donor, b.acceptor, "donor"), (b.acceptor, b.donor, "acceptor")):
            if slot := slots.get((s.resn[atom], s.name[atom])):
                # HBPLUS prints D-A and H-A to 0.01 A and D-H-A to 0.1 degree; the models trained on those
                row = (
                    slot,
                    role,
                    _partner_class(s.resn[other], s.name[other]),
                    round(b.da, 2),
                    round(b.dha, 1),
                    round(b.ha, 2),
                )
                rows.setdefault(int(s.res[atom]), set()).add(row)
    return rows


def _hbond_features(rec: dict, rows: set[tuple], slots: tuple[str, ...]) -> None:
    for role in ("donor", "acceptor"):
        for tag in slots:
            sel = [r for r in rows if r[:2] == (tag, role)]
            rec[f"{tag}_{role}_n"] = float(len(sel))
            rec[f"{tag}_{role}_dha"] = max((r[4] for r in sel), default=0.0)
            rec[f"{tag}_{role}_ha"] = min((r[5] for r in sel), default=9.0)
            rec[f"{tag}_{role}_da"] = min((r[3] for r in sel), default=9.0)
            for pc in PCLS:
                rec[f"{tag}_{role}_{pc}"] = float(sum(r[2] == pc for r in sel))
        rec[f"n_{role}_atoms"] = float(sum(rec[f"{tag}_{role}_n"] > 0 for tag in slots))
        rec[f"best_{role}_dha"] = max(rec[f"{tag}_{role}_dha"] for tag in slots)
        rec[f"best_{role}_ha"] = min(rec[f"{tag}_{role}_ha"] for tag in slots)
        for pc in PCLS:
            rec[f"{role}_{pc}"] = sum(rec[f"{tag}_{role}_{pc}"] for tag in slots)
    rec["n_hbonds"] = float(sum(rec[f"{t}_{r}_n"] for t in slots for r in ("donor", "acceptor")))


def _record(
    s: _Structure, kind: str, r: int, points: dict[str, np.ndarray], atoms: list[str], rows: set[tuple]
) -> dict:
    own, center = s.res == r, np.mean(list(points.values()), axis=0)
    rec = {"d_metal": s.nearest(list(points.values()), s.metals)}
    rec["metal_adjacent"] = float(rec["d_metal"] < METAL_CUT)
    s.common(rec, r, center)
    rec["sasa_sc"] = float(s.sasa[own & s.is_sc].sum())
    rec["sasa_ring" if kind == "his" else "sasa_o"] = float(s.sasa[own & np.isin(s.name, atoms)].sum())
    # The His loop excludes the residue's own atoms from every distance; the acid loop only from the
    # carboxyl, backbone O and backbone N terms. The released models are calibrated on that asymmetry.
    for label, mask in s.masks.items():
        excluded = kind == "his" or label in ("carbox", "bbO", "bbN")
        key = "d_dyad" if kind == "acid" and label == "carbox" else f"d_{label}"
        rec[key] = s.nearest(list(points.values()), s.xyz[mask & ~own] if excluded else s.xyz[mask])
    rec["d_arom"] = s.nearest(list(points.values()), s.rings)
    s.phi(rec, r, points)
    _hbond_features(rec, rows, tuple(points))
    if kind == "acid":
        rec["is_glu"] = float(s.residue_name[r] == "GLU")
        rec["d_oo"] = float(np.linalg.norm(np.subtract(*points.values())))
        rec["strict_cooh"] = float(rec["n_donor_atoms"] >= 1 and rec["n_acceptor_atoms"] >= 1)
    return rec


def titratable_features(atoms: AtomArray) -> dict[str, FeatureTable]:
    s = _Structure(atoms)
    bonds = find_hbonds(s.xyz, s.chain, s.res, s.resn, s.name)
    out = {}
    for kind, slots in SLOTS.items():
        rows = _bond_rows(s, bonds, slots, default_only=kind == "his")
        records, residues = [], []
        for r in np.flatnonzero(np.isin(s.residue_name, [rn for rn, _ in slots])):
            names = [atom for rn, atom in slots if rn == s.residue_name[r]]
            found = {slots[s.residue_name[r], a]: s.xyz[(s.res == r) & (s.name == a)] for a in names}
            if all(len(xyz) for xyz in found.values()):
                points = {slot: xyz[0] for slot, xyz in found.items()}
                records.append(_record(s, kind, int(r), points, names, rows.get(int(r), set())))
                residues.append(r)
        if records:
            first = s.starts[residues]
            columns = {
                k: np.array([rec[k] for rec in records], dtype=object if isinstance(records[0][k], str) else float)
                for k in records[0]
            }
            out[kind] = FeatureTable(
                kind,
                s.chain[first],
                s.protein.res_id[first],
                s.protein.ins_code[first],
                s.residue_name[residues],
                columns,
            )
    return out
