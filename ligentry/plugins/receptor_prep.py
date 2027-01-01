"""Pure-Python receptor preparation plugin (protein PDB -> rigid PDBQT).

Replaces the external Open Babel dependency by combining:
- Option A: Standard amino-acid template charges, pH 7.4 protonation states,
  and 3D polar-hydrogen placement for protein residues.
- Option B: RDKit-based 3D hydrogen placement and Gasteiger partial charges
  for non-standard HETATM groups (such as retained cofactors), deterministic
  handling for conserved waters and metal ions, and a safe fallback if an
  unusual HETATM cannot be sanitized by RDKit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ligentry.core.plugin import Plugin, register

STANDARD_RESIDUES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID",
    "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
    "TRP", "TYR", "VAL",
}

AROMATIC_ATOMS: Dict[str, set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HID": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIE": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIP": {"CG", "ND1", "CD2", "CE1", "NE2"},
}

BACKBONE_CHARGES: Dict[str, float] = {
    "N": -0.350,
    "CA": 0.100,
    "C": 0.550,
    "O": -0.500,
    "OXT": -0.650,
}

SIDECHAIN_CHARGES: Dict[Tuple[str, str], float] = {
    ("ALA", "CB"): 0.030,
    ("ARG", "CB"): 0.020, ("ARG", "CG"): 0.040, ("ARG", "CD"): 0.150,
    ("ARG", "NE"): -0.250, ("ARG", "CZ"): 0.450, ("ARG", "NH1"): -0.200, ("ARG", "NH2"): -0.200,
    ("ASN", "CB"): 0.040, ("ASN", "CG"): 0.500, ("ASN", "OD1"): -0.480, ("ASN", "ND2"): -0.460,
    ("ASP", "CB"): -0.080, ("ASP", "CG"): 0.420, ("ASP", "OD1"): -0.670, ("ASP", "OD2"): -0.670,
    ("CYS", "CB"): 0.060, ("CYS", "SG"): -0.260,
    ("GLN", "CB"): 0.020, ("GLN", "CG"): 0.040, ("GLN", "CD"): 0.500,
    ("GLN", "OE1"): -0.480, ("GLN", "NE2"): -0.460,
    ("GLU", "CB"): 0.010, ("GLU", "CG"): -0.090, ("GLU", "CD"): 0.420,
    ("GLU", "OE1"): -0.670, ("GLU", "OE2"): -0.670,
    ("HIS", "CB"): 0.050, ("HIS", "CG"): 0.080, ("HIS", "ND1"): -0.360,
    ("HIS", "CD2"): 0.060, ("HIS", "CE1"): 0.160, ("HIS", "NE2"): -0.240,
    ("HIE", "CB"): 0.050, ("HIE", "CG"): 0.080, ("HIE", "ND1"): -0.360,
    ("HIE", "CD2"): 0.060, ("HIE", "CE1"): 0.160, ("HIE", "NE2"): -0.240,
    ("HID", "CB"): 0.050, ("HID", "CG"): 0.080, ("HID", "ND1"): -0.240,
    ("HID", "CD2"): 0.060, ("HID", "CE1"): 0.160, ("HID", "NE2"): -0.360,
    ("HIP", "CB"): 0.080, ("HIP", "CG"): 0.150, ("HIP", "ND1"): -0.150,
    ("HIP", "CD2"): 0.180, ("HIP", "CE1"): 0.290, ("HIP", "NE2"): -0.150,
    ("ILE", "CB"): 0.020, ("ILE", "CG1"): 0.010, ("ILE", "CG2"): 0.010, ("ILE", "CD1"): 0.000,
    ("LEU", "CB"): 0.020, ("LEU", "CG"): 0.020, ("LEU", "CD1"): 0.000, ("LEU", "CD2"): 0.000,
    ("LYS", "CB"): 0.020, ("LYS", "CG"): 0.030, ("LYS", "CD"): 0.050,
    ("LYS", "CE"): 0.180, ("LYS", "NZ"): -0.180,
    ("MET", "CB"): 0.020, ("MET", "CG"): 0.070, ("MET", "SD"): -0.180, ("MET", "CE"): 0.090,
    ("PHE", "CB"): 0.030, ("PHE", "CG"): 0.000, ("PHE", "CD1"): 0.000, ("PHE", "CD2"): 0.000,
    ("PHE", "CE1"): 0.000, ("PHE", "CE2"): 0.000, ("PHE", "CZ"): 0.000,
    ("PRO", "CB"): 0.040, ("PRO", "CG"): 0.030, ("PRO", "CD"): 0.120,
    ("SER", "CB"): 0.140, ("SER", "OG"): -0.440,
    ("THR", "CB"): 0.140, ("THR", "OG1"): -0.440, ("THR", "CG2"): 0.020,
    ("TRP", "CB"): 0.030, ("TRP", "CG"): -0.020, ("TRP", "CD1"): 0.050, ("TRP", "CD2"): 0.020,
    ("TRP", "NE1"): -0.280, ("TRP", "CE2"): 0.080, ("TRP", "CE3"): 0.000,
    ("TRP", "CZ2"): 0.000, ("TRP", "CZ3"): 0.000, ("TRP", "CH2"): 0.000,
    ("TYR", "CB"): 0.030, ("TYR", "CG"): 0.000, ("TYR", "CD1"): 0.000, ("TYR", "CD2"): 0.000,
    ("TYR", "CE1"): -0.040, ("TYR", "CE2"): -0.040, ("TYR", "CZ"): 0.180, ("TYR", "OH"): -0.430,
    ("VAL", "CB"): 0.020, ("VAL", "CG1"): 0.000, ("VAL", "CG2"): 0.000,
}

# (heavy_atom_name, h_atom_name, h_charge, bond_length_A, geom_mode, ref_atoms)
POLAR_H_SPECS: Dict[str, List[Tuple[str, str, float, float, str, Tuple[str, ...]]]] = {
    "ARG": [
        ("NE", "HE", 0.250, 1.01, "planar_bisector", ("CD", "CZ")),
        ("NH1", "HH11", 0.250, 1.01, "sp2_pair_1", ("CZ", "NH2")),
        ("NH1", "HH12", 0.250, 1.01, "sp2_pair_2", ("CZ", "NH2")),
        ("NH2", "HH21", 0.250, 1.01, "sp2_pair_1", ("CZ", "NH1")),
        ("NH2", "HH22", 0.250, 1.01, "sp2_pair_2", ("CZ", "NH1")),
    ],
    "ASN": [
        ("ND2", "HD21", 0.200, 1.01, "sp2_pair_1", ("CG", "OD1")),
        ("ND2", "HD22", 0.200, 1.01, "sp2_pair_2", ("CG", "OD1")),
    ],
    "CYS": [
        ("SG", "HG", 0.200, 1.33, "sp3_single", ("CB", "CA")),
    ],
    "GLN": [
        ("NE2", "HE21", 0.200, 1.01, "sp2_pair_1", ("CD", "OE1")),
        ("NE2", "HE22", 0.200, 1.01, "sp2_pair_2", ("CD", "OE1")),
    ],
    "HIS": [("NE2", "HE2", 0.250, 1.01, "planar_bisector", ("CD2", "CE1"))],
    "HIE": [("NE2", "HE2", 0.250, 1.01, "planar_bisector", ("CD2", "CE1"))],
    "HID": [("ND1", "HD1", 0.250, 1.01, "planar_bisector", ("CG", "CE1"))],
    "HIP": [
        ("ND1", "HD1", 0.300, 1.01, "planar_bisector", ("CG", "CE1")),
        ("NE2", "HE2", 0.300, 1.01, "planar_bisector", ("CD2", "CE1")),
    ],
    "LYS": [
        ("NZ", "HZ1", 0.300, 1.01, "sp3_trio_1", ("CE", "CD")),
        ("NZ", "HZ2", 0.300, 1.01, "sp3_trio_2", ("CE", "CD")),
        ("NZ", "HZ3", 0.300, 1.01, "sp3_trio_3", ("CE", "CD")),
    ],
    "SER": [("OG", "HG", 0.300, 0.96, "sp3_single", ("CB", "CA"))],
    "THR": [("OG1", "HG1", 0.300, 0.96, "sp3_single", ("CB", "CA"))],
    "TRP": [("NE1", "HE1", 0.250, 1.01, "planar_bisector", ("CD1", "CE2"))],
    "TYR": [("OH", "HH", 0.300, 0.96, "sp3_single", ("CZ", "CE1"))],
}

METAL_ELEMENTS = {"ZN", "MG", "CA", "FE", "MN", "CU", "NA", "K", "CO", "NI"}
WATER_RESNAMES = {"HOH", "WAT", "DOD"}


@dataclass
class AtomRecord:
    record: str
    serial: int
    name: str
    altloc: str
    resname: str
    chain: str
    resseq: int
    icode: str
    coord: np.ndarray
    occupancy: float
    temp_factor: float
    element: str
    charge: float = 0.0
    ad_type: str = "C"


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-8 else np.array([1.0, 0.0, 0.0])


def _orthonormal_frame(axis: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    e1 = _unit(axis)
    proj = ref - np.dot(ref, e1) * e1
    if np.linalg.norm(proj) < 1e-6:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(e1[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        proj = fallback - np.dot(fallback, e1) * e1
    e2 = _unit(proj)
    e3 = np.cross(e1, e2)
    return e1, e2, e3


def _place_hydrogen(
    anchor: np.ndarray,
    bond_len: float,
    mode: str,
    ref1: Optional[np.ndarray],
    ref2: Optional[np.ndarray],
) -> np.ndarray:
    if ref1 is None:
        return anchor + np.array([bond_len, 0.0, 0.0])

    if mode == "planar_bisector" and ref2 is not None:
        v1 = _unit(ref1 - anchor)
        v2 = _unit(ref2 - anchor)
        direction = _unit(-(v1 + v2))
        return anchor + bond_len * direction

    axis = anchor - ref1
    ref_vec = (ref2 - ref1) if ref2 is not None else np.array([0.0, 0.0, 1.0])
    e1, e2, e3 = _orthonormal_frame(axis, ref_vec)

    if mode in ("sp2_pair_1", "sp2_pair_2"):
        cos_a = math.cos(math.radians(60.0))
        sin_a = math.sin(math.radians(60.0))
        sign = 1.0 if mode == "sp2_pair_1" else -1.0
        return anchor + bond_len * _unit(cos_a * e1 + sign * sin_a * e2)

    cos_t = math.cos(math.radians(70.5))
    sin_t = math.sin(math.radians(70.5))
    phi_map = {
        "sp3_single": 0.0,
        "sp3_trio_1": 0.0,
        "sp3_trio_2": 2.0 * math.pi / 3.0,
        "sp3_trio_3": 4.0 * math.pi / 3.0,
    }
    phi = phi_map.get(mode, 0.0)
    return anchor + bond_len * _unit(cos_t * e1 + sin_t * (math.cos(phi) * e2 + math.sin(phi) * e3))


def _infer_element(atom_name: str, raw_elem: str) -> str:
    elem = raw_elem.strip().upper()
    if elem:
        return elem
    stripped = atom_name.strip()
    if stripped and stripped[0].isdigit() and len(stripped) > 1:
        stripped = stripped[1:]
    two = stripped[:2].upper()
    if two in METAL_ELEMENTS or two in {"CL", "BR"}:
        return two
    return stripped[:1].upper() if stripped else "C"


def _assign_autodock_type(atom: AtomRecord) -> str:
    elem = atom.element.upper()
    res = atom.resname.upper()
    name = atom.name.strip().upper()

    if elem == "H":
        return "HD"
    if elem == "C":
        return "A" if name in AROMATIC_ATOMS.get(res, set()) else "C"
    if elem == "N":
        if res in {"HIS", "HIE"} and name == "ND1":
            return "NA"
        if res == "HID" and name == "NE2":
            return "NA"
        return "N"
    if elem == "O":
        return "OA"
    if elem == "S":
        return "SA" if res == "CYS" else "S"
    if elem in {"F", "CL", "BR", "I", "P"} or elem in METAL_ELEMENTS:
        return elem.capitalize() if len(elem) == 2 else elem
    return elem[:2]


def _parse_pdb_atoms(pdb_path: Path) -> List[AtomRecord]:
    atoms: List[AtomRecord] = []
    with open(pdb_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM"):
                continue
            altloc = line[16] if len(line) > 16 else " "
            if altloc not in (" ", "A", "1"):
                continue
            name = line[12:16].strip()
            resname = line[17:20].strip()
            chain = line[21] if len(line) > 21 else "A"
            resseq = int(line[22:26].strip() or "1")
            icode = line[26] if len(line) > 26 else " "
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
            bfac = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0
            raw_elem = line[76:78] if len(line) >= 78 else ""
            elem = _infer_element(name, raw_elem)

            if elem == "H" or name.startswith("H"):
                continue

            atoms.append(
                AtomRecord(
                    record=rec,
                    serial=len(atoms) + 1,
                    name=name,
                    altloc=" ",
                    resname=resname,
                    chain=chain,
                    resseq=resseq,
                    icode=icode,
                    coord=np.array([x, y, z], dtype=float),
                    occupancy=occ,
                    temp_factor=bfac,
                    element=elem,
                )
            )
    return atoms


def _group_residues(atoms: List[AtomRecord]) -> List[List[AtomRecord]]:
    groups: List[List[AtomRecord]] = []
    current: List[AtomRecord] = []
    prev_key = None
    for atom in atoms:
        key = (atom.chain, atom.resseq, atom.icode, atom.resname)
        if key != prev_key and current:
            groups.append(current)
            current = []
        current.append(atom)
        prev_key = key
    if current:
        groups.append(current)
    return groups


def _format_pdbqt_line(serial: int, atom: AtomRecord) -> str:
    name_fmt = f" {atom.name:<3s}" if len(atom.name) < 4 else f"{atom.name:<4s}"
    return (
        f"{atom.record:<6s}{serial:5d} {name_fmt}{atom.altloc:1s}"
        f"{atom.resname:>3s} {atom.chain:1s}{atom.resseq:4d}{atom.icode:1s}   "
        f"{atom.coord[0]:8.3f}{atom.coord[1]:8.3f}{atom.coord[2]:8.3f}"
        f"{atom.occupancy:6.2f}{atom.temp_factor:6.2f}    "
        f"{atom.charge:+6.3f} {atom.ad_type:<2s}\n"
    )


def _prepare_hetatm_with_rdkit(res_atoms: List[AtomRecord]) -> List[AtomRecord]:
    """Option B helper: handle metals, conserved waters, and RDKit cofactors."""
    if len(res_atoms) == 1 and res_atoms[0].element in METAL_ELEMENTS:
        metal = res_atoms[0]
        metal.charge = 2.0 if metal.element in {"ZN", "MG", "CA", "FE", "MN", "CU"} else 1.0
        metal.ad_type = _assign_autodock_type(metal)
        return [metal]

    if res_atoms[0].resname.upper() in WATER_RESNAMES:
        oxy = next((a for a in res_atoms if a.element == "O"), res_atoms[0])
        oxy.charge = -0.410
        oxy.ad_type = "OA"
        # Place two polar hydrogens (0.96 A, ~104.5 deg H-O-H angle)
        half_ang = math.radians(52.25)
        h1_coord = oxy.coord + 0.96 * np.array([math.sin(half_ang), math.cos(half_ang), 0.0])
        h2_coord = oxy.coord + 0.96 * np.array([-math.sin(half_ang), math.cos(half_ang), 0.0])
        return [
            oxy,
            AtomRecord(
                record="HETATM",
                serial=0,
                name="H1",
                altloc=" ",
                resname=oxy.resname,
                chain=oxy.chain,
                resseq=oxy.resseq,
                icode=oxy.icode,
                coord=h1_coord,
                occupancy=oxy.occupancy,
                temp_factor=oxy.temp_factor,
                element="H",
                charge=0.205,
                ad_type="HD",
            ),
            AtomRecord(
                record="HETATM",
                serial=0,
                name="H2",
                altloc=" ",
                resname=oxy.resname,
                chain=oxy.chain,
                resseq=oxy.resseq,
                icode=oxy.icode,
                coord=h2_coord,
                occupancy=oxy.occupancy,
                temp_factor=oxy.temp_factor,
                element="H",
                charge=0.205,
                ad_type="HD",
            ),
        ]

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError:
        for atom in res_atoms:
            atom.charge = 0.0
            atom.ad_type = _assign_autodock_type(atom)
        return res_atoms

    pdb_lines = [_format_pdbqt_line(i + 1, a) for i, a in enumerate(res_atoms)]
    mol = Chem.MolFromPDBBlock("".join(pdb_lines), sanitize=True, removeHs=True)
    if mol is None:
        for atom in res_atoms:
            atom.charge = 0.0
            atom.ad_type = _assign_autodock_type(atom)
        return res_atoms

    mol_h = Chem.AddHs(mol, addCoords=True)
    try:
        AllChem.ComputeGasteigerCharges(mol_h)
    except Exception:
        pass

    conf = mol_h.GetConformer()
    out: List[AtomRecord] = []
    heavy_idx = 0

    for atom in mol_h.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        coord = np.array([pos.x, pos.y, pos.z], dtype=float)
        sym = atom.GetSymbol().upper()
        try:
            q = float(atom.GetProp("_GasteigerCharge"))
            if not math.isfinite(q):
                q = 0.0
        except Exception:
            q = 0.0

        if sym == "H":
            # Keep only polar hydrogens (bonded to N, O, S, P)
            nbrs = [n.GetSymbol().upper() for n in atom.GetNeighbors()]
            if any(n in {"N", "O", "S", "P"} for n in nbrs):
                template = res_atoms[min(heavy_idx - 1, len(res_atoms) - 1)]
                out.append(
                    AtomRecord(
                        record="HETATM",
                        serial=0,
                        name="H",
                        altloc=" ",
                        resname=template.resname,
                        chain=template.chain,
                        resseq=template.resseq,
                        icode=template.icode,
                        coord=coord,
                        occupancy=1.0,
                        temp_factor=template.temp_factor,
                        element="H",
                        charge=q,
                        ad_type="HD",
                    )
                )
        else:
            orig = res_atoms[heavy_idx] if heavy_idx < len(res_atoms) else res_atoms[-1]
            heavy_idx += 1
            ad_type = "A" if (sym == "C" and atom.GetIsAromatic()) else (
                "NA" if (sym == "N" and not atom.IsInRing()) else (
                    "OA" if sym == "O" else ("SA" if sym == "S" else sym)
                )
            )
            out.append(
                AtomRecord(
                    record="HETATM",
                    serial=0,
                    name=orig.name,
                    altloc=" ",
                    resname=orig.resname,
                    chain=orig.chain,
                    resseq=orig.resseq,
                    icode=orig.icode,
                    coord=coord,
                    occupancy=orig.occupancy,
                    temp_factor=orig.temp_factor,
                    element=sym,
                    charge=q,
                    ad_type=ad_type,
                )
            )

    return out or res_atoms


def prepare_receptor_pdbqt(receptor_pdb: Path, out_pdbqt: Path, ph: float = 7.4) -> Path:
    """Convert a cleaned receptor PDB into a rigid AutoDock/Vina PDBQT file."""
    raw_atoms = _parse_pdb_atoms(receptor_pdb)
    if not raw_atoms:
        raise ValueError(f"No heavy atoms found in receptor PDB: {receptor_pdb}")

    residues = _group_residues(raw_atoms)
    output_atoms: List[AtomRecord] = []
    prev_c_by_chain: Dict[str, np.ndarray] = {}

    for res_atoms in residues:
        resname = res_atoms[0].resname.upper()
        chain = res_atoms[0].chain

        # Route non-standard HETATM groups through Option B (metals, waters, RDKit cofactors)
        if res_atoms[0].record == "HETATM" and resname not in STANDARD_RESIDUES:
            output_atoms.extend(_prepare_hetatm_with_rdkit(res_atoms))
            continue

        # Option A: Standard amino acid template + 3D polar hydrogens
        atom_map: Dict[str, AtomRecord] = {a.name: a for a in res_atoms}
        is_n_terminus = chain not in prev_c_by_chain
        is_c_terminus = "OXT" in atom_map

        for atom in res_atoms:
            if atom.name in BACKBONE_CHARGES:
                atom.charge = BACKBONE_CHARGES[atom.name]
                if atom.name == "N" and is_n_terminus and resname != "PRO":
                    atom.charge = -0.150
                elif atom.name == "O" and is_c_terminus:
                    atom.charge = -0.650
            else:
                atom.charge = SIDECHAIN_CHARGES.get((resname, atom.name), 0.0)
                if atom.element in METAL_ELEMENTS:
                    atom.charge = 2.0 if atom.element in {"ZN", "MG", "CA", "FE", "MN", "CU"} else 1.0

            atom.ad_type = _assign_autodock_type(atom)
            output_atoms.append(atom)

        if "N" in atom_map and resname != "PRO":
            n_atom = atom_map["N"]
            ca_atom = atom_map.get("CA")
            ca_coord = ca_atom.coord if ca_atom is not None else None
            if is_n_terminus:
                for idx, mode in enumerate(("sp3_trio_1", "sp3_trio_2", "sp3_trio_3"), start=1):
                    h_coord = _place_hydrogen(n_atom.coord, 1.01, mode, ca_coord, None)
                    output_atoms.append(
                        AtomRecord(
                            record=n_atom.record,
                            serial=0,
                            name=f"H{idx}",
                            altloc=" ",
                            resname=n_atom.resname,
                            chain=chain,
                            resseq=n_atom.resseq,
                            icode=n_atom.icode,
                            coord=h_coord,
                            occupancy=1.0,
                            temp_factor=n_atom.temp_factor,
                            element="H",
                            charge=0.330,
                            ad_type="HD",
                        )
                    )
            else:
                prev_c = prev_c_by_chain.get(chain)
                h_coord = _place_hydrogen(n_atom.coord, 1.01, "planar_bisector", prev_c, ca_coord)
                output_atoms.append(
                    AtomRecord(
                        record=n_atom.record,
                        serial=0,
                        name="H",
                        altloc=" ",
                        resname=n_atom.resname,
                        chain=chain,
                        resseq=n_atom.resseq,
                        icode=n_atom.icode,
                        coord=h_coord,
                        occupancy=1.0,
                        temp_factor=n_atom.temp_factor,
                        element="H",
                        charge=0.250,
                        ad_type="HD",
                    )
                )

        for anchor_name, h_name, h_charge, bond_len, mode, refs in POLAR_H_SPECS.get(resname, []):
            anchor = atom_map.get(anchor_name)
            if anchor is None:
                continue
            ref1 = atom_map[refs[0]].coord if len(refs) >= 1 and refs[0] in atom_map else None
            ref2 = atom_map[refs[1]].coord if len(refs) >= 2 and refs[1] in atom_map else None
            h_coord = _place_hydrogen(anchor.coord, bond_len, mode, ref1, ref2)
            output_atoms.append(
                AtomRecord(
                    record=anchor.record,
                    serial=0,
                    name=h_name,
                    altloc=" ",
                    resname=anchor.resname,
                    chain=chain,
                    resseq=anchor.resseq,
                    icode=anchor.icode,
                    coord=h_coord,
                    occupancy=1.0,
                    temp_factor=anchor.temp_factor,
                    element="H",
                    charge=h_charge,
                    ad_type="HD",
                )
            )

        if "C" in atom_map:
            prev_c_by_chain[chain] = atom_map["C"].coord

    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"REMARK  Prepared by ligentry pure-Python receptor_prep (pH {ph:.1f})\n"]
    for serial, atom in enumerate(output_atoms, start=1):
        lines.append(_format_pdbqt_line(serial, atom))
    lines.append("END\n")
    out_pdbqt.write_text("".join(lines), encoding="utf-8")
    return out_pdbqt


@register
class ReceptorPrep(Plugin):
    name = "receptor_prep"
    description = "Protein PDB -> rigid PDBQT with hydrogens at pH 7.4 (pure Python + RDKit)"
    required_executables: Tuple[str, ...] = ()
    required_packages = ("rdkit",)

    def run(self, inputs: dict[str, Any], workdir: Path) -> dict[str, Any]:
        src = Path(inputs["receptor_pdb"])
        out_dir = Path(workdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}.pdbqt"
        prepare_receptor_pdbqt(src, out, ph=7.4)
        return {"receptor_pdbqt": str(out)}
