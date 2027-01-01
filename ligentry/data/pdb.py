"""Download PDB structures and derive a docking pocket from the bound ligand."""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import requests

WATER_RESNAMES = {"HOH", "WAT", "DOD"}
METAL_RESNAMES = {"ZN", "MG", "CA", "FE", "MN", "CU", "CD", "NI", "CO", "NA", "K"}

# Water, ions, and common crystallization additives are never the ligand of interest.
IGNORED_HET = {
    "HOH", "WAT", "DOD", "NA", "CL", "K", "MG", "CA", "ZN", "MN", "FE", "CU",
    "CD", "NI", "CO", "IOD", "BR", "SO4", "PO4", "NO3", "GOL", "EDO", "PEG",
    "ACT", "DMS", "FMT", "TRS", "MES", "BME", "MSE",
}


@dataclass
class Pocket:
    receptor_pdb: Path
    ligand_resname: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]


def download_pdb(pdb_id: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_id = pdb_id.upper()
    dest = out_dir / f"{pdb_id}.pdb"
    if dest.exists():
        return dest
    resp = requests.get(f"https://files.rcsb.org/download/{pdb_id}.pdb", timeout=60)
    resp.raise_for_status()
    dest.write_text(resp.text)
    return dest


def _matches_het_selector(
    resname: str, chain: str, resi: str, selectors: set[str]
) -> bool:
    """Match a HETATM group against residue names ('HEM') or 'CHAIN:RESNAME[:RESSEQ]'."""
    r = resname.upper()
    c = chain.upper()
    seq = resi.strip()
    if r in selectors:
        return True
    if f"{c}:{r}" in selectors:
        return True
    if f"{c}:{r}:{seq}" in selectors:
        return True
    return False


def _min_dist_to_coords(
    xyz: tuple[float, float, float], coords: list[tuple[float, float, float]]
) -> float:
    x, y, z = xyz
    return min(
        math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        for cx, cy, cz in coords
    )


def extract_pocket(
    pdb_path: Path,
    out_dir: Path,
    ligand_resname: str | None = None,
    padding: float = 5.0,
    min_box: float = 18.0,
    keep_waters: bool = False,
    keep_metals: bool = False,
    keep_hetatms: Iterable[str] | None = None,
    water_radius: float | None = 5.0,
) -> Pocket:
    """Write a receptor PDB and compute a docking box around the native ligand.

    By default only protein ATOM records are written. Pass `keep_waters=True`
    (retaining waters within `water_radius` A of the native ligand),
    `keep_metals=True`, or `keep_hetatms=['HEM', 'A:HOH:301']` to retain
    specific non-ligand HETATM groups in the receptor PDB.
    """
    protein_lines: list[str] = []
    hetatm_records: list[tuple[str, str, str, tuple[float, float, float], str]] = []
    ligand_groups: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}

    for line in pdb_path.read_text().splitlines():
        record = line[:6]
        if record not in ("ATOM  ", "HETATM"):
            continue
        if line[16] not in (" ", "A"):  # keep first alternate location only
            continue
        if record == "ATOM  ":
            protein_lines.append(line)
            continue

        resname = line[17:20].strip()
        chain = line[21]
        resi = line[22:26].strip()
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        hetatm_records.append((resname, chain, resi, xyz, line))

        if resname in IGNORED_HET:
            continue
        if ligand_resname and resname != ligand_resname.upper():
            continue
        element = line[76:78].strip() if len(line) >= 78 else ""
        if element == "H":
            continue
        key = (resname, chain, resi)
        ligand_groups.setdefault(key, []).append(xyz)

    if not protein_lines:
        raise ValueError(f"No protein atoms found in {pdb_path}")
    if not ligand_groups:
        raise ValueError(
            f"No ligand found in {pdb_path}"
            + (f" with residue name '{ligand_resname}'" if ligand_resname else "")
        )

    native_key, coords = max(ligand_groups.items(), key=lambda kv: len(kv[1]))
    resname = native_key[0]

    mins = [min(c[i] for c in coords) for i in range(3)]
    maxs = [max(c[i] for c in coords) for i in range(3)]
    center = tuple(round((mins[i] + maxs[i]) / 2.0, 3) for i in range(3))
    size = tuple(round(max(maxs[i] - mins[i] + 2 * padding, min_box), 3) for i in range(3))

    selectors = {s.strip().upper() for s in (keep_hetatms or ()) if s and s.strip()}
    retained_lines: list[str] = []
    if keep_waters or keep_metals or selectors:
        for h_res, h_chain, h_resi, h_xyz, h_line in hetatm_records:
            if (h_res, h_chain, h_resi) == native_key:
                continue  # never retain the native ligand being replaced
            h_res_u = h_res.upper()
            keep = False
            if selectors and _matches_het_selector(h_res_u, h_chain, h_resi, selectors):
                keep = True
            elif keep_metals and h_res_u in METAL_RESNAMES:
                keep = True
            elif keep_waters and h_res_u in WATER_RESNAMES:
                if water_radius is None or _min_dist_to_coords(h_xyz, coords) <= water_radius:
                    keep = True
            if keep:
                retained_lines.append(h_line)

    out_dir.mkdir(parents=True, exist_ok=True)
    receptor_pdb = out_dir / f"{pdb_path.stem}_protein.pdb"
    receptor_pdb.write_text("\n".join(protein_lines + retained_lines) + "\nEND\n")

    return Pocket(receptor_pdb=receptor_pdb, ligand_resname=resname, center=center, size=size)
