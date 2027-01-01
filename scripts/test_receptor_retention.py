"""Tests for conserved water, metal, and cofactor retention in extract_pocket
and rigid receptor PDBQT preparation.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
import ligentry.plugins  # noqa: F401
from ligentry.core.plugin import get_plugin
from ligentry.data.pdb import extract_pocket

SYNTHETIC_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00 10.00           C
HETATM   10  C1  LIG A 100      10.000  10.000  10.000  1.00 20.00           C
HETATM   11  C2  LIG A 100      11.400  10.000  10.000  1.00 20.00           C
HETATM   12  O1  LIG A 100      12.000  11.200  10.000  1.00 20.00           O
HETATM   13  C3  LIG A 100      10.000  11.400  10.000  1.00 20.00           C
HETATM   20  ZN  ZN  A 201      10.500  10.500  12.000  1.00 15.00          ZN
HETATM   30  O   HOH A 301      10.000  10.000  13.000  1.00 25.00           O
HETATM   31  O   HOH A 302      30.000  30.000  30.000  1.00 25.00           O
HETATM   40  C1  COF A 401       8.000  10.000  10.000  1.00 18.00           C
HETATM   41  O1  COF A 401       7.000  10.000  10.000  1.00 18.00           O
END
"""


def _check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"PASS  {label}" + (f"   {detail}" if detail else ""))
    else:
        print(f"FAIL  {label}" + (f"   {detail}" if detail else ""))
        raise AssertionError(label)


def _het_resnames(pdb_path: Path) -> set[str]:
    return {
        ln[17:20].strip()
        for ln in pdb_path.read_text().splitlines()
        if ln.startswith("HETATM")
    }


def _het_keys(pdb_path: Path) -> set[tuple[str, str, str]]:
    return {
        (ln[17:20].strip(), ln[21], ln[22:26].strip())
        for ln in pdb_path.read_text().splitlines()
        if ln.startswith("HETATM")
    }


def test_retention_and_receptor_prep() -> None:
    prep = get_plugin("receptor_prep")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pdb_file = root / "1SYN.pdb"
        pdb_file.write_text(SYNTHETIC_PDB)

        # 1. Default: strips all HETATMs
        p_def = extract_pocket(pdb_file, root / "default")
        _check(p_def.ligand_resname == "LIG", "native ligand detected as LIG")
        _check(len(_het_resnames(p_def.receptor_pdb)) == 0,
               "default extract_pocket strips all HETATMs")

        # 2. keep_waters=True: keeps near water (301, 3.0 A), drops far water (302)
        p_wat = extract_pocket(pdb_file, root / "waters", keep_waters=True, water_radius=5.0)
        wat_keys = _het_keys(p_wat.receptor_pdb)
        _check(wat_keys == {("HOH", "A", "301")},
               "keep_waters keeps pocket water and drops distant water", str(wat_keys))

        # Verify receptor_prep turns conserved water into OA + 2 HD hydrogens
        res_wat = prep.run({"receptor_pdb": str(p_wat.receptor_pdb)}, root / "waters")
        wat_lines = [
            ln for ln in Path(res_wat["receptor_pdbqt"]).read_text().splitlines()
            if ln.startswith("HETATM") and ln[17:20].strip() == "HOH"
        ]
        wat_types = [ln.split()[-1] for ln in wat_lines]
        _check(wat_types == ["OA", "HD", "HD"],
               "conserved water prepared as OA + 2 HD in PDBQT", str(wat_types))

        # Check O-H bond length (~0.96 A)
        coords = [
            (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))
            for ln in wat_lines
        ]
        d1 = math.dist(coords[0], coords[1])
        d2 = math.dist(coords[0], coords[2])
        _check(abs(d1 - 0.96) < 0.02 and abs(d2 - 0.96) < 0.02,
               "water O-H bond lengths ~0.96 A", f"{d1:.3f} A, {d2:.3f} A")

        # 3. keep_metals=True: keeps ZN with +2.0 charge
        p_met = extract_pocket(pdb_file, root / "metals", keep_metals=True)
        _check(_het_resnames(p_met.receptor_pdb) == {"ZN"},
               "keep_metals retains ZN only")
        res_met = prep.run({"receptor_pdb": str(p_met.receptor_pdb)}, root / "metals")
        zn_lines = [
            ln for ln in Path(res_met["receptor_pdbqt"]).read_text().splitlines()
            if ln.startswith("HETATM") and ln[17:20].strip() == "ZN"
        ]
        _check(len(zn_lines) == 1 and "+2.000" in zn_lines[0] and zn_lines[0].strip().endswith("Zn"),
               "retained ZN prepared with +2.000 charge and Zn type")

        # 4. keep_hetatms with residue name + specific CHAIN:RESNAME:RESSEQ + native ligand guard
        p_sel = extract_pocket(
            pdb_file,
            root / "selectors",
            keep_hetatms=["COF", "A:HOH:302", "LIG"],
        )
        sel_keys = _het_keys(p_sel.receptor_pdb)
        _check(
            ("COF", "A", "401") in sel_keys
            and ("HOH", "A", "302") in sel_keys
            and ("LIG", "A", "100") not in sel_keys,
            "keep_hetatms matches COF and A:HOH:302 while never retaining native LIG",
            str(sel_keys),
        )


if __name__ == "__main__":
    test_retention_and_receptor_prep()
    print("\nALL PASSED")
