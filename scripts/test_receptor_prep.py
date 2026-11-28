"""Offline checks for pure-Python + RDKit receptor PDB -> rigid PDBQT preparation.

Run inside the ligentry env:  python scripts/test_receptor_prep.py
Requires no external Open Babel binary and no network access.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

from ligentry.core.plugin import get_plugin
from ligentry.plugins.receptor_prep import ReceptorPrep, prepare_receptor_pdbqt

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(("PASS  " if condition else "FAIL  ") + label + (f"   {detail}" if detail else ""))
    if not condition:
        failures.append(label)


def parse_pdbqt_records(pdbqt_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in pdbqt_path.read_text(encoding="utf-8").splitlines():
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        rows.append(
            {
                "record": rec,
                "serial": int(line[6:11].strip()),
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21].strip(),
                "resseq": int(line[22:26].strip()),
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
                "charge": float(line[70:76].strip()),
                "ad_type": line[77:79].strip(),
            }
        )
    return rows


# ---- 1. Plugin registration & zero external executable requirement ----------------
plugin = get_plugin("receptor_prep")
check("receptor_prep registered in plugin registry", isinstance(plugin, ReceptorPrep))
check("no external executables required", tuple(plugin.required_executables) == ())

# ---- 2. Multi-residue protein + HETATM cofactor + zinc ion ----------------------
SAMPLE_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 10.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 10.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.986  -0.760  -1.210  1.00 10.00           C
ATOM      6  HB1 ALA A   1       1.600  -1.780  -1.150  1.00 10.00           H
ATOM      7  N   HIS A   2       3.320   1.520   0.000  1.00 10.00           N
ATOM      8  CA  HIS A   2       3.980   2.820   0.000  1.00 10.00           C
ATOM      9  C   HIS A   2       5.490   2.680   0.000  1.00 10.00           C
ATOM     10  O   HIS A   2       6.050   1.580   0.000  1.00 10.00           O
ATOM     11  CB  HIS A   2       3.480   3.650   1.190  1.00 10.00           C
ATOM     12  CG  HIS A   2       4.010   5.050   1.180  1.00 10.00           C
ATOM     13  ND1 HIS A   2       3.450   6.090   0.460  1.00 10.00           N
ATOM     14  CD2 HIS A   2       5.050   5.570   1.880  1.00 10.00           C
ATOM     15  CE1 HIS A   2       4.120   7.180   0.730  1.00 10.00           C
ATOM     16  NE2 HIS A   2       5.100   6.900   1.590  1.00 10.00           N
ATOM     17  N   ASP A   3       6.140   3.840   0.000  1.00 10.00           N
ATOM     18  CA  ASP A   3       7.590   3.920   0.000  1.00 10.00           C
ATOM     19  C   ASP A   3       8.120   5.340   0.000  1.00 10.00           C
ATOM     20  O   ASP A   3       7.380   6.320   0.000  1.00 10.00           O
ATOM     21  CB  ASP A   3       8.150   3.140   1.200  1.00 10.00           C
ATOM     22  CG  ASP A   3       9.660   3.120   1.250  1.00 10.00           C
ATOM     23  OD1 ASP A   3      10.280   4.190   1.420  1.00 10.00           O
ATOM     24  OD2 ASP A   3      10.230   2.020   1.120  1.00 10.00           O
ATOM     25  N   LYS A   4       9.440   5.440   0.000  1.00 10.00           N
ATOM     26  CA  LYS A   4      10.120   6.730   0.000  1.00 10.00           C
ATOM     27  C   LYS A   4      11.630   6.560   0.000  1.00 10.00           C
ATOM     28  O   LYS A   4      12.160   5.450   0.000  1.00 10.00           O
ATOM     29  OXT LYS A   4      12.250   7.640   0.000  1.00 10.00           O
ATOM     30  CB  LYS A   4       9.620   7.580   1.180  1.00 10.00           C
ATOM     31  CG  LYS A   4      10.180   8.990   1.220  1.00 10.00           C
ATOM     32  CD  LYS A   4       9.680   9.840   2.390  1.00 10.00           C
ATOM     33  CE  LYS A   4      10.240  11.250   2.430  1.00 10.00           C
ATOM     34  NZ  LYS A   4       9.760  12.060   3.570  1.00 10.00           N
HETATM   35 ZN    ZN A 201      14.000   4.000   0.000  1.00 10.00          ZN
HETATM   36  O1  ACT A 202      16.000   4.000   0.000  1.00 10.00           O
HETATM   37  C1  ACT A 202      17.200   4.000   0.000  1.00 10.00           C
HETATM   38  C2  ACT A 202      18.000   5.250   0.000  1.00 10.00           C
HETATM   39  O2  ACT A 202      17.800   2.900   0.000  1.00 10.00           O
END
"""

with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    pdb_in = tmp_path / "mini_receptor.pdb"
    pdb_in.write_text(SAMPLE_PDB, encoding="utf-8")

    res = plugin.run({"receptor_pdb": str(pdb_in)}, tmp_path / "out")
    pdbqt_out = Path(res["receptor_pdbqt"])
    check("output .pdbqt created", pdbqt_out.exists() and pdbqt_out.stat().st_size > 0)

    raw_text = pdbqt_out.read_text(encoding="utf-8")
    check("no rigid ligand torsion tags in receptor PDBQT",
          not any(tag in raw_text for tag in ("ROOT", "BRANCH", "ENDBRANCH", "TORSDOF")))

    rows = parse_pdbqt_records(pdbqt_out)
    check("nonpolar HB1 stripped from ALA", not any(r["name"] == "HB1" for r in rows))
    check("all hydrogens typed as polar HD",
          all(r["ad_type"] == "HD" for r in rows if str(r["name"]).startswith("H")))
    check("all coordinates and charges finite",
          all(math.isfinite(float(r["x"])) and math.isfinite(float(r["charge"])) for r in rows))

    # Serial numbers sequential 1..N
    check("serials sequential 1..N", [r["serial"] for r in rows] == list(range(1, len(rows) + 1)))

    # Residue-level checks
    ala = [r for r in rows if r["resseq"] == 1]
    check("N-terminal ALA has H1, H2, H3 (-NH3+)",
          {"H1", "H2", "H3"} <= {r["name"] for r in ala})

    his = [r for r in rows if r["resseq"] == 2]
    his_by_name = {r["name"]: r for r in his}
    check("HIS backbone amide H added", "H" in his_by_name and his_by_name["H"]["ad_type"] == "HD")
    check("HIS aromatic carbons typed as A",
          all(his_by_name[c]["ad_type"] == "A" for c in ("CG", "CD2", "CE1")))
    check("HIS ND1 is acceptor NA and NE2 carries HE2",
          his_by_name["ND1"]["ad_type"] == "NA" and "HE2" in his_by_name)

    asp = [r for r in rows if r["resseq"] == 3]
    asp_by_name = {r["name"]: r for r in asp}
    check("ASP carboxylate oxygens typed as OA with no sidechain HD",
          asp_by_name["OD1"]["ad_type"] == "OA"
          and asp_by_name["OD2"]["ad_type"] == "OA"
          and not any(r["name"] == "HD2" for r in asp))

    lys = [r for r in rows if r["resseq"] == 4]
    lys_by_name = {r["name"]: r for r in lys}
    check("LYS ammonium carries HZ1, HZ2, HZ3",
          {"HZ1", "HZ2", "HZ3"} <= set(lys_by_name))
    check("C-terminal OXT preserved as OA", lys_by_name["OXT"]["ad_type"] == "OA")

    # Option B HETATM checks (Zn ion + acetate cofactor)
    zn = [r for r in rows if r["resname"] == "ZN"]
    check("HETATM Zn ion preserved with +2.0 charge",
          len(zn) == 1 and zn[0]["ad_type"] == "Zn" and abs(float(zn[0]["charge"]) - 2.0) < 1e-3)

    act = [r for r in rows if r["resname"] == "ACT"]
    check("HETATM cofactor processed without nonpolar methyl H",
          len(act) >= 4 and all(r["ad_type"] != "H" for r in act))

    # Bond length check for placed amide H on HIS (~1.01 A from N)
    n_xyz = (float(his_by_name["N"]["x"]), float(his_by_name["N"]["y"]), float(his_by_name["N"]["z"]))
    h_xyz = (float(his_by_name["H"]["x"]), float(his_by_name["H"]["y"]), float(his_by_name["H"]["z"]))
    nh_dist = math.dist(n_xyz, h_xyz)
    check("amide N-H bond length ~1.01 A", abs(nh_dist - 1.01) < 0.02, f"{nh_dist:.3f} A")

    # Empty PDB error check
    empty_pdb = tmp_path / "empty.pdb"
    empty_pdb.write_text("END\n", encoding="utf-8")
    try:
        prepare_receptor_pdbqt(empty_pdb, tmp_path / "empty.pdbqt")
        check("empty PDB raises ValueError", False)
    except ValueError:
        check("empty PDB raises ValueError", True)

print()
print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
raise SystemExit(1 if failures else 0)
