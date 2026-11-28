"""Offline checks for stereoisomer enumeration, pure-Python PDBQT prep, and docking.

Run inside the ligentry env:  python scripts/test_stereo.py
Uses real RDKit + pure-Python ligand prep; Vina, Uni-Dock, and receptor prep are faked, so no network is needed.
"""
from __future__ import annotations

import csv
import tempfile
import zlib
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

import ligentry.workflows.docking as docking
from ligentry.plugins.ligand_prep import enumerate_isomers, mol_to_pdbqt_str

RDLogger.DisableLog("rdApp.warning")

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(("PASS  " if condition else "FAIL  ") + label + (f"   {detail}" if detail else ""))
    if not condition:
        failures.append(label)


# ---- Pure-Python PDBQT (no Meeko) sanity check ------------------------------
_m = Chem.AddHs(Chem.MolFromSmiles("CC(O)CN"))
AllChem.EmbedMolecule(_m, AllChem.ETKDGv3())
_pdbqt_sample = mol_to_pdbqt_str(_m)
check(
    "pure-Python ligand PDBQT has ROOT, ENDROOT, and TORSDOF",
    "ROOT\n" in _pdbqt_sample and "ENDROOT\n" in _pdbqt_sample and "TORSDOF " in _pdbqt_sample,
)
check(
    "ENDROOT precedes BRANCH and TORSDOF follows ENDBRANCH",
    _pdbqt_sample.index("ENDROOT\n") < _pdbqt_sample.index("BRANCH ")
    and _pdbqt_sample.rindex("ENDBRANCH ") < _pdbqt_sample.index("TORSDOF "),
)
check(
    "pure-Python ligand PDBQT keeps HD and omits nonpolar H",
    any(line.endswith(" HD") for line in _pdbqt_sample.splitlines())
    and not any(line.endswith(" H") for line in _pdbqt_sample.splitlines()),
)

# ---- enumerate_isomers ---------------------------------------------------------
isos, info = enumerate_isomers("CC(O)C(N)C(=O)O")  # 2 unspecified centres
check("2 centres -> 4 isomers", len(isos) == 4 and not info["sampled"], str(info))
check("isomers are unique", len(set(isos)) == len(isos))

spec = "C[C@H](O)C(=O)O"
isos, info = enumerate_isomers(spec)
check("fully specified -> unchanged, 1 isomer", isos == [spec] and info["n_unspecified"] == 0)

isos, info = enumerate_isomers("CC(O)C(N)C(O)C(N)C(=O)O")  # 4 centres -> 16 possible
check("4 centres capped at 8, sampled", len(isos) == 8 and info["sampled"], str(info))
again, _ = enumerate_isomers("CC(O)C(N)C(O)C(N)C(=O)O")
check("sampling reproducible for same seed", isos == again)
more, info = enumerate_isomers("CC(O)C(N)C(O)C(N)C(=O)O", max_isomers=0)
check("max_isomers=0 -> all 16", len(more) == 16 and not info["sampled"])

isos, info = enumerate_isomers("CC(O)C(N)C(=O)O.[Na+].[Cl-]")
check("salts stripped before counting", len(isos) == 4 and all("." not in s for s in isos))

isos, info = enumerate_isomers("C[C@H](O)C(N)C")  # 1 specified + 1 unspecified
check(
    "specified centre kept, only the other varied",
    len(isos) == 2 and all("@" in s for s in isos) and len(set(isos)) == 2,
    str(isos),
)

isos, info = enumerate_isomers("CC=CC")
check("unspecified C=C -> E and Z", len(isos) == 2, str(isos))

try:
    enumerate_isomers("not a smiles")
    check("invalid SMILES raises ValueError", False)
except ValueError:
    check("invalid SMILES raises ValueError", True)

# ---- run_docking with fake receptor & docking engines ------------------------
vina_calls: list[str] = []


class FakeReceptor:
    def __init__(self, pdbqt_path: Path) -> None:
        self.pdbqt_path = pdbqt_path

    def run(self, inputs, workdir):
        self.pdbqt_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.pdbqt_path.exists():
            self.pdbqt_path.write_text("REMARK fake receptor\nEND\n", encoding="utf-8")
        return {"receptor_pdbqt": str(self.pdbqt_path)}


class FakeDocker:
    def run(self, inputs, workdir):
        score = -5.0 - (zlib.crc32(str(inputs).encode()) % 1000) / 100.0
        if "out_pdbqt" in inputs:
            out = Path(inputs["out_pdbqt"])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(f"SCORE {score}\n", encoding="utf-8")
            vina_calls.append(out.name)
            return {"score": score, "poses_pdbqt": str(out)}

        out_dir = Path(inputs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, dict] = {}
        for lig_p in inputs.get("ligand_pdbqts", []):
            lp = Path(lig_p)
            out_p = out_dir / f"{lp.stem}_out.pdbqt"
            out_p.write_text(f"SCORE {score}\n", encoding="utf-8")
            vina_calls.append(lp.name)
            results[str(lp.resolve())] = {"score": score, "poses_pdbqt": str(out_p)}
        return {"results": results}


_real_get_plugin = docking.get_plugin


def make_fake_get_plugin(rec_pdbqt: Path):
    fake_rec = FakeReceptor(rec_pdbqt)
    fake_dock = FakeDocker()

    def fake_get_plugin(name):
        if name == "receptor_prep":
            return fake_rec
        if name in ("vina", "unidock"):
            return fake_dock
        return _real_get_plugin(name)

    return fake_get_plugin


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    (tmp_path / "rec.pdb").write_text("END\n", encoding="utf-8")
    docking.get_plugin = make_fake_get_plugin(tmp_path / "fake_receptor.pdbqt")
    docking.download_pdb = lambda pdb_id, out_dir: tmp_path / "rec.pdb"
    docking.extract_pocket = lambda *a, **k: SimpleNamespace(
        receptor_pdb=tmp_path / "rec.pdb",
        ligand_resname="LIG",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
    )

    ligands = [
        ("two_centres", "CC(O)C(N)C(=O)O"),       # 4 isomers
        ("specified", "C[C@H](O)C(=O)O"),         # 1
        ("salt", "CC(O)C(N)C(=O)O.[Na+].[Cl-]"),  # 4
        ("bad", "not a smiles"),                  # fails
    ]

    vina_calls.clear()
    out = tmp_path / "run_on"
    rows = docking.run_docking("1ABC", ligands, out, enumerate_stereo=True, engine="vina")
    by_name = {r["name"]: r for r in rows}
    check("enumeration on: 4 + 1 + 4 Vina calls", len(vina_calls) == 9, str(len(vina_calls)))
    check(
        "n_isomers recorded",
        [by_name[n]["n_isomers"] for n in ("two_centres", "specified", "salt")] == [4, 1, 4],
    )
    check("bad SMILES recorded as failed", by_name["bad"]["status"].startswith("failed"))
    check("failed ligand ranked last", rows[-1]["name"] == "bad")

    for name in ("two_centres", "salt", "specified"):
        pose = out / "poses" / f"{name}.pdbqt"
        ok = (
            pose.exists()
            and round(float(pose.read_text().split()[1]), 3) == by_name[name]["vina_score_kcal_mol"]
        )
        check(f"{name}: poses/<name>.pdbqt is the best isomer's pose", ok)
    check("no leftover __iso files", not list((out / "poses").glob("*__iso*")))

    with open(out / "results.csv") as fh:
        csv_rows = list(csv.DictReader(fh))
    check("results.csv has isomer columns", {"best_isomer_smiles", "n_isomers"} <= set(csv_rows[0]))

    vina_calls.clear()
    off = tmp_path / "run_off"
    rows_off = docking.run_docking("1ABC", ligands, off, enumerate_stereo=False, engine="vina")
    check(
        "enumeration off: one Vina call per valid ligand",
        len(vina_calls) == 3,
        str(len(vina_calls)),
    )
    check(
        "enumeration off: pose written directly, n_isomers=1",
        (off / "poses" / "two_centres.pdbqt").exists() and all(r["n_isomers"] == 1 for r in rows_off),
    )

    # ---- Stop callback ----
    good = ligands[:3]  # two_centres (4 isomers), specified (1), salt (4)
    vina_calls.clear()
    rows_now = docking.run_docking(
        "1ABC", good, tmp_path / "stop_now", should_stop=lambda: True, engine="vina"
    )
    check("stop before start: no rows, no Vina calls", rows_now == [] and not vina_calls)
    with open(tmp_path / "stop_now" / "results.csv") as fh:
        check(
            "stop before start: results.csv still written (header only)",
            list(csv.DictReader(fh)) == [],
        )

    vina_calls.clear()
    rows_mid = docking.run_docking(
        "1ABC", good, tmp_path / "stop_mid", should_stop=lambda: len(vina_calls) >= 2, engine="vina"
    )
    check(
        "stop mid-ligand: 2 Vina calls, 1 partial row",
        len(vina_calls) == 2 and len(rows_mid) == 1,
        str(rows_mid),
    )
    check(
        "stop mid-ligand: status says stopped 2/4",
        rows_mid[0]["status"] == "ok (stopped: 2/4 isomers docked)",
    )
    check(
        "stop mid-ligand: pose kept, no __iso leftovers",
        (tmp_path / "stop_mid" / "poses" / "two_centres.pdbqt").exists()
        and not list((tmp_path / "stop_mid" / "poses").glob("*__iso*")),
    )

    vina_calls.clear()
    rows_between = docking.run_docking(
        "1ABC", good, tmp_path / "stop_between", should_stop=lambda: len(vina_calls) >= 4, engine="vina"
    )
    check(
        "stop between ligands: first ligand complete, rest skipped",
        [r["name"] for r in rows_between] == ["two_centres"] and rows_between[0]["status"] == "ok",
    )

print()
print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
raise SystemExit(1 if failures else 0)
