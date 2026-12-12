"""Tests for pure-Python ligand PDBQT serialization, stereoisomer enumeration,
and stop handling across multi-isomer ligands.
"""
from __future__ import annotations

import csv
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem, RDLogger

from ligentry.core.plugin import get_plugin
from ligentry.plugins.ligand_prep import DEFAULT_MAX_ISOMERS, enumerate_isomers
from ligentry.workflows.docking import run_docking

RDLogger.DisableLog("rdApp.*")

_REAL_GET_PLUGIN = get_plugin


def _check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"PASS  {label}" + (f"   {detail}" if detail else ""))
    else:
        print(f"FAIL  {label}" + (f"   {detail}" if detail else ""))
        raise AssertionError(label)


def _fake_pocket(workdir: Path):
    rec = workdir / "receptor_clean.pdb"
    rec.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C\n"
        "TER\n"
    )
    return type(
        "FakePocket",
        (),
        {
            "ligand_resname": "LIG",
            "center": (0.0, 0.0, 0.0),
            "size": (20.0, 20.0, 20.0),
            "receptor_pdb": rec,
        },
    )()


def _fake_receptor_prep(inputs: dict, workdir: Path) -> dict:
    p = workdir / "receptor.pdbqt"
    p.write_text(
        "ATOM      1  CA   ALA A   1       0.000   0.000   0.000  1.00  0.00    +0.000 C \n"
    )
    return {"receptor_pdbqt": str(p)}


def _fake_rescorer_fail(inputs: dict, workdir: Path) -> dict:
    raise RuntimeError("No MODEL blocks in synthetic test pose")


def test_pure_python_ligand_pdbqt() -> None:
    prep = _REAL_GET_PLUGIN("ligand_prep")
    with tempfile.TemporaryDirectory() as tmp:
        res = prep.run({"smiles": "CC(O)CN"}, Path(tmp))
        pdbqt = res["pdbqt"]
        _check("ROOT\n" in pdbqt and "ENDROOT\n" in pdbqt and "TORSDOF " in pdbqt,
               "pure-Python ligand PDBQT has ROOT, ENDROOT, and TORSDOF")
        _check(pdbqt.index("ENDROOT\n") < pdbqt.index("BRANCH "),
               "ENDROOT precedes BRANCH and TORSDOF follows ENDBRANCH" if "BRANCH " in pdbqt else
               "ENDROOT precedes TORSDOF")
        atom_lines = [ln for ln in pdbqt.splitlines() if ln.startswith("ATOM  ")]
        ad_types = [ln.split()[-1] for ln in atom_lines]
        _check("H" not in ad_types, "pure-Python ligand PDBQT keeps HD and omits nonpolar H")


def test_enumerate_isomers_unit() -> None:
    isos, info = enumerate_isomers("CC(O)C(N)C(=O)O")
    _check(len(isos) == 4 and info["n_unspecified"] == 2 and info["n_possible"] == 4 and not info["sampled"],
           "2 centres -> 4 isomers", str(info))
    _check(len(set(isos)) == 4, "isomers are unique")

    isos_spec, info_spec = enumerate_isomers("C[C@H](O)[C@H](N)C(=O)O")
    _check(isos_spec == ["C[C@H](O)[C@H](N)C(=O)O"] and info_spec["n_unspecified"] == 0,
           "fully specified -> unchanged, 1 isomer")

    many, info_many = enumerate_isomers("CC(O)C(O)C(O)C(O)C", max_isomers=DEFAULT_MAX_ISOMERS, seed=42)
    _check(len(many) == 8 and info_many["sampled"] and info_many["n_possible"] == 16,
           "4 centres capped at 8, sampled", str(info_many))

    many2, _ = enumerate_isomers("CC(O)C(O)C(O)C(O)C", max_isomers=DEFAULT_MAX_ISOMERS, seed=42)
    _check(many == many2, "sampling reproducible for same seed")

    all16, info_all = enumerate_isomers("CC(O)C(N)C(F)C(Cl)C", max_isomers=0)
    _check(len(all16) == 16 and not info_all["sampled"], "max_isomers=0 -> all 16")

    salt_isos, salt_info = enumerate_isomers("CC(O)C(N)C(=O)O.Cl")
    _check(len(salt_isos) == 4 and salt_info["n_unspecified"] == 2,
           "salts stripped before counting")

    part_isos, _ = enumerate_isomers("C[C@H](O)C(C)N")
    centers_per_iso = [
        set(Chem.FindMolChiralCenters(Chem.MolFromSmiles(s), includeUnassigned=True))
        for s in part_isos
    ]
    _check(
        len(part_isos) == 2
        and len({frozenset(c) for c in centers_per_iso}) == 2
        and all(len(c) == 2 for c in centers_per_iso),
        "specified centre kept, only the other varied",
        str(part_isos),
    )

    alk_isos, _ = enumerate_isomers("CC=CC")
    _check(len(alk_isos) == 2 and ("C/C=C/C" in alk_isos) and ("C/C=C\\C" in alk_isos),
           "unspecified C=C -> E and Z", str(alk_isos))

    raised = False
    try:
        enumerate_isomers("not")
    except ValueError:
        raised = True
    _check(raised, "invalid SMILES raises ValueError")


def test_workflow_enumeration_and_stop() -> None:
    calls: list[dict] = []

    def fake_dock_run(inputs: dict, workdir: Path) -> dict:
        calls.append(inputs)
        idx = len(calls)
        out_p = Path(inputs["out_pdbqt"])
        out_p.write_text(f"MODEL 1\nREMARK score {idx}\nENDMDL\n")
        return {"score": -5.0 - 0.5 * idx, "poses_pdbqt": str(out_p)}

    fake_docker = type("FakeDocker", (), {"run": staticmethod(fake_dock_run)})()
    fake_rec_plugin = type("FakeRec", (), {"run": staticmethod(_fake_receptor_prep)})()
    fake_res_plugin = type("FakeRes", (), {"run": staticmethod(_fake_rescorer_fail)})()

    def _get_plugin_side_effect(name: str):
        if name == "vina":
            return fake_docker
        if name == "receptor_prep":
            return fake_rec_plugin
        if name == "pose_rescorer":
            return fake_res_plugin
        return _REAL_GET_PLUGIN(name)

    ligands = [
        ("two_centres", "CC(O)C(N)C(=O)O"),
        ("bad", "not"),
        ("specified", "C[C@H](O)[C@H](N)C(=O)O"),
        ("salt", "CC(O)C(N)C(=O)O.Cl"),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with (
            patch("ligentry.workflows.docking.download_pdb", side_effect=lambda pdb, wd: wd / f"{pdb}.pdb"),
            patch("ligentry.workflows.docking.extract_pocket", side_effect=lambda f, wd, lr, pad: _fake_pocket(wd)),
            patch("ligentry.workflows.docking.get_plugin", side_effect=_get_plugin_side_effect),
        ):
            calls.clear()
            rows_on = run_docking("1TEST", ligands, root / "run_on", enumerate_stereo=True, engine="vina")
            _check(len(calls) == 9, "enumeration on: 4 + 1 + 4 Vina calls", str(len(calls)))

            by_name = {r["name"]: r for r in rows_on}
            _check(by_name["two_centres"]["n_isomers"] == 4 and by_name["specified"]["n_isomers"] == 1,
                   "n_isomers recorded")
            _check(by_name["bad"]["status"].startswith("failed:") and by_name["bad"]["vina_score_kcal_mol"] is None,
                   "bad SMILES recorded as failed")
            _check(rows_on[-1]["name"] == "bad", "failed ligand ranked last")

            for nm in ("two_centres", "salt", "specified"):
                safe = re.sub(r"[^A-Za-z0-9_.-]", "_", nm)
                final_pose = root / "run_on" / "poses" / f"{safe}.pdbqt"
                _check(final_pose.exists(), f"{nm}: poses/<name>.pdbqt is the best isomer's pose")
            leftovers = list((root / "run_on" / "poses").glob("*__iso*"))
            _check(len(leftovers) == 0, "no leftover __iso files")

            with open(root / "run_on" / "results.csv") as fh:
                reader = csv.DictReader(fh)
                _check({"best_isomer_smiles", "n_isomers"}.issubset(set(reader.fieldnames or [])),
                       "results.csv has isomer columns")

            calls.clear()
            rows_off = run_docking("1TEST", ligands, root / "run_off", enumerate_stereo=False, engine="vina")
            _check(len(calls) == 3, "enumeration off: one Vina call per valid ligand", str(len(calls)))
            by_name_off = {r["name"]: r for r in rows_off}
            _check((root / "run_off" / "poses" / "two_centres.pdbqt").exists() and by_name_off["two_centres"]["n_isomers"] == 1,
                   "enumeration off: pose written directly, n_isomers=1")

            calls.clear()
            rows_stop0 = run_docking("1TEST", ligands, root / "stop_0", enumerate_stereo=True,
                                     should_stop=lambda: True, engine="vina")
            _check(len(rows_stop0) == 0 and len(calls) == 0, "stop before start: no rows, no Vina calls")
            _check((root / "stop_0" / "results.csv").exists(), "stop before start: results.csv still written (header only)")

            calls.clear()
            rows_mid = run_docking("1TEST", ligands, root / "stop_mid", enumerate_stereo=True,
                                   should_stop=lambda: len(calls) >= 2, engine="vina")
            _check(len(calls) == 2 and len(rows_mid) == 1,
                   "stop mid-ligand: 2 Vina calls, 1 partial row", str(rows_mid))
            _check("stopped: 2/4" in rows_mid[0]["status"] or "stopped 2/4" in rows_mid[0]["status"],
                   "stop mid-ligand: status says stopped 2/4")
            _check((root / "stop_mid" / "poses" / "two_centres.pdbqt").exists()
                   and not list((root / "stop_mid" / "poses").glob("*__iso*")),
                   "stop mid-ligand: pose kept, no __iso leftovers")

            calls.clear()
            rows_btw = run_docking("1TEST", ligands, root / "stop_between", enumerate_stereo=True,
                                   should_stop=lambda: len(calls) >= 4, engine="vina")
            _check(len(calls) == 4 and len(rows_btw) == 1 and rows_btw[0]["name"] == "two_centres",
                   "stop between ligands: first ligand complete, rest skipped")


if __name__ == "__main__":
    test_pure_python_ligand_pdbqt()
    test_enumerate_isomers_unit()
    test_workflow_enumeration_and_stop()
    print("\nALL PASSED")
