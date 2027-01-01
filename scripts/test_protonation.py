"""Tests for pH-dependent ligand protonation, tautomer enumeration,
and combined variant generation in pure Python + RDKit.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from rdkit import Chem, RDLogger

from ligentry.core.plugin import get_plugin
from ligentry.plugins.ligand_prep import (
    DEFAULT_PH,
    enumerate_ligand_variants,
    enumerate_tautomers,
    protonate_for_ph,
)

RDLogger.DisableLog("rdApp.*")


def _check(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"PASS  {label}" + (f"   {detail}" if detail else ""))
    else:
        print(f"FAIL  {label}" + (f"   {detail}" if detail else ""))
        raise AssertionError(label)


def _formal_charge(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    _check(mol is not None, f"parsed SMILES {smiles!r}")
    return sum(a.GetFormalCharge() for a in mol.GetAtoms())


def test_ph_protonation_rules() -> None:
    # Carboxylic acid (pKa ~ 4.5): deprotonated (-1) at pH 7.4, neutral (0) at pH 2.0
    acid_74 = protonate_for_ph("CC(=O)O", ph=7.4)
    acid_20 = protonate_for_ph("CC(=O)O", ph=2.0)
    _check(_formal_charge(acid_74) == -1 and "[O-]" in acid_74,
           "carboxylic acid deprotonated at pH 7.4", acid_74)
    _check(_formal_charge(acid_20) == 0 and "[O-]" not in acid_20,
           "carboxylic acid neutral at pH 2.0", acid_20)

    # Aliphatic amine (pKa ~ 9.8): protonated (+1) at pH 7.4, neutral (0) at pH 12.0
    amine_74 = protonate_for_ph("CCN", ph=7.4)
    amine_12 = protonate_for_ph("CCN", ph=12.0)
    _check(_formal_charge(amine_74) == 1 and "[NH3+]" in amine_74,
           "aliphatic amine protonated at pH 7.4", amine_74)
    _check(_formal_charge(amine_12) == 0 and "+" not in amine_12,
           "aliphatic amine neutral at pH 12.0", amine_12)

    # Zwitterion (glycine-like): -1 acid + +1 amine => net charge 0 at pH 7.4
    zwit_74 = protonate_for_ph("NCC(=O)O", ph=7.4)
    _check(_formal_charge(zwit_74) == 0 and "[NH3+]" in zwit_74 and "[O-]" in zwit_74,
           "amino acid forms zwitterion at pH 7.4", zwit_74)

    # Weakly basic / non-basic functional groups stay neutral at pH 7.4
    aniline_74 = protonate_for_ph("Nc1ccccc1", ph=7.4)
    amide_74 = protonate_for_ph("CC(=O)N", ph=7.4)
    phenol_74 = protonate_for_ph("Oc1ccccc1", ph=7.4)
    _check(_formal_charge(aniline_74) == 0, "aniline stays neutral at pH 7.4", aniline_74)
    _check(_formal_charge(amide_74) == 0, "amide stays neutral at pH 7.4", amide_74)
    _check(_formal_charge(phenol_74) == 0, "phenol stays neutral at pH 7.4", phenol_74)

    # Salt stripping + ph=None preservation
    salt_74 = protonate_for_ph("CC(=O)O.[Na+]", ph=7.4)
    _check("." not in salt_74 and _formal_charge(salt_74) == -1,
           "salt stripped before pH protonation", salt_74)

    preserved = protonate_for_ph("CC(=O)[O-]", ph=None)
    _check(preserved == "CC(=O)[O-]", "ph=None preserves input charge state", preserved)

    raised = False
    try:
        protonate_for_ph("not_a_smiles", ph=DEFAULT_PH)
    except ValueError:
        raised = True
    _check(raised, "invalid SMILES raises ValueError")


def test_tautomers_and_variants() -> None:
    tauts = enumerate_tautomers("Cc1ccccc1O", max_tautomers=4, ph=None)
    _check(len(tauts) >= 2 and len(set(tauts)) == len(tauts),
           "tautomer enumeration returns unique tautomers", str(tauts))

    tauts_ph = enumerate_tautomers("O=C(O)c1ccncc1", max_tautomers=4, ph=7.4)
    _check(len(tauts_ph) >= 1 and all(_formal_charge(s) == -1 for s in tauts_ph),
           "tautomers protonated/deprotonated for target pH", str(tauts_ph))

    capped, info = enumerate_ligand_variants(
        "CC(O)C(N)C(=O)O",
        ph=7.4,
        use_tautomers=True,
        max_tautomers=3,
        enumerate_stereo=True,
        max_isomers=5,
        seed=42,
    )
    _check(len(capped) == 5 and len(set(capped)) == 5 and info["sampled"],
           "combined variants are unique and capped to max_isomers", str(info))

    no_stereo, info_ns = enumerate_ligand_variants(
        "CC(O)C(N)C(=O)O",
        ph=7.4,
        use_tautomers=False,
        enumerate_stereo=False,
        max_isomers=8,
    )
    _check(len(no_stereo) == 1 and info_ns["n_returned"] == 1 and not info_ns["sampled"],
           "enumerate_stereo=False yields single pH-adjusted state", str(no_stereo))


def test_ligand_prep_plugin_ph() -> None:
    prep = get_plugin("ligand_prep")
    with tempfile.TemporaryDirectory() as tmp:
        res = prep.run({"smiles": "CCN", "ph": 7.4}, Path(tmp))
        _check("pdbqt" in res and "ROOT\n" in res["pdbqt"] and "TORSDOF " in res["pdbqt"],
               "LigandPrep.run with ph=7.4 produces valid PDBQT")
        _check(res.get("smiles") == "CC[NH3+]",
               "LigandPrep.run returns protonated SMILES", str(res.get("smiles")))


if __name__ == "__main__":
    test_ph_protonation_rules()
    test_tautomers_and_variants()
    test_ligand_prep_plugin_ph()
    print("\nALL PASSED")
