"""Ligand preparation (SMILES -> 3D -> PDBQT) using pure Python + RDKit."""
from __future__ import annotations

import math
import random
from collections import deque
from pathlib import Path
from typing import Any

from ligentry.core.plugin import Plugin, register

EMBED_SEEDS = (42, 7, 123, 2024, 99)

DEFAULT_MAX_ISOMERS = 8


def enumerate_isomers(
    smiles: str, max_isomers: int = DEFAULT_MAX_ISOMERS, seed: int = 42
) -> tuple[list[str], dict[str, Any]]:
    """Expand unspecified stereocentres / double bonds into explicit stereoisomers.

    Returns (isomer_smiles, info). Only elements that are *unspecified* in the
    input are varied; anything already specified is kept as given.

    - Salts are stripped first (largest fragment), so counterions never count.
    - If the molecule has no unspecified stereo, the input SMILES is returned
      unchanged as the single isomer.
    - If 2**n_unspecified exceeds `max_isomers`, a random sample of `max_isomers`
      is taken (reproducible for a given `seed`) and info["sampled"] is True.
    - max_isomers <= 0 means no cap (use with care: the count doubles per centre).

    info keys: n_unspecified, n_possible, n_returned, sampled.
    Raises ValueError if RDKit cannot parse the SMILES.
    """
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        StereoEnumerationOptions,
    )
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse SMILES")
    mol = rdMolStandardize.LargestFragmentChooser().choose(mol)

    n_unspecified = sum(
        1
        for si in Chem.FindPotentialStereo(mol)
        if si.specified == Chem.StereoSpecified.Unspecified
    )
    n_possible = 2**n_unspecified
    info: dict[str, Any] = {
        "n_unspecified": n_unspecified,
        "n_possible": n_possible,
        "n_returned": 1,
        "sampled": False,
    }
    if n_unspecified == 0:
        return [smiles], info

    cap = max(int(max_isomers), 0)
    info["sampled"] = cap > 0 and n_possible > cap

    def _enumerate(rand) -> list[str]:
        opts = StereoEnumerationOptions(
            tryEmbedding=False,
            onlyUnassigned=True,
            unique=True,
            maxIsomers=cap,
            rand=rand,
        )
        out: list[str] = []
        for iso in EnumerateStereoisomers(mol, options=opts):
            smi = Chem.MolToSmiles(iso)
            if smi not in out:
                out.append(smi)
        return out

    try:
        isomers = _enumerate(random.Random(seed) if info["sampled"] else None)
    except (TypeError, AttributeError):
        isomers = _enumerate(None)

    info["n_returned"] = len(isomers)
    return isomers, info


def _ligand_ad_type(atom) -> str:
    """Map an RDKit atom (in a hydrogen-added 3D molecule) to an AutoDock4/Vina atom type."""
    sym = atom.GetSymbol()
    if sym == "H":
        nbrs = atom.GetNeighbors()
        if nbrs and nbrs[0].GetAtomicNum() in (7, 8, 15, 16):
            return "HD"
        return "H"
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "N":
        if atom.GetFormalCharge() > 0:
            return "N"
        return "NA"
    if sym == "O":
        return "OA"
    if sym == "S":
        return "SA" if atom.GetFormalCharge() <= 0 else "S"
    if sym in {"F", "Cl", "Br", "I", "P"}:
        return sym
    return sym[:2]


def _compute_folded_charges(mol_h) -> dict[int, float]:
    """Compute Gasteiger partial charges and fold nonpolar C-H charges into parent C."""
    from rdkit.Chem import AllChem

    try:
        AllChem.ComputeGasteigerCharges(mol_h)
    except Exception:
        pass

    charges: dict[int, float] = {}
    for atom in mol_h.GetAtoms():
        idx = atom.GetIdx()
        try:
            q = float(atom.GetProp("_GasteigerCharge"))
            if not math.isfinite(q):
                q = 0.0
        except Exception:
            q = 0.0
        charges[idx] = q

    for atom in mol_h.GetAtoms():
        if atom.GetSymbol() == "H":
            nbrs = atom.GetNeighbors()
            if nbrs and nbrs[0].GetAtomicNum() == 6:
                parent_idx = nbrs[0].GetIdx()
                charges[parent_idx] = charges.get(parent_idx, 0.0) + charges[atom.GetIdx()]

    return charges


def _is_rotatable_bond(mol_h, bond, kept_set: set[int]) -> bool:
    """Return True if `bond` is a rotatable single torsion in Vina/Uni-Dock PDBQT."""
    if abs(bond.GetBondTypeAsDouble() - 1.0) > 1e-3 or bond.IsInRing():
        return False

    u = bond.GetBeginAtomIdx()
    v = bond.GetEndAtomIdx()
    if u not in kept_set or v not in kept_set:
        return False

    au = mol_h.GetAtomWithIdx(u)
    av = mol_h.GetAtomWithIdx(v)
    if au.GetAtomicNum() <= 1 or av.GetAtomicNum() <= 1:
        return False

    u_other = [n.GetIdx() for n in au.GetNeighbors() if n.GetIdx() != v and n.GetIdx() in kept_set]
    v_other = [n.GetIdx() for n in av.GetNeighbors() if n.GetIdx() != u and n.GetIdx() in kept_set]
    if not u_other or not v_other:
        return False

    # Exclude rigid amide C(=O)-N bonds
    for c_atom, n_atom in ((au, av), (av, au)):
        if c_atom.GetAtomicNum() == 6 and n_atom.GetAtomicNum() == 7:
            for b in c_atom.GetBonds():
                other_idx = b.GetOtherAtomIdx(c_atom.GetIdx())
                if (
                    abs(b.GetBondTypeAsDouble() - 2.0) < 1e-3
                    and mol_h.GetAtomWithIdx(other_idx).GetAtomicNum() == 8
                ):
                    return False

    return True


def _pick_root_atom(heavy_kept: list[int], adj: dict[int, list[tuple[int, bool]]]) -> int:
    """Select the heavy atom with minimum graph eccentricity (central rigid anchor)."""
    if len(heavy_kept) == 1:
        return heavy_kept[0]

    heavy_set = set(heavy_kept)
    best_root = heavy_kept[0]
    best_ecc = float("inf")

    for start in heavy_kept:
        dist = {start: 0}
        q = deque([start])
        while q:
            curr = q.popleft()
            for nxt, _ in adj[curr]:
                if nxt in heavy_set and nxt not in dist:
                    dist[nxt] = dist[curr] + 1
                    q.append(nxt)
        ecc = max(dist.values()) if dist else 0
        if ecc < best_ecc:
            best_ecc = ecc
            best_root = start

    return best_root


def _format_pdbqt_atom(
    serial: int,
    atom_name: str,
    resname: str,
    coord: tuple[float, float, float],
    charge: float,
    ad_type: str,
) -> str:
    name_fmt = f" {atom_name:<3s}" if len(atom_name) < 4 else f"{atom_name[:4]:<4s}"
    return (
        f"ATOM  {serial:5d} {name_fmt} {resname:>3s} A   1    "
        f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
        f"  1.00  0.00    {charge:+6.3f} {ad_type:<2s}\n"
    )


def mol_to_pdbqt_str(mol_h, conf_id: int = 0, resname: str = "LIG") -> str:
    """Serialize a 3D hydrogen-added RDKit Mol into a Vina/Uni-Dock PDBQT string."""
    if mol_h.GetNumConformers() == 0:
        raise ValueError("Molecule has no 3D conformer")

    conf = mol_h.GetConformer(conf_id)
    charges = _compute_folded_charges(mol_h)

    kept_indices: list[int] = []
    ad_types: dict[int, str] = {}
    for atom in mol_h.GetAtoms():
        idx = atom.GetIdx()
        adt = _ligand_ad_type(atom)
        if adt == "H":
            continue
        kept_indices.append(idx)
        ad_types[idx] = adt

    if not kept_indices:
        raise ValueError("No dockable atoms remaining after filtering nonpolar hydrogens")

    kept_set = set(kept_indices)
    heavy_kept = [idx for idx in kept_indices if mol_h.GetAtomWithIdx(idx).GetAtomicNum() > 1]
    if not heavy_kept:
        heavy_kept = kept_indices

    coords: dict[int, tuple[float, float, float]] = {
        idx: (
            float(conf.GetAtomPosition(idx).x),
            float(conf.GetAtomPosition(idx).y),
            float(conf.GetAtomPosition(idx).z),
        )
        for idx in kept_indices
    }

    adj: dict[int, list[tuple[int, bool]]] = {idx: [] for idx in kept_indices}
    for bond in mol_h.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        if u not in kept_set or v not in kept_set:
            continue
        rot = _is_rotatable_bond(mol_h, bond, kept_set)
        adj[u].append((v, rot))
        adj[v].append((u, rot))

    root_idx = _pick_root_atom(heavy_kept, adj)

    # Strict DFS pre-order tree emission:
    # 1. Emit all rigid atoms reachable from root_idx without crossing a rotatable edge
    #    inside ROOT ... ENDROOT.
    # 2. For every rotatable edge (parent -> child) leaving a rigid fragment, emit:
    #       BRANCH <parent_serial> <child_serial>
    #       <ATOM for child_serial + its rigid atoms + nested rotatable branches>
    #       ENDBRANCH <parent_serial> <child_serial>
    visited: set[int] = set()
    serial_of: dict[int, int] = {}
    next_serial = 1
    body_lines: list[str] = []
    torsdof = 0

    def atom_line(idx: int) -> str:
        nonlocal next_serial
        s = next_serial
        next_serial += 1
        serial_of[idx] = s
        sym = mol_h.GetAtomWithIdx(idx).GetSymbol().upper()
        lbl = f"{sym[:2]}{s}"[:4]
        return _format_pdbqt_atom(
            serial=s,
            atom_name=lbl,
            resname=resname,
            coord=coords[idx],
            charge=charges.get(idx, 0.0),
            ad_type=ad_types[idx],
        )

    def walk_rigid_fragment(start_idx: int, out_lines: list[str]) -> list[tuple[int, int]]:
        """Visit rigid-connected atoms from `start_idx` and return rotatable (parent, child) edges."""
        visited.add(start_idx)
        out_lines.append(atom_line(start_idx))
        rotatable_edges: list[tuple[int, int]] = []

        # First collect rigid neighbors in DFS order so the whole rigid cluster stays contiguous
        rigid_nbrs: list[int] = []
        for nxt, rot in adj[start_idx]:
            if nxt in visited:
                continue
            if rot:
                rotatable_edges.append((start_idx, nxt))
            else:
                rigid_nbrs.append(nxt)

        for r_nxt in rigid_nbrs:
            if r_nxt not in visited:
                rotatable_edges.extend(walk_rigid_fragment(r_nxt, out_lines))

        return rotatable_edges

    def emit_rotatable_edge(parent_idx: int, child_idx: int) -> None:
        nonlocal torsdof
        if child_idx in visited:
            return
        p_serial = serial_of[parent_idx]
        # Pre-allocate child serial as the very next atom emitted inside this BRANCH
        c_serial = next_serial
        torsdof += 1
        body_lines.append(f"BRANCH {p_serial:4d} {c_serial:4d}\n")
        sub_edges = walk_rigid_fragment(child_idx, body_lines)
        for sp, sc in sub_edges:
            emit_rotatable_edge(sp, sc)
        body_lines.append(f"ENDBRANCH {p_serial:4d} {c_serial:4d}\n")

    root_lines: list[str] = ["ROOT\n"]
    top_edges = walk_rigid_fragment(root_idx, root_lines)
    root_lines.append("ENDROOT\n")

    for p_idx, c_idx in top_edges:
        emit_rotatable_edge(p_idx, c_idx)

    # Handle any disconnected component if present
    for idx in kept_indices:
        if idx not in visited:
            extra_edges = walk_rigid_fragment(idx, body_lines)
            for ep, ec in extra_edges:
                emit_rotatable_edge(ep, ec)

    return "".join(root_lines) + "".join(body_lines) + f"TORSDOF {torsdof}\n"


@register
class LigandPrep(Plugin):
    name = "ligand_prep"
    description = "SMILES -> protonated 3D conformer -> PDBQT string (pure Python + RDKit)"
    required_packages = ("rdkit",)

    def run(self, inputs: dict[str, Any], workdir: Path) -> dict[str, Any]:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.Chem.MolStandardize import rdMolStandardize

        smiles = inputs["smiles"]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("RDKit could not parse SMILES")

        mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = Chem.AddHs(mol)

        seeds = EMBED_SEEDS
        if "seed" in inputs:
            first = int(inputs["seed"])
            seeds = (first,) + tuple(s for s in EMBED_SEEDS if s != first)

        embedded = False
        for seed in seeds:
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.useRandomCoords = True
            if AllChem.EmbedMolecule(mol, params) == 0:
                embedded = True
                break
        if not embedded:
            raise ValueError(f"3D embedding failed after {len(seeds)} attempts")

        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
        except Exception:
            pass

        pdbqt = mol_to_pdbqt_str(mol, conf_id=0)
        return {"pdbqt": pdbqt}
