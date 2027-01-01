"""Optional post-docking pose refinement using OpenMM restrained minimization."""
from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

from ligentry.core.plugin import Plugin, register

log = logging.getLogger("ligentry.openmm_refiner")


def _split_models(text: str) -> tuple[list[str], list[str]]:
    """Split multi-MODEL PDBQT text into (header_or_preamble, model_blocks)."""
    models: list[str] = []
    cur: list[str] = []
    in_model = False
    for line in text.splitlines():
        if line.startswith("MODEL"):
            in_model = True
            cur = [line]
        elif line.startswith("ENDMDL"):
            cur.append(line)
            models.append("\n".join(cur))
            cur = []
            in_model = False
        elif in_model:
            cur.append(line)
    if cur:
        models.append("\n".join(cur))
    if not models and text.strip():
        models = [text.strip()]
    return [], models


def _extract_coords(block: str) -> list[tuple[int, float, float, float]]:
    coords: list[tuple[int, float, float, float]] = []
    idx = 0
    for line in block.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            coords.append((idx, x, y, z))
            idx += 1
    return coords


def _replace_coords(block: str, new_xyz: list[tuple[float, float, float]]) -> str:
    out: list[str] = []
    idx = 0
    for line in block.splitlines():
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 54 and idx < len(new_xyz):
            x, y, z = new_xyz[idx]
            prefix = line[:30]
            suffix = line[54:]
            out.append(f"{prefix}{x:8.3f}{y:8.3f}{z:8.3f}{suffix}")
            idx += 1
        else:
            out.append(line)
    return "\n".join(out)


def _minimize_ligand_openmm(
    smiles: str,
    block: str,
    *,
    platform_name: str = "CPU",
    restraint_kj_mol_nm2: float = 500.0,
    max_iterations: int = 250,
) -> tuple[str, float | None, str]:
    """Minimize one PDBQT pose in implicit solvent with heavy-atom restraints.

    Returns (updated_block, potential_energy_kcal_mol, status).
    """
    from openmm import CustomExternalForce, LangevinMiddleIntegrator, Platform, unit
    from openmm.app import ForceField, Modeller, PDBFile, Simulation
    from openff.toolkit import Molecule
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator
    from rdkit import Chem
    from rdkit.Chem import AllChem

    coords_meta = _extract_coords(block)
    if not coords_meta:
        return block, None, "skipped:no_coords"

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return block, None, "skipped:invalid_smiles"
    mol_h = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol_h, randomSeed=42) != 0:
        return block, None, "skipped:embed_failed"

    off_mol = Molecule.from_rdkit(mol_h, allow_undefined_stereo=True)
    smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_mol])

    forcefield = ForceField("implicit/gbn2.xml")
    forcefield.registerTemplateGenerator(smirnoff.generator)

    heavy_xyz = [(x, y, z) for (_i, x, y, z) in coords_meta]
    conf = mol_h.GetConformer()
    heavy_indices = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    if len(heavy_indices) != len(heavy_xyz):
        return block, None, f"skipped:atom_count_mismatch({len(heavy_xyz)}!={len(heavy_indices)})"

    for atom_idx, (x, y, z) in zip(heavy_indices, heavy_xyz):
        conf.SetAtomPosition(atom_idx, (float(x), float(y), float(z)))

    with tempfile.TemporaryDirectory() as tmpdir:
        pdb_path = Path(tmpdir) / "pose.pdb"
        Chem.MolToPDBFile(mol_h, str(pdb_path))

        pdb = PDBFile(str(pdb_path))
        modeller = Modeller(pdb.topology, pdb.positions)
        system = forcefield.createSystem(modeller.topology)

        restraint = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addGlobalParameter("k", restraint_kj_mol_nm2)
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")

        init_pos = modeller.positions.value_in_unit(unit.nanometer)
        for atom in modeller.topology.atoms():
            if atom.element is not None and atom.element.symbol != "H":
                p = init_pos[atom.index]
                restraint.addParticle(atom.index, [p.x, p.y, p.z])
        system.addForce(restraint)

        integrator = LangevinMiddleIntegrator(
            300.0 * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picoseconds,
        )
        try:
            platform = Platform.getPlatformByName(platform_name)
            sim = Simulation(modeller.topology, system, integrator, platform)
        except Exception:
            sim = Simulation(modeller.topology, system, integrator)

        sim.context.setPositions(modeller.positions)
        sim.minimizeEnergy(maxIterations=max_iterations)

        state = sim.context.getState(getPositions=True, getEnergy=True)
        min_xyz_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        energy_kcal = state.getPotentialEnergy().value_in_unit(unit.kilocalories_per_mole)
        if not math.isfinite(energy_kcal):
            return block, None, "failed:non_finite_energy"

        new_heavy_xyz = [
            (
                float(min_xyz_nm[atom_idx, 0] * 10.0),
                float(min_xyz_nm[atom_idx, 1] * 10.0),
                float(min_xyz_nm[atom_idx, 2] * 10.0),
            )
            for atom_idx in heavy_indices
        ]
        updated = _replace_coords(block, new_heavy_xyz)
        return updated, float(energy_kcal), "ok"


class OpenMMRefinerPlugin(Plugin):
    name = "openmm_refiner"
    description = "Restrained OpenMM minimization of top-K docked ligand poses"

    def check_deps(self) -> list[str]:
        missing: list[str] = []
        for mod in ("openmm", "openff.toolkit", "openmmforcefields", "rdkit"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        return missing

    def run(self, inputs: dict, workdir: Path) -> dict:
        poses_path = Path(inputs["poses_pdbqt"])
        out_path = Path(inputs.get("out_pdbqt") or poses_path)
        smiles = inputs.get("smiles", "")
        top_k = max(1, int(inputs.get("top_k", 3)))
        max_iterations = int(inputs.get("max_iterations", 250))
        restraint_k = float(inputs.get("restraint_kj_mol_nm2", 500.0))
        device = str(inputs.get("device", "auto")).lower().strip()
        platform_name = "CUDA" if device in ("auto", "gpu", "cuda") else "CPU"

        raw_text = poses_path.read_text(encoding="utf-8", errors="replace")
        _, blocks = _split_models(raw_text)

        refined_blocks: list[str] = []
        statuses: list[str] = []
        energies: list[float | None] = []

        for idx, block in enumerate(blocks):
            if idx >= top_k or not smiles:
                refined_blocks.append(block)
                statuses.append("passthrough")
                energies.append(None)
                continue
            try:
                new_block, e_kcal, status = _minimize_ligand_openmm(
                    smiles,
                    block,
                    platform_name=platform_name,
                    restraint_kj_mol_nm2=restraint_k,
                    max_iterations=max_iterations,
                )
            except Exception as exc:
                log.warning("OpenMM refinement failed on pose %d: %s", idx + 1, exc)
                new_block, e_kcal, status = block, None, f"failed:{exc}"

            refined_blocks.append(new_block)
            energies.append(e_kcal)
            statuses.append(status)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(refined_blocks) + "\n", encoding="utf-8")
        return {
            "poses_pdbqt": str(out_path),
            "statuses": statuses,
            "energies_kcal_mol": energies,
            "n_refined": sum(1 for s in statuses if s == "ok"),
        }


register(OpenMMRefinerPlugin)
