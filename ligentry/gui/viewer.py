"""3D viewer: protein CA trace, pocket residues and the docked pose, embedded in Qt."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

# AutoDock atom types -> chemical elements
_AD_TO_ELEMENT = {
    "A": "C", "C": "C", "N": "N", "NA": "N", "NS": "N", "O": "O", "OA": "O",
    "OS": "O", "S": "S", "SA": "S", "F": "F", "Cl": "Cl", "CL": "Cl",
    "Br": "Br", "BR": "Br", "I": "I", "P": "P", "B": "B", "Si": "Si",
    "HD": "H", "H": "H", "HS": "H",
}
_ELEMENT_COLORS = {
    "C": (140, 210, 100), "N": (80, 130, 250), "O": (245, 80, 80),
    "S": (240, 210, 60), "F": (100, 230, 120), "Cl": (60, 215, 70),
    "Br": (185, 60, 60), "P": (255, 155, 30),
}
_DEFAULT_COLOR = (200, 120, 200)
_BOND_MAX = 1.9  # Angstrom, heavy-atom bond cutoff
_POCKET_CUTOFF = 5.0  # Angstrom around the ligand


def read_ca_traces(pdb_path: str | Path) -> dict[str, list[tuple[float, float, float]]]:
    """C-alpha coordinates per chain, in file order."""
    chains: dict[str, list[tuple[float, float, float]]] = {}
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        chains.setdefault(line[21], []).append(xyz)
    return chains


def read_first_pose(pdbqt_path: str | Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Heavy atoms (element, xyz) of the first pose in a Vina output PDBQT."""
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for line in Path(pdbqt_path).read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        ad_type = line.split()[-1]
        element = _AD_TO_ELEMENT.get(ad_type, ad_type[:1].upper())
        if element == "H":
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        atoms.append((element, xyz))
    return atoms


def read_pocket_atoms(pdb_path: str | Path, ligand_pts: np.ndarray, cutoff: float) -> np.ndarray:
    """Heavy atoms of every residue with any atom within `cutoff` A of the ligand."""
    residues: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith("ATOM") or len(line) <= 16 or line[16] not in (" ", "A"):
            continue
        if (line[76:78].strip() if len(line) >= 78 else "") == "H":
            continue
        key = (line[21], line[22:26].strip(), line[26].strip())
        residues.setdefault(key, []).append(
            (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        )
    selected: list[np.ndarray] = []
    for coords in residues.values():
        arr = np.array(coords)
        dists = np.linalg.norm(arr[:, None, :] - ligand_pts[None, :, :], axis=2)
        if dists.min() <= cutoff:
            selected.append(arr)
    return np.vstack(selected) if selected else np.empty((0, 3))


def _bond_cells(pts: np.ndarray) -> list[int]:
    cells: list[int] = []
    for i in range(len(pts)):
        d = np.linalg.norm(pts[i + 1:] - pts[i], axis=1)
        for k in np.nonzero((d > 0.4) & (d < _BOND_MAX))[0]:
            cells.extend([2, i, i + 1 + int(k)])
    return cells


class MolViewer(QtInteractor):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._closed = False
        self.set_background("#0b1019", top="#162032")

    def shutdown(self) -> None:
        """Cleanly release VTK/OpenGL resources before Qt destroys the window."""
        if self._closed:
            return
        self._closed = True
        try:
            self.clear()
        except Exception:
            pass
        try:
            if getattr(self, "iren", None) is not None:
                self.iren.TerminateApp()
        except Exception:
            pass
        try:
            if getattr(self, "render_window", None) is not None:
                self.render_window.Finalize()
        except Exception:
            pass
        try:
            self.close()
        except Exception:
            pass

    def show_complex(self, receptor_pdb: str | Path, pose_pdbqt: str | Path | None = None) -> None:
        if self._closed:
            return
        self.clear()

        for pts in read_ca_traces(receptor_pdb).values():
            if len(pts) < 2:
                continue
            trace = pv.lines_from_points(np.array(pts))
            self.add_mesh(
                trace.tube(radius=0.3), color="#64748b", opacity=0.55,
                smooth_shading=True,
            )

        centroid = None
        if pose_pdbqt:
            atoms = read_first_pose(pose_pdbqt)
            if atoms:
                ligand_pts = np.array([a[1] for a in atoms], dtype=float)
                self._add_pocket(receptor_pdb, ligand_pts)
                centroid = self._add_ligand(atoms, ligand_pts)

        self.reset_camera()
        if centroid is not None:
            self.set_focus(centroid.tolist())
            self.camera.zoom(3.0)
            self.camera.reset_clipping_range()
        self.render()

    def _add_pocket(self, receptor_pdb, ligand_pts: np.ndarray) -> None:
        pts = read_pocket_atoms(receptor_pdb, ligand_pts, _POCKET_CUTOFF)
        if len(pts) < 2:
            return
        cells = _bond_cells(pts)
        if not cells:
            return
        sticks = pv.PolyData(pts)
        sticks.lines = np.array(cells)
        self.add_mesh(sticks.tube(radius=0.07), color="#94a3b8")

    def _add_ligand(self, atoms, pts: np.ndarray) -> np.ndarray:
        colors = np.array(
            [_ELEMENT_COLORS.get(el, _DEFAULT_COLOR) for el, _ in atoms], dtype=np.uint8
        )
        cells = _bond_cells(pts)
        if cells:
            bonds = pv.PolyData(pts)
            bonds.lines = np.array(cells)
            self.add_mesh(bonds.tube(radius=0.15), color="#cbd5e1")

        cloud = pv.PolyData(pts)
        cloud["rgb"] = colors
        self.add_mesh(
            cloud, scalars="rgb", rgb=True, render_points_as_spheres=True,
            point_size=16, show_scalar_bar=False,
        )
        return pts.mean(axis=0)
