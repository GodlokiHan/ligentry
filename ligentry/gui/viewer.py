"""3D viewer: protein CA trace, pocket residues and the docked pose (QPainter + NumPy)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QWidget

# AutoDock atom types -> chemical elements
_AD_TO_ELEMENT = {
    "A": "C", "C": "C", "N": "N", "NA": "N", "NS": "N", "O": "O", "OA": "O",
    "OS": "O", "S": "S", "SA": "S", "F": "F", "Cl": "Cl", "CL": "Cl",
    "Br": "Br", "BR": "Br", "I": "I", "P": "P", "B": "B", "Si": "Si",
    "HD": "H", "H": "H", "HS": "H",
}
_ELEMENT_COLORS = {
    "C": (140, 210, 100),
    "N": (80, 130, 250),
    "O": (245, 80, 80),
    "S": (240, 210, 60),
    "F": (100, 230, 120),
    "Cl": (60, 215, 70),
    "Br": (185, 60, 60),
    "P": (255, 155, 30),
}
_DEFAULT_COLOR = (200, 120, 200)
_BOND_MAX = 1.9  # Angstrom, heavy-atom bond cutoff
_POCKET_CUTOFF = 5.0  # Angstrom around the ligand


def _clamp_rgb(r: int, g: int, b: int, a: int = 255) -> QColor:
    return QColor(
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
        max(0, min(255, int(a))),
    )


def read_ca_traces(pdb_path: str | Path) -> dict[str, list[tuple[float, float, float]]]:
    """C-alpha coordinates per chain, in file order."""
    chains: dict[str, list[tuple[float, float, float]]] = {}
    for line in Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA" or line[16] not in (" ", "A"):
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        chains.setdefault(line[21], []).append(xyz)
    return chains


def read_first_pose(pdbqt_path: str | Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Heavy atoms (element, xyz) of the first pose in a Vina/Uni-Dock output PDBQT."""
    atoms: list[tuple[str, tuple[float, float, float]]] = []
    for line in Path(pdbqt_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        parts = line.split()
        ad_type = parts[-1] if parts else "C"
        element = _AD_TO_ELEMENT.get(ad_type, ad_type[:1].upper())
        if element == "H":
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        atoms.append((element, xyz))
    return atoms


def read_pocket_atoms(pdb_path: str | Path, ligand_pts: np.ndarray, cutoff: float) -> np.ndarray:
    """Heavy atoms of every residue with any atom within `cutoff` A of the ligand."""
    residues: dict[tuple[str, str, str], list[tuple[float, float, float]]] = {}
    for line in Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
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
        arr = np.array(coords, dtype=float)
        dists = np.linalg.norm(arr[:, None, :] - ligand_pts[None, :, :], axis=2)
        if dists.min() <= cutoff:
            selected.append(arr)
    return np.vstack(selected) if selected else np.empty((0, 3))


def _bond_pairs(pts: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(len(pts)):
        d = np.linalg.norm(pts[i + 1 :] - pts[i], axis=1)
        for k in np.nonzero((d > 0.4) & (d < _BOND_MAX))[0]:
            pairs.append((pts[i], pts[i + 1 + int(k)]))
    return pairs


def _rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=float)
    return rx @ ry


class MolViewer(QWidget):
    """Lightweight software 3D viewer using NumPy projection and Qt QPainter."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._closed = False
        self._yaw = 28.0
        self._pitch = 18.0
        self._zoom = 1.0
        self._target = np.zeros(3, dtype=float)
        self._pan = QPointF(0.0, 0.0)
        self._last_pos: QPointF | None = None
        self._drag_mode: str | None = None

        self._backbone_segs: list[tuple[np.ndarray, np.ndarray]] = []
        self._pocket_segs: list[tuple[np.ndarray, np.ndarray]] = []
        self._ligand_segs: list[tuple[np.ndarray, np.ndarray]] = []
        self._ligand_atoms: list[tuple[np.ndarray, tuple[int, int, int]]] = []

        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)

    def clear(self) -> None:
        if self._closed:
            return
        self._backbone_segs.clear()
        self._pocket_segs.clear()
        self._ligand_segs.clear()
        self._ligand_atoms.clear()
        self.update()

    def shutdown(self) -> None:
        """Cleanly release viewer state before Qt destroys the window."""
        if self._closed:
            return
        self._closed = True
        self._backbone_segs.clear()
        self._pocket_segs.clear()
        self._ligand_segs.clear()
        self._ligand_atoms.clear()
        self.close()

    def show_complex(self, receptor_pdb: str | Path, pose_pdbqt: str | Path | None = None) -> None:
        if self._closed:
            return
        self._backbone_segs.clear()
        self._pocket_segs.clear()
        self._ligand_segs.clear()
        self._ligand_atoms.clear()

        all_pts: list[np.ndarray] = []
        for pts in read_ca_traces(receptor_pdb).values():
            if len(pts) < 2:
                continue
            arr = np.array(pts, dtype=float)
            all_pts.append(arr)
            for a, b in zip(arr[:-1], arr[1:]):
                self._backbone_segs.append((a, b))

        centroid: np.ndarray | None = None
        if pose_pdbqt and Path(pose_pdbqt).is_file():
            atoms = read_first_pose(pose_pdbqt)
            if atoms:
                ligand_pts = np.array([xyz for _, xyz in atoms], dtype=float)
                centroid = ligand_pts.mean(axis=0)
                pocket_pts = read_pocket_atoms(receptor_pdb, ligand_pts, _POCKET_CUTOFF)
                if len(pocket_pts) >= 2:
                    self._pocket_segs = _bond_pairs(pocket_pts)
                self._ligand_segs = _bond_pairs(ligand_pts)
                self._ligand_atoms = [
                    (np.array(xyz, dtype=float), _ELEMENT_COLORS.get(el, _DEFAULT_COLOR))
                    for el, xyz in atoms
                ]

        if centroid is not None:
            self._target = centroid
            self._zoom = 2.4
        elif all_pts:
            self._target = np.vstack(all_pts).mean(axis=0)
            self._zoom = 1.0
        else:
            self._target = np.zeros(3, dtype=float)
            self._zoom = 1.0

        self._pan = QPointF(0.0, 0.0)
        self.update()

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag_mode = "pan"
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None or self._drag_mode is None:
            return
        delta = event.position() - self._last_pos
        self._last_pos = event.position()
        if self._drag_mode == "orbit":
            self._yaw += delta.x() * 0.6
            self._pitch = max(-89.0, min(89.0, self._pitch + delta.y() * 0.6))
            self.update()
        elif self._drag_mode == "pan":
            self._pan += delta
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_mode = None
        self._last_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120.0
        if steps:
            self._zoom = max(0.25, min(12.0, self._zoom * (1.15 ** steps)))
            self.update()
        super().wheelEvent(event)

    def _project(self, pts: np.ndarray, rot: np.ndarray, scale: float, cx: float, cy: float) -> np.ndarray:
        """Transform Nx3 world coordinates -> Nx3 (screen_x, screen_y, cam_z)."""
        centered = (pts - self._target) @ rot.T
        sx = cx + self._pan.x() + centered[:, 0] * scale
        sy = cy + self._pan.y() - centered[:, 1] * scale
        return np.column_stack([sx, sy, centered[:, 2]])

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = max(self.width(), 1)
        h = max(self.height(), 1)
        painter.fillRect(0, 0, w, h, QColor("#0b1019"))

        has_any = bool(
            self._backbone_segs or self._pocket_segs or self._ligand_segs or self._ligand_atoms
        )
        if not has_any:
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Select a docked ligand row to view protein backbone, pocket, and pose.\n"
                "Drag: orbit  |  Right-drag: pan  |  Scroll: zoom",
            )
            painter.end()
            return

        rot = _rotation_matrix(self._yaw, self._pitch)
        span = 36.0 if self._ligand_atoms else 60.0
        scale = (min(w, h) * 0.42 * self._zoom) / max(span, 1.0)
        cx, cy = w * 0.5, h * 0.5

        items: list[tuple[float, str, object]] = []

        if self._backbone_segs:
            arr_a = np.array([s[0] for s in self._backbone_segs], dtype=float)
            arr_b = np.array([s[1] for s in self._backbone_segs], dtype=float)
            pa = self._project(arr_a, rot, scale, cx, cy)
            pb = self._project(arr_b, rot, scale, cx, cy)
            depths = 0.5 * (pa[:, 2] + pb[:, 2])
            for i in range(len(self._backbone_segs)):
                items.append((float(depths[i]), "backbone", (pa[i, 0], pa[i, 1], pb[i, 0], pb[i, 1])))

        if self._pocket_segs:
            arr_a = np.array([s[0] for s in self._pocket_segs], dtype=float)
            arr_b = np.array([s[1] for s in self._pocket_segs], dtype=float)
            pa = self._project(arr_a, rot, scale, cx, cy)
            pb = self._project(arr_b, rot, scale, cx, cy)
            depths = 0.5 * (pa[:, 2] + pb[:, 2])
            for i in range(len(self._pocket_segs)):
                items.append((float(depths[i]), "pocket", (pa[i, 0], pa[i, 1], pb[i, 0], pb[i, 1])))

        if self._ligand_segs:
            arr_a = np.array([s[0] for s in self._ligand_segs], dtype=float)
            arr_b = np.array([s[1] for s in self._ligand_segs], dtype=float)
            pa = self._project(arr_a, rot, scale, cx, cy)
            pb = self._project(arr_b, rot, scale, cx, cy)
            depths = 0.5 * (pa[:, 2] + pb[:, 2])
            for i in range(len(self._ligand_segs)):
                items.append((float(depths[i]), "bond", (pa[i, 0], pa[i, 1], pb[i, 0], pb[i, 1])))

        if self._ligand_atoms:
            arr_p = np.array([a[0] for a in self._ligand_atoms], dtype=float)
            proj_p = self._project(arr_p, rot, scale, cx, cy)
            for i, (_xyz, rgb) in enumerate(self._ligand_atoms):
                items.append((float(proj_p[i, 2]), "atom", (proj_p[i, 0], proj_p[i, 1], rgb)))

        items.sort(key=lambda entry: entry[0])

        bb_pen = QPen(_clamp_rgb(100, 116, 139, 130), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        pk_pen = QPen(_clamp_rgb(148, 163, 184, 175), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        bd_pen = QPen(_clamp_rgb(226, 232, 240, 235), 3.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        atom_outline = QPen(_clamp_rgb(15, 23, 42, 200), 1.0)

        for _z, kind, payload in items:
            if kind == "backbone":
                x1, y1, x2, y2 = payload  # type: ignore[misc]
                painter.setPen(bb_pen)
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            elif kind == "pocket":
                x1, y1, x2, y2 = payload  # type: ignore[misc]
                painter.setPen(pk_pen)
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            elif kind == "bond":
                x1, y1, x2, y2 = payload  # type: ignore[misc]
                painter.setPen(bd_pen)
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            elif kind == "atom":
                px, py, rgb = payload  # type: ignore[misc]
                r, g, b = rgb
                rad = max(5.5, min(14.0, 0.42 * scale))
                center = QPointF(px, py)
                grad = QRadialGradient(center - QPointF(rad * 0.3, rad * 0.3), rad * 1.15)
                grad.setColorAt(0.0, _clamp_rgb(r + 75, g + 75, b + 75))
                grad.setColorAt(0.7, _clamp_rgb(r, g, b))
                grad.setColorAt(1.0, _clamp_rgb(r - 65, g - 65, b - 65))
                painter.setPen(atom_outline)
                painter.setBrush(grad)
                painter.drawEllipse(center, rad, rad)

        painter.end()
