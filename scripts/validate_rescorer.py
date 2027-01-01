"""External validation harness for Ligentry's ONNX pose rescorer."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ligentry.plugins.rescorer import PoseRescorer


def _parse_pdbqt_models(pdbqt_path: Path) -> list[tuple[int, float, np.ndarray]]:
    models: list[tuple[int, float, np.ndarray]] = []
    cur_idx: int | None = None
    cur_vina = 0.0
    coords: list[list[float]] = []

    for line in pdbqt_path.read_text().splitlines():
        if line.startswith("MODEL"):
            parts = line.split()
            cur_idx = int(parts[1]) if len(parts) > 1 else len(models) + 1
            cur_vina = 0.0
            coords = []
        elif line.startswith("REMARK VINA RESULT"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    cur_vina = float(parts[3])
                except ValueError:
                    cur_vina = 0.0
        elif line.startswith(("ATOM", "HETATM")):
            parts = line.split()
            ad_type = parts[-1] if parts else ""
            if ad_type.upper() in ("H", "HD", "HS"):
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        elif line.startswith("ENDMDL"):
            if cur_idx is not None:
                models.append((cur_idx, cur_vina, np.asarray(coords, dtype=np.float64)))
            cur_idx = None

    return models


def _heavy_atom_coords(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    coords: list[list[float]] = []
    if suffix == ".pdbqt":
        models = _parse_pdbqt_models(path)
        return models[0][2] if models else np.zeros((0, 3), dtype=np.float64)

    for line in path.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            el = line[76:78].strip().upper() if len(line) >= 78 else ""
            if el in ("H", "D"):
                continue
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    return np.asarray(coords, dtype=np.float64)


def _rmsd(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.shape != b.shape:
        return float("nan")
    diff = a - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx = np.argsort(np.argsort(np.asarray(x, dtype=np.float64)))
    ry = np.argsort(np.argsort(np.asarray(y, dtype=np.float64)))
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Ligentry pose rescorer on external manifest")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument(
        "--model-dir",
        "--model-path",
        dest="model_dir",
        type=Path,
        default=None,
        help="Optional model pack directory or model.onnx override (avoids swapping packs)",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest_dir = manifest_path.parent
    entries: list[dict[str, Any]] = json.loads(manifest_path.read_text())

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    plugin = PoseRescorer()

    rows: list[dict[str, Any]] = []
    ai_hits = 0
    vina_hits = 0

    for entry in entries:
        entry_id = str(entry["id"])
        receptor_path = (manifest_dir / entry["receptor_pdbqt"]).resolve()
        poses_path = (manifest_dir / entry["poses_pdbqt"]).resolve()
        crystal_raw = entry.get("crystal_ligand")
        crystal_path = (manifest_dir / crystal_raw).resolve() if crystal_raw else None

        staged_poses = out_dir / f"{entry_id}_rescored.pdbqt"
        staged_poses.write_text(poses_path.read_text())

        inputs: dict[str, Any] = {
            "receptor_pdbqt": str(receptor_path),
            "poses_pdbqt": str(staged_poses),
            "device": args.device,
        }
        if args.model_dir is not None:
            inputs["model_path"] = str(args.model_dir.resolve())

        t0 = time.perf_counter()
        result = plugin.run(inputs, out_dir)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        models = _parse_pdbqt_models(poses_path)
        n_poses = len(models)
        ranked_indices = result["ranked_indices"]
        top_idx = int(result["top_pose_index"])
        vina_top_idx = int(np.argmin([m[1] for m in models])) if models else 0

        notes = ""
        top_ai_rmsd = float("nan")
        top_vina_rmsd = float("nan")
        oracle_rmsd = float("nan")
        spearman_val: float | None = None

        if crystal_path is not None and crystal_path.is_file():
            xtal_xyz = _heavy_atom_coords(crystal_path)
            rmsds = [_rmsd(m[2], xtal_xyz) for m in models]
            valid_rmsds = [r for r in rmsds if not np.isnan(r)]
            if valid_rmsds:
                oracle_rmsd = min(valid_rmsds)
                top_ai_rmsd = rmsds[top_idx] if top_idx < len(rmsds) else float("nan")
                top_vina_rmsd = rmsds[vina_top_idx] if vina_top_idx < len(rmsds) else float("nan")
                ai_scores = [float(s) for s in result["ai_scores"]]
                aligned_rmsds = [rmsds[i] for i in ranked_indices if i < len(rmsds)]
                if len(ai_scores) == len(aligned_rmsds) and len(ai_scores) >= 3:
                    spearman_val = _spearman(ai_scores, [-r for r in aligned_rmsds])
            else:
                notes = "atom_count_mismatch_or_empty_crystal"
        else:
            notes = "missing_crystal_ligand"

        ai_le_2a = int(not np.isnan(top_ai_rmsd) and top_ai_rmsd <= 2.0)
        vina_le_2a = int(not np.isnan(top_vina_rmsd) and top_vina_rmsd <= 2.0)
        ai_hits += ai_le_2a
        vina_hits += vina_le_2a

        exp_pkd = entry.get("exp_pkd", "")
        rows.append(
            {
                "id": entry_id,
                "backend": result["backend"],
                "model_version": result["model_version"],
                "model_sha256": result["model_sha256"],
                "n_poses": n_poses,
                "latency_ms": f"{latency_ms:.1f}",
                "top_ai_score": result["top_ai_score"],
                "top_pred_pkd": result["top_pred_pkd"],
                "exp_pkd": exp_pkd,
                "top_ai_rmsd_a": "" if np.isnan(top_ai_rmsd) else f"{top_ai_rmsd:.3f}",
                "top_vina_rmsd_a": "" if np.isnan(top_vina_rmsd) else f"{top_vina_rmsd:.3f}",
                "oracle_rmsd_a": "" if np.isnan(oracle_rmsd) else f"{oracle_rmsd:.3f}",
                "ai_le_2a": ai_le_2a,
                "vina_le_2a": vina_le_2a,
                "spearman_ai_vs_neg_rmsd": "" if spearman_val is None else f"{spearman_val:.3f}",
                "rmsd_notes": notes,
            }
        )

    total = max(len(rows), 1)
    print(f"Top-1 <=2A (AI):   {ai_hits}/{len(rows)} ({100.0 * ai_hits / total:.1f}%)")
    print(f"Top-1 <=2A (Vina): {vina_hits}/{len(rows)} ({100.0 * vina_hits / total:.1f}%)")

    summary_csv = out_dir / "validation_summary.csv"
    fieldnames = [
        "id",
        "backend",
        "model_version",
        "model_sha256",
        "n_poses",
        "latency_ms",
        "top_ai_score",
        "top_pred_pkd",
        "exp_pkd",
        "top_ai_rmsd_a",
        "top_vina_rmsd_a",
        "oracle_rmsd_a",
        "ai_le_2a",
        "vina_le_2a",
        "spearman_ai_vs_neg_rmsd",
        "rmsd_notes",
    ]
    with summary_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {summary_csv}")


if __name__ == "__main__":
    main()
