"""Independent validation harness for ligentry's ONNX PoseRescorer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import ligentry.plugins  # noqa: F401
from ligentry.core.plugin import get_plugin

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, rdMolAlign

    RDLogger.DisableLog("rdApp.*")
except ImportError:  # pragma: no cover
    Chem = None
    AllChem = None
    rdMolAlign = None

_PDBQT_ELEMENT_MAP = {
    "H": "H",
    "HD": "H",
    "HS": "H",
    "C": "C",
    "A": "C",
    "N": "N",
    "NA": "N",
    "O": "O",
    "OA": "O",
    "S": "S",
    "SA": "S",
    "P": "P",
    "F": "F",
    "CL": "CL",
    "BR": "BR",
    "I": "I",
    "MG": "MG",
    "MN": "MN",
    "ZN": "ZN",
    "CA": "CA",
    "FE": "FE",
}


def _model_sha256(path_str: str | None) -> str:
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None

    def _ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    return num / den if den > 0 else None


def _load_crystal_mol(path: Path):
    if Chem is None or not path.exists():
        return None
    if path.suffix.lower() == ".sdf":
        suppl = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=False)
        for mol in suppl:
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
            return Chem.RemoveHs(mol, sanitize=False)
        return None
    mol = Chem.MolFromPDBFile(str(path), removeHs=True, sanitize=False)
    return mol


def _split_pdbqt_models(poses_pdbqt: Path) -> tuple[list[str], list[float]]:
    text = poses_pdbqt.read_text(encoding="utf-8", errors="replace")
    blocks: list[str] = []
    vina_scores: list[float] = []
    cur: list[str] = []
    in_model = False
    cur_vina = math.nan

    for line in text.splitlines():
        if line.startswith("MODEL"):
            in_model = True
            cur = [line]
            cur_vina = math.nan
        elif line.startswith("ENDMDL"):
            cur.append(line)
            blocks.append("\n".join(cur))
            vina_scores.append(cur_vina)
            cur = []
            in_model = False
        else:
            if line.startswith("REMARK VINA RESULT"):
                try:
                    cur_vina = float(line.split()[3])
                except (IndexError, ValueError):
                    cur_vina = math.nan
            if in_model:
                cur.append(line)

    if cur:
        blocks.append("\n".join(cur))
        vina_scores.append(cur_vina)
    return blocks, vina_scores


def _map_pdbqt_element(raw_type: str, atom_name: str) -> str | None:
    for token in (raw_type, raw_type[:2], atom_name, atom_name[:2], atom_name[:1]):
        tok = token.strip().upper()
        if tok in _PDBQT_ELEMENT_MAP:
            return _PDBQT_ELEMENT_MAP[tok]
    return None


def _pdbqt_block_to_heavy_mol(block: str, template_mol=None):
    if Chem is None:
        return None
    pdb_lines: list[str] = []
    for line in block.splitlines():
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        raw_type = (line[77:79] if len(line) >= 79 else "").strip().upper()
        atom_name = (line[12:16] if len(line) >= 16 else "").strip().upper()
        elem = _map_pdbqt_element(raw_type, atom_name)
        if not elem or elem == "H":
            continue
        serial = line[6:11].rjust(5)
        name_col = (atom_name or elem).ljust(4)
        res_name = (line[17:20] if len(line) >= 20 else "LIG").rjust(3)
        chain = line[21:22] if len(line) >= 22 else "A"
        res_seq = line[22:26] if len(line) >= 26 else "   1"
        coords = line[30:54] if len(line) >= 54 else ""
        if len(coords) < 24:
            continue
        pdb_lines.append(
            f"HETATM{serial} {name_col} {res_name} {chain}{res_seq}    {coords}  1.00  0.00          {elem.rjust(2)}"
        )
    if not pdb_lines:
        return None
    mol = Chem.MolFromPDBBlock("\n".join(pdb_lines) + "\nEND\n", sanitize=False, removeHs=True)
    if mol is None:
        return None
    if template_mol is not None:
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(template_mol, mol)
        except Exception:
            pass
    return mol


def _pose_rmsd(block: str, crystal_mol) -> tuple[float | None, str]:
    if crystal_mol is None or Chem is None or rdMolAlign is None:
        return None, "no_crystal_or_rdkit"
    probe = _pdbqt_block_to_heavy_mol(block, template_mol=crystal_mol)
    if probe is None:
        return None, "parse_failed"
    try:
        return float(rdMolAlign.CalcRMS(probe, crystal_mol)), "ok"
    except Exception:
        pass
    try:
        return float(rdMolAlign.GetBestRMS(probe, crystal_mol)), "best_rms_fallback"
    except Exception as exc:
        return None, f"rmsd_failed:{exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate ligentry ONNX PoseRescorer")
    parser.add_argument("--manifest", type=Path, default=Path("validation/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/rescorer_val"))
    parser.add_argument("--device", choices=["auto", "cpu"], default="cpu")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rescorer = get_plugin("pose_rescorer")
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))

    per_pose_rows: list[dict] = []
    summary_rows: list[dict] = []
    pkd_pairs: list[tuple[float, float]] = []

    for item in entries:
        cid = item["id"]
        rec_pdbqt = item["receptor_pdbqt"]
        poses_path = Path(item["poses_pdbqt"])
        crystal_path = Path(item["crystal_ligand"]) if item.get("crystal_ligand") else None
        crystal_mol = _load_crystal_mol(crystal_path) if crystal_path else None
        exp_pkd = item.get("exp_pkd")
        device = item.get("device", args.device)

        if not poses_path.is_file():
            print(f"SKIP {cid}: missing poses_pdbqt ({poses_path})")
            summary_rows.append(
                {
                    "id": cid,
                    "backend": "",
                    "model_version": "",
                    "model_sha256": "",
                    "n_poses": 0,
                    "latency_ms": "",
                    "top_ai_score": "",
                    "top_pred_pkd": "",
                    "exp_pkd": exp_pkd if exp_pkd is not None else "",
                    "top_ai_rmsd_a": "",
                    "top_vina_rmsd_a": "",
                    "oracle_rmsd_a": "",
                    "ai_le_2a": "",
                    "vina_le_2a": "",
                    "spearman_ai_vs_neg_rmsd": "",
                    "rmsd_notes": "missing_poses_pdbqt",
                }
            )
            continue

        blocks, raw_vina = _split_pdbqt_models(poses_path)
        out_pose_path = args.out / f"{cid}_rescored.pdbqt"

        t0 = time.perf_counter()
        rs = rescorer.run(
            {
                "receptor_pdbqt": rec_pdbqt,
                "poses_pdbqt": str(poses_path),
                "out_pdbqt": str(out_pose_path),
                "device": device,
            },
            args.out,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        ranked_indices: list[int] = list(rs["ranked_indices"])
        ai_scores_ranked: list[float] = list(rs["ai_scores"])
        vina_ranked = list(rs.get("vina_scores_ranked") or [])
        backend = rs.get("backend", "")
        model_version = rs.get("model_version") or (f"{backend}_v1" if backend else "")
        model_sha256 = rs.get("model_sha256") or _model_sha256(rs.get("model_path"))

        ai_by_orig = {
            orig_idx: float(ai_scores_ranked[pos])
            for pos, orig_idx in enumerate(ranked_indices)
            if pos < len(ai_scores_ranked)
        }
        vina_by_orig = {
            orig_idx: (
                float(vina_ranked[pos])
                if pos < len(vina_ranked) and vina_ranked[pos] is not None
                else raw_vina[orig_idx]
            )
            for pos, orig_idx in enumerate(ranked_indices)
        }

        rmsds_by_orig: dict[int, float | None] = {}
        rmsd_reasons: set[str] = set()
        for orig_idx, block in enumerate(blocks):
            rmsd, reason = _pose_rmsd(block, crystal_mol)
            rmsds_by_orig[orig_idx] = rmsd
            if reason != "ok":
                rmsd_reasons.add(reason)
            per_pose_rows.append(
                {
                    "id": cid,
                    "orig_model_idx": orig_idx,
                    "ai_rank": ranked_indices.index(orig_idx) + 1 if orig_idx in ranked_indices else "",
                    "ai_score": ai_by_orig.get(orig_idx, ""),
                    "vina_score": vina_by_orig.get(orig_idx, raw_vina[orig_idx]),
                    "rmsd_a": round(rmsd, 3) if rmsd is not None else "",
                    "rmsd_status": reason,
                }
            )

        best_ai_orig = ranked_indices[0]
        top_ai_rmsd = rmsds_by_orig.get(best_ai_orig)

        vina_candidates = [
            (i, v) for i, v in enumerate(raw_vina) if v is not None and math.isfinite(v)
        ]
        best_vina_orig = min(vina_candidates, key=lambda t: t[1])[0] if vina_candidates else None
        top_vina_rmsd = rmsds_by_orig.get(best_vina_orig) if best_vina_orig is not None else None

        oracle_vals = [r for r in rmsds_by_orig.values() if r is not None]
        oracle_rmsd = min(oracle_vals) if oracle_vals else None

        corr_pairs = [
            (ai_by_orig[i], -rmsds_by_orig[i])
            for i in ai_by_orig
            if rmsds_by_orig.get(i) is not None
        ]
        rho = _spearman([p[0] for p in corr_pairs], [p[1] for p in corr_pairs])

        top_pkd = rs.get("top_pred_pkd")
        if exp_pkd is not None and top_pkd is not None:
            pkd_pairs.append((float(top_pkd), float(exp_pkd)))

        summary_rows.append(
            {
                "id": cid,
                "backend": backend,
                "model_version": model_version,
                "model_sha256": model_sha256,
                "n_poses": len(blocks),
                "latency_ms": round(latency_ms, 1),
                "top_ai_score": rs.get("top_ai_score"),
                "top_pred_pkd": top_pkd,
                "exp_pkd": exp_pkd if exp_pkd is not None else "",
                "top_ai_rmsd_a": round(top_ai_rmsd, 3) if top_ai_rmsd is not None else "",
                "top_vina_rmsd_a": round(top_vina_rmsd, 3) if top_vina_rmsd is not None else "",
                "oracle_rmsd_a": round(oracle_rmsd, 3) if oracle_rmsd is not None else "",
                "ai_le_2a": int(top_ai_rmsd is not None and top_ai_rmsd <= 2.0),
                "vina_le_2a": int(top_vina_rmsd is not None and top_vina_rmsd <= 2.0),
                "spearman_ai_vs_neg_rmsd": round(rho, 3) if rho is not None else "",
                "rmsd_notes": ";".join(sorted(rmsd_reasons)),
            }
        )

    with open(args.out / "per_pose_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["id", "orig_model_idx", "ai_rank", "ai_score", "vina_score", "rmsd_a", "rmsd_status"],
        )
        w.writeheader()
        w.writerows(per_pose_rows)

    with open(args.out / "validation_summary.csv", "w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "id", "backend", "model_version", "model_sha256", "n_poses", "latency_ms",
            "top_ai_score", "top_pred_pkd", "exp_pkd", "top_ai_rmsd_a", "top_vina_rmsd_a",
            "oracle_rmsd_a", "ai_le_2a", "vina_le_2a", "spearman_ai_vs_neg_rmsd", "rmsd_notes",
        ]
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(summary_rows)

    ai_eval = [r for r in summary_rows if r["top_ai_rmsd_a"] != ""]
    vina_eval = [r for r in summary_rows if r["top_vina_rmsd_a"] != ""]
    if ai_eval:
        n_ai = sum(r["ai_le_2a"] for r in ai_eval)
        print(f"Top-1 <=2A (AI):   {n_ai}/{len(ai_eval)} ({100 * n_ai / len(ai_eval):.1f}%)")
    if vina_eval:
        n_v = sum(r["vina_le_2a"] for r in vina_eval)
        print(f"Top-1 <=2A (Vina): {n_v}/{len(vina_eval)} ({100 * n_v / len(vina_eval):.1f}%)")
    if len(pkd_pairs) >= 3:
        preds = [p[0] for p in pkd_pairs]
        exps = [p[1] for p in pkd_pairs]
        r_val = _pearson(preds, exps)
        rho_val = _spearman(preds, exps)
        rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in pkd_pairs))
        mae = statistics.mean(abs(a - b) for a, b in pkd_pairs)
        print(f"pKd (n={len(pkd_pairs)}): Pearson r={r_val:.3f}, Spearman={rho_val:.3f}, RMSE={rmse:.2f}, MAE={mae:.2f}")
    print(f"Wrote {args.out / 'validation_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
