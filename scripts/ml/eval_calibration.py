"""Evaluate pose-ranking and pKd calibration independently on .npz shards."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.ml.models import build_model
from scripts.ml.train_rescorer import iter_shard_records


def _rank_arrays(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 3 or a.shape != b.shape:
        return None
    ra, rb = _rank_arrays(a), _rank_arrays(b)
    sa, sb = np.std(ra), np.std(rb)
    if sa == 0.0 or sb == 0.0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def _kendall_tau(a: np.ndarray, b: np.ndarray) -> float | None:
    n = a.size
    if n < 3 or a.shape != b.shape:
        return None
    concordant = 0
    discordant = 0
    for i in range(n - 1):
        da = a[i + 1 :] - a[i]
        db = b[i + 1 :] - b[i]
        prod = da * db
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
    denom = concordant + discordant
    return float((concordant - discordant) / denom) if denom > 0 else None


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Decoupled ranking vs pKd evaluator")
    parser.add_argument("--tier", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = build_model(args.tier).to(device)
    payload = torch.load(args.checkpoint, map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    spearmans: list[float] = []
    taus: list[float] = []
    ai_hits = 0
    vina_hits = 0
    pkd_errors: list[float] = []
    per_complex: list[dict[str, object]] = []

    for idx, rec in enumerate(iter_shard_records(args.data, args.split, shuffle=False)):
        tensors = {k: torch.from_numpy(v).to(device) for k, v in rec.items()}
        pose_logit, pkd_pred = model(
            tensors["node_x"],
            tensors["node_mask"],
            tensors["edge_index"],
            tensors["edge_attr"],
            tensors["edge_mask"],
            tensors["vina_score"],
        )
        scores = pose_logit.squeeze(-1).cpu().numpy()
        pkds_hat = pkd_pred.squeeze(-1).cpu().numpy()
        rmsds = rec["rmsds"].squeeze(-1)
        pkds_true = rec["pkd"].squeeze(-1)
        has_pkd = rec["has_pkd"].squeeze(-1)

        ai_top = int(np.argmax(scores))
        ai_ok = int(rmsds[ai_top] <= 2.0)
        vina_ok = int(rmsds[0] <= 2.0)
        ai_hits += ai_ok
        vina_hits += vina_ok

        rho = _spearman(scores, -rmsds)
        tau = _kendall_tau(scores, -rmsds)
        if rho is not None:
            spearmans.append(rho)
        if tau is not None:
            taus.append(tau)

        mask = (has_pkd > 0.5) & (rmsds <= 2.0)
        c_mae = float("nan")
        if np.any(mask):
            err = np.abs(pkds_hat[mask] - pkds_true[mask])
            pkd_errors.extend(err.tolist())
            c_mae = float(np.mean(err))

        per_complex.append(
            {
                "idx": idx,
                "n_poses": int(rmsds.size),
                "ai_le_2a": ai_ok,
                "vina_le_2a": vina_ok,
                "spearman": "" if rho is None else f"{rho:.4f}",
                "kendall_tau": "" if tau is None else f"{tau:.4f}",
                "pkd_mae": "" if np.isnan(c_mae) else f"{c_mae:.4f}",
            }
        )

    n = max(len(per_complex), 1)
    summary = {
        "tier": args.tier,
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "n_complexes": len(per_complex),
        "top1_ai_le_2a": round(ai_hits / n, 4),
        "top1_vina_le_2a": round(vina_hits / n, 4),
        "mean_spearman": round(float(np.mean(spearmans)), 4) if spearmans else None,
        "median_spearman": round(float(np.median(spearmans)), 4) if spearmans else None,
        "mean_kendall_tau": round(float(np.mean(taus)), 4) if taus else None,
        "pkd_mae": round(float(np.mean(pkd_errors)), 4) if pkd_errors else None,
        "pkd_rmse": round(float(np.sqrt(np.mean(np.square(pkd_errors)))), 4) if pkd_errors else None,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    with (args.out / "per_complex.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["idx", "n_poses", "ai_le_2a", "vina_le_2a", "spearman", "kendall_tau", "pkd_mae"]
        )
        writer.writeheader()
        writer.writerows(per_complex)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
