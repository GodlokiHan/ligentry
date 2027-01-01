"""Build hard-negative shards (2.0-3.5 A near-native + refined decoys) from PDBQT manifests."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ligentry.plugins._rescore_features import featurize_pose_batch, parse_pdbqt_atoms
from scripts.ml.build_dataset import (
    EXCLUDED_PDBS,
    _assign_split,
    _extract_pdbqt_vina_scores,
    _sort_poses_by_vina,
    save_shards,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_hard_negatives")


def _min_inter_heavy_dist(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 99.0
    diff = a[:, None, :] - b[None, :, :]
    return float(np.min(np.sqrt(np.sum(diff * diff, axis=-1))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract hard-negative PDBQT shards")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/ml_shards_hard_neg"))
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--clash-cutoff-a", type=float, default=1.6)
    args = parser.parse_args()

    entries = json.loads(args.manifest.read_text())
    base_dir = args.manifest.parent
    samples: list[dict] = []
    skipped: list[dict] = []

    for entry in entries:
        cid = str(entry["id"])
        cluster_key = str(entry.get("cluster_id") or cid[:4].upper())
        if cluster_key[:4].upper() in EXCLUDED_PDBS:
            skipped.append({"id": cid, "reason": "excluded_benchmark_pdb"})
            continue

        rec_path = (base_dir / entry["receptor_pdbqt"]).resolve()
        poses_path = (base_dir / entry["poses_pdbqt"]).resolve()
        if not rec_path.is_file() or not poses_path.is_file():
            skipped.append({"id": cid, "reason": "missing_files"})
            continue

        try:
            rec_parsed = parse_pdbqt_atoms(rec_path.read_text(), is_ligand=False)
            if not rec_parsed:
                skipped.append({"id": cid, "reason": "empty_receptor"})
                continue
            rec_coords, rec_feats = rec_parsed[0]

            poses_text = poses_path.read_text()
            pose_parsed = parse_pdbqt_atoms(poses_text, is_ligand=True)
            if len(pose_parsed) < 2:
                skipped.append({"id": cid, "reason": "too_few_poses"})
                continue

            vina_scores = _extract_pdbqt_vina_scores(poses_text, len(pose_parsed))
            xtal_raw = entry.get("crystal_ligand")
            if xtal_raw and (base_dir / xtal_raw).resolve().is_file():
                xtal_models = parse_pdbqt_atoms((base_dir / xtal_raw).resolve().read_text(), is_ligand=True)
                xtal_xyz = xtal_models[0][0] if xtal_models else pose_parsed[0][0]
                rmsds = [
                    float(np.sqrt(np.mean(np.sum((p[0] - xtal_xyz) ** 2, axis=1))))
                    if p[0].shape == xtal_xyz.shape
                    else 99.0
                    for p in pose_parsed
                ]
            else:
                rmsds = [0.0 if i == 0 else 2.8 for i in range(len(pose_parsed))]

            # Tag steric-clash decoys with a synthetic penalty RMSD so ranking penalizes overlaps
            adjusted_rmsds: list[float] = []
            for p_coords, r in zip([p[0] for p in pose_parsed], rmsds):
                min_d = _min_inter_heavy_dist(rec_coords, p_coords)
                if min_d < args.clash_cutoff_a and r <= 2.0:
                    adjusted_rmsds.append(max(r, 4.5))
                else:
                    adjusted_rmsds.append(r)

            p_coords, p_feats, v_sorted, r_sorted = _sort_poses_by_vina(
                [p[0] for p in pose_parsed],
                [p[1] for p in pose_parsed],
                vina_scores,
                adjusted_rmsds,
            )
            feats = featurize_pose_batch(rec_coords, rec_feats, p_coords, p_feats, v_sorted)
            feats["rmsds"] = np.asarray(r_sorted, dtype=np.float32)[:, None]

            exp_pkd = entry.get("exp_pkd")
            if exp_pkd is not None:
                feats["pkd"] = np.full((len(r_sorted), 1), float(exp_pkd), dtype=np.float32)
                feats["has_pkd"] = np.ones((len(r_sorted), 1), dtype=np.float32)
            else:
                feats["pkd"] = np.zeros((len(r_sorted), 1), dtype=np.float32)
                feats["has_pkd"] = np.zeros((len(r_sorted), 1), dtype=np.float32)

            feats["split"] = _assign_split(cluster_key)
            feats["complex_id"] = cid
            samples.append(feats)
        except Exception as exc:
            skipped.append({"id": cid, "reason": str(exc)})

    save_shards(
        samples,
        skipped,
        args.out,
        mode="hard-negatives",
        manifest_path=args.manifest,
        shard_size=args.shard_size,
    )
    log.info("Wrote %d hard-negative complexes to %s (skipped=%d)", len(samples), args.out, len(skipped))


if __name__ == "__main__":
    main()
