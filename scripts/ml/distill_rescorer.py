"""Distill ONNX teacher checkpoints into LigentryRescorerNet and export v2 ONNX."""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.ml.models import build_model
from scripts.ml.train_rescorer import (
    compute_complex_loss,
    count_split_complexes,
    evaluate,
    export_and_verify_onnx,
    iter_shard_records,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("distill_rescorer")


def distillation_loss(
    pose_logit: torch.Tensor,
    pkd_pred: torch.Tensor,
    rec: dict[str, torch.Tensor],
    alpha_kd: float,
) -> torch.Tensor:
    gt_loss = compute_complex_loss(
        pose_logit,
        pkd_pred,
        rec["rmsds"],
        rec["pkd"],
        rec["has_pkd"],
    )
    if alpha_kd <= 0.0 or "teacher_logit" not in rec:
        return gt_loss

    t_logit = torch.clamp(rec["teacher_logit"], -30.0, 30.0)
    kd_logit = F.smooth_l1_loss(torch.clamp(pose_logit, -30.0, 30.0), t_logit, beta=1.0)

    kd_loss = kd_logit
    if "teacher_pkd" in rec:
        kd_pkd = F.smooth_l1_loss(pkd_pred, rec["teacher_pkd"], beta=0.5)
        kd_loss = kd_logit + 0.25 * kd_pkd

    return (1.0 - alpha_kd) * gt_loss + alpha_kd * kd_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill ONNX teacher into student rescorer")
    parser.add_argument("--tier", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--data", type=Path, required=True, help="Shard dir containing teacher_* keys")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", default="2.0.0-distill")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--alpha-start", type=float, default=0.8, help="Initial KD weight")
    parser.add_argument("--alpha-end", type=float, default=0.2, help="Final KD weight")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_train = count_split_complexes(args.data, "train")
    n_val = count_split_complexes(args.data, "val")
    if n_train == 0:
        raise RuntimeError(f"No training shards found in {args.data}")

    model = build_model(args.tier).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    eval_split = "val" if n_val > 0 else "train"
    best_score = -1e9
    best_state = None

    for epoch in range(1, args.epochs + 1):
        frac = (epoch - 1) / max(args.epochs - 1, 1)
        alpha_kd = args.alpha_start + frac * (args.alpha_end - args.alpha_start)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        step = 0

        for step, rec in enumerate(iter_shard_records(args.data, "train", shuffle=True), start=1):
            tensors = {k: torch.from_numpy(v).to(device) for k, v in rec.items()}
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pose_logit, pkd_pred = model(
                    tensors["node_x"],
                    tensors["node_mask"],
                    tensors["edge_index"],
                    tensors["edge_attr"],
                    tensors["edge_mask"],
                    tensors["vina_score"],
                )
                loss = distillation_loss(pose_logit, pkd_pred, tensors, alpha_kd)
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())

            if step % args.grad_accum == 0 or step == n_train:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        metrics = evaluate(model, args.data, eval_split, device)
        composite = metrics["ai_top1_rate"] - 0.01 * metrics["val_loss"]
        if composite >= best_score:
            best_score = composite
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            log.info(
                "Epoch %02d/%02d (alpha=%.2f) | loss=%.4f | val_loss=%.4f | Top-1 AI=%.1f%% vs Vina=%.1f%%",
                epoch,
                args.epochs,
                alpha_kd,
                running_loss / max(step, 1),
                metrics["val_loss"],
                100.0 * metrics["ai_top1_rate"],
                100.0 * metrics["vina_top1_rate"],
            )

    assert best_state is not None
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.out / "checkpoint.pt")
    model.load_state_dict(best_state)

    sample = next(iter_shard_records(args.data, "train", shuffle=False))
    onnx_path = args.out / "model.onnx"
    sha256 = export_and_verify_onnx(model, sample, onnx_path)

    manifest = {
        "tier": args.tier,
        "version": args.version,
        "distilled_from": "onnx_v1",
        "sha256": sha256,
        "size_bytes": onnx_path.stat().st_size,
        "train_complexes": n_train,
        "val_complexes": n_val,
        "best_val_composite": round(best_score, 4),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("Exported %s (sha256=%s...)", onnx_path, sha256[:12])


if __name__ == "__main__":
    main()
