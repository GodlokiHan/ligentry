"""Neural pose rescoring plugin (ONNX Runtime: CPU default + optional GPU pack)."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ligentry.core.model_manager import get_model_status
from ligentry.core.plugin import Plugin, register
from ligentry.plugins._rescore_features import featurize_from_files

log = logging.getLogger("ligentry.rescorer")

_SESSION_CACHE: dict[tuple[str, str, str], Any] = {}


def _model_sha256(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _get_session(model_path: Path, tier: str, sha256: str):
    key = (str(model_path.resolve()), tier, sha256)
    if key not in _SESSION_CACHE:
        import onnxruntime as ort

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if tier == "gpu"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _SESSION_CACHE[key] = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=providers
        )
    return _SESSION_CACHE[key]


def _split_pdbqt_models(pdbqt_text: str) -> tuple[list[str], list[float]]:
    """Split a multi-model Vina PDBQT string into per-MODEL blocks and Vina energies."""
    blocks: list[str] = []
    scores: list[float] = []
    cur_lines: list[str] = []
    in_model = False

    for line in pdbqt_text.splitlines():
        if line.startswith("MODEL"):
            in_model = True
            cur_lines = [line]
        elif line.startswith("ENDMDL"):
            cur_lines.append(line)
            blocks.append("\n".join(cur_lines))
            cur_lines = []
            in_model = False
        else:
            if line.startswith("REMARK VINA RESULT"):
                try:
                    scores.append(float(line.split()[3]))
                except (IndexError, ValueError):
                    scores.append(0.0)
            if in_model:
                cur_lines.append(line)

    if cur_lines:
        blocks.append("\n".join(cur_lines))
    return blocks, scores


def _rewrite_ranked_pdbqt(
    blocks: list[str],
    order: list[int],
    ai_probs: np.ndarray,
    pkd_preds: np.ndarray,
) -> str:
    """Re-number MODEL 1..K in AI-ranked order and annotate each pose with REMARK lines."""
    out_models: list[str] = []
    for new_rank, orig_idx in enumerate(order, start=1):
        lines = blocks[orig_idx].splitlines()
        new_lines: list[str] = []
        inserted_remark = False
        ai_remark = (
            f"REMARK LIGENTRY AI SCORE: {ai_probs[orig_idx]:.4f}  "
            f"PRED_PKD: {pkd_preds[orig_idx]:.2f}"
        )
        for line in lines:
            if line.startswith("MODEL"):
                new_lines.append(f"MODEL {new_rank}")
                new_lines.append(ai_remark)
                inserted_remark = True
            else:
                new_lines.append(line)
        if not inserted_remark:
            new_lines.insert(0, ai_remark)
        out_models.append("\n".join(new_lines))
    return "\n".join(out_models) + "\n"


def _resolve_model(inputs: dict[str, Any], prefer_gpu: bool) -> tuple[Path, str, str]:
    override = inputs.get("model_path") or inputs.get("model_dir")
    if override:
        cand = Path(override)
        model_path = cand / "model.onnx" if cand.is_dir() else cand
        if not model_path.is_file():
            raise RuntimeError(f"ONNX rescorer weights not found at {model_path}")
        path_l = str(model_path).lower()
        if "cpu" in path_l and "gpu" not in path_l:
            tier = "cpu"
        elif "gpu" in path_l:
            tier = "gpu" if prefer_gpu else "cpu"
        else:
            tier = "gpu" if prefer_gpu else "cpu"
        fallback_version = f"{tier}_override"
        manifest_path = model_path.parent / "manifest.json"
    else:
        status = get_model_status(prefer_gpu=prefer_gpu)
        if status.model_path is None or not status.model_path.is_file():
            raise RuntimeError(
                f"No ONNX rescorer weights found at {status.cpu_pack_dir / 'model.onnx'}"
            )
        model_path = status.model_path
        tier = status.active_tier
        fallback_version = f"{tier}_v1"
        manifest_path = model_path.parent / "manifest.json"

    version = fallback_version
    if manifest_path.is_file():
        try:
            meta = json.loads(manifest_path.read_text())
            raw_ver = str(meta.get("version", "")).strip()
            if raw_ver:
                version = raw_ver if raw_ver.startswith(f"{tier}_") else f"{tier}_{raw_ver}"
        except Exception:
            log.debug("Failed to parse manifest at %s", manifest_path, exc_info=True)

    return model_path, tier, version


@register
class PoseRescorer(Plugin):
    name = "pose_rescorer"
    description = "Neural pose rescorer (ONNX Runtime, CPU default + optional GPU pack)"
    required_packages = ("onnxruntime",)

    def run(self, inputs: dict[str, Any], workdir: Path) -> dict[str, Any]:
        receptor_path = Path(inputs["receptor_pdbqt"])
        poses_path = Path(inputs["poses_pdbqt"])
        device_req = str(inputs.get("device", "auto")).lower()
        prefer_gpu = device_req != "cpu"

        model_path, tier, model_version = _resolve_model(inputs, prefer_gpu=prefer_gpu)

        raw_text = poses_path.read_text()
        blocks, vina_scores = _split_pdbqt_models(raw_text)
        if not blocks:
            raise ValueError(f"No MODEL blocks found in {poses_path}")

        feats = featurize_from_files(receptor_path, poses_path, vina_scores=vina_scores)
        sha256_full = _model_sha256(model_path)
        sess = _get_session(model_path, tier, sha256_full)

        feed = {
            "node_x": feats["node_x"],
            "node_mask": feats["node_mask"],
            "edge_index": feats["edge_index"],
            "edge_attr": feats["edge_attr"],
            "edge_mask": feats["edge_mask"],
            "vina_score": feats["vina_score"],
        }
        pose_logit, pkd_pred = sess.run(None, feed)
        logits = pose_logit.reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        pkds = pkd_pred.reshape(-1)

        order = [int(i) for i in np.argsort(-probs)]
        best_idx = order[0]

        out_path = Path(inputs.get("out_pdbqt", poses_path))
        out_path.write_text(_rewrite_ranked_pdbqt(blocks, order, probs, pkds))

        return {
            "ranked_indices": order,
            "ai_scores": [round(float(probs[i]), 4) for i in order],
            "vina_scores_ranked": [
                round(float(vina_scores[i]), 3) if i < len(vina_scores) else None for i in order
            ],
            "top_pose_index": best_idx,
            "top_ai_score": round(float(probs[best_idx]), 4),
            "top_vina_score": round(float(vina_scores[best_idx]), 3) if vina_scores else None,
            "top_pred_pkd": round(float(pkds[best_idx]), 2),
            "poses_pdbqt": str(out_path),
            "backend": tier,
            "model_version": model_version,
            "model_sha256": sha256_full[:16],
        }
