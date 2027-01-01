"""Dump ONNX teacher predictions per complex into shard-aligned .npz files."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import onnxruntime as ort

from scripts.ml.train_rescorer import iter_shard_records


def _providers_for_tier(tier: str, device: str) -> list[str]:
    mode = device.lower().strip()
    if mode == "cpu":
        return ["CPUExecutionProvider"]
    if mode == "gpu" or (mode == "auto" and tier == "gpu"):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def dump_split(
    sess: ort.InferenceSession,
    data_dir: Path,
    out_dir: Path,
    split: str,
) -> int:
    shard_paths = sorted(data_dir.glob(f"{split}_shard_*.npz"))
    out_dir.mkdir(parents=True, exist_ok=True)
    n_complexes = 0

    for shard_idx, path in enumerate(shard_paths):
        with np.load(path) as data:
            ptr = data["complex_ptr"].astype(np.int64)
            base_arrays = {k: data[k] for k in data.files if k != "complex_ptr"}

        teacher_logits: list[np.ndarray] = []
        teacher_pkds: list[np.ndarray] = []

        for rec in iter_shard_records(data_dir, split, shuffle=False):
            # Stream only records belonging to this shard by matching slice counts below
            break

        n_recs = len(ptr) - 1
        for i in range(n_recs):
            s, e = int(ptr[i]), int(ptr[i + 1])
            feed = {
                "node_x": base_arrays["node_x"][s:e],
                "node_mask": base_arrays["node_mask"][s:e],
                "edge_index": base_arrays["edge_index"][s:e],
                "edge_attr": base_arrays["edge_attr"][s:e],
                "edge_mask": base_arrays["edge_mask"][s:e],
                "vina_score": base_arrays["vina_score"][s:e],
            }
            logit, pkd = sess.run(None, feed)
            teacher_logits.append(np.asarray(logit, dtype=np.float32).reshape(-1, 1))
            teacher_pkds.append(np.asarray(pkd, dtype=np.float32).reshape(-1, 1))
            n_complexes += 1

        out_payload = dict(base_arrays)
        out_payload["complex_ptr"] = ptr
        out_payload["teacher_logit"] = (
            np.concatenate(teacher_logits, axis=0)
            if teacher_logits
            else np.zeros((0, 1), dtype=np.float32)
        )
        out_payload["teacher_pkd"] = (
            np.concatenate(teacher_pkds, axis=0)
            if teacher_pkds
            else np.zeros((0, 1), dtype=np.float32)
        )

        out_path = out_dir / f"{split}_shard_{shard_idx:04d}.npz"
        np.savez_compressed(out_path, **out_payload)
        del base_arrays, out_payload
        gc.collect()

    return n_complexes


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump ONNX teacher shards for distillation")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to model.onnx")
    parser.add_argument("--tier", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    args = parser.parse_args()

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(args.onnx),
        sess_options=opts,
        providers=_providers_for_tier(args.tier, args.device),
    )

    for split in args.splits:
        count = dump_split(sess, args.data, args.out, split)
        print(f"[{split}] wrote {count} complexes to {args.out}")


if __name__ == "__main__":
    main()
