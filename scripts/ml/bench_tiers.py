"""Benchmark CPU vs GPU ONNX Runtime latency (cold + warm) and numerical parity."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ligentry.plugins._rescore_features import featurize_from_files
from scripts.ml.verify_pack import verify_pack


def _resolve_onnx(pack_or_file: Path, strict_pack: bool = True) -> tuple[Path, str]:
    if pack_or_file.is_dir():
        manifest_path = pack_or_file / "manifest.json"
        onnx_path = pack_or_file / "model.onnx"
        if manifest_path.is_file():
            try:
                info = verify_pack(pack_or_file)
                return onnx_path, str(info["onnx_sha256"])[:16]
            except Exception as exc:
                if strict_pack:
                    raise
                print(f"[WARN] Pack verification failed for {pack_or_file}: {exc}")
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model at {onnx_path}")
        return onnx_path, hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:16]

    if not pack_or_file.is_file():
        raise FileNotFoundError(f"Missing ONNX model at {pack_or_file}")
    return pack_or_file, hashlib.sha256(pack_or_file.read_bytes()).hexdigest()[:16]


def _resolve_manifest_path(raw: str, manifest_dir: Path, repo_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cand_manifest = (manifest_dir / p).resolve()
    if cand_manifest.is_file():
        return cand_manifest
    return (repo_root / p).resolve()


def _bench_one(
    name: str,
    pack_or_file: Path,
    providers: list[str],
    feeds: list[dict[str, np.ndarray]],
    repeats: int,
    strict_pack: bool,
) -> dict:
    model_path, sha_prefix = _resolve_onnx(pack_or_file, strict_pack=strict_pack)

    t_cold0 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    cold_ms = (time.perf_counter() - t_cold0) * 1000.0

    outputs_first: list[np.ndarray] = []
    for f in feeds:
        out = sess.run(None, f)
        outputs_first.append(np.asarray(out[0]).reshape(-1))

    latencies_ms: list[float] = []
    for _ in range(repeats):
        for f in feeds:
            t0 = time.perf_counter()
            sess.run(None, f)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    sidecar = model_path.with_suffix(model_path.suffix + ".data")
    return {
        "name": name,
        "providers": sess.get_providers(),
        "model_sha256": sha_prefix,
        "has_external_data": sidecar.is_file(),
        "cold_load_ms": round(cold_ms, 1),
        "warm_mean_ms": round(float(np.mean(latencies_ms)), 2),
        "warm_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "logits_first": outputs_first,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU vs GPU ONNX rescorer tiers")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cpu-model", type=Path, default=Path("ligentry/models/cpu_v2"))
    parser.add_argument("--gpu-model", type=Path, default=Path("models/gpu_v2"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("runs/bench_phase5/tier_parity.json"))
    parser.add_argument(
        "--no-strict-pack",
        action="store_true",
        help="Warn instead of failing if manifest/sidecar verification fails",
    )
    args = parser.parse_args()
    strict_pack = not args.no_strict_pack

    manifest_path = args.manifest.resolve()
    manifest_dir = manifest_path.parent
    repo_root = Path.cwd().resolve()
    entries = json.loads(manifest_path.read_text())

    feeds: list[dict[str, np.ndarray]] = []
    skipped = 0
    for e in entries:
        rec = _resolve_manifest_path(e["receptor_pdbqt"], manifest_dir, repo_root)
        poses = _resolve_manifest_path(e["poses_pdbqt"], manifest_dir, repo_root)
        if not rec.is_file() or not poses.is_file():
            skipped += 1
            continue
        feats = featurize_from_files(rec, poses)
        feeds.append(
            {
                "node_x": feats["node_x"],
                "node_mask": feats["node_mask"],
                "edge_index": feats["edge_index"],
                "edge_attr": feats["edge_attr"],
                "edge_mask": feats["edge_mask"],
                "vina_score": feats["vina_score"],
            }
        )
    if not feeds:
        raise RuntimeError(f"No valid receptor/pose pairs found in manifest (skipped={skipped})")

    cpu_res = _bench_one(
        "cpu",
        args.cpu_model,
        ["CPUExecutionProvider"],
        feeds,
        args.repeats,
        strict_pack=strict_pack,
    )
    gpu_providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    gpu_res = _bench_one(
        "gpu",
        args.gpu_model,
        gpu_providers,
        feeds,
        args.repeats,
        strict_pack=strict_pack,
    )

    diffs = [
        float(np.max(np.abs(a - b)))
        for a, b in zip(cpu_res["logits_first"], gpu_res["logits_first"])
        if a.shape == b.shape
    ]
    report = {
        "n_complexes": len(feeds),
        "skipped_entries": skipped,
        "repeats": args.repeats,
        "strict_pack": strict_pack,
        "cpu": {k: v for k, v in cpu_res.items() if k != "logits_first"},
        "gpu": {k: v for k, v in gpu_res.items() if k != "logits_first"},
        "max_logit_abs_diff_cpu_vs_gpu": round(max(diffs), 6) if diffs else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
