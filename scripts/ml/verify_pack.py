"""Verify Ligentry rescorer model pack integrity (manifest, ONNX, and sidecar)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pack(pack_dir: Path) -> dict[str, object]:
    manifest_path = pack_dir / "manifest.json"
    onnx_path = pack_dir / "model.onnx"
    sidecar_path = pack_dir / "model.onnx.data"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {pack_dir}")
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing model.onnx in {pack_dir}")

    manifest = json.loads(manifest_path.read_text())
    actual_sha = _sha256(onnx_path)
    actual_size = onnx_path.stat().st_size

    expected_sha = manifest.get("sha256")
    expected_size = manifest.get("size_bytes")

    checks = {
        "pack_dir": str(pack_dir),
        "tier": manifest.get("tier"),
        "version": manifest.get("version"),
        "onnx_sha256": actual_sha,
        "onnx_size_bytes": actual_size,
        "has_sidecar": sidecar_path.is_file(),
        "sidecar_size_bytes": sidecar_path.stat().st_size if sidecar_path.is_file() else 0,
        "sha_match": (expected_sha is None) or actual_sha.startswith(str(expected_sha)),
        "size_match": (expected_size is None) or (actual_size == int(expected_size)),
    }
    if not checks["sha_match"]:
        raise ValueError(f"SHA-256 mismatch in {pack_dir}: expected {expected_sha}, got {actual_sha}")
    if not checks["size_match"]:
        raise ValueError(f"Size mismatch in {pack_dir}: expected {expected_size}, got {actual_size}")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Ligentry ONNX model pack integrity")
    parser.add_argument("packs", nargs="+", type=Path, help="Model pack directories to verify")
    args = parser.parse_args()

    results = []
    failed = False
    for pack in args.packs:
        try:
            results.append(verify_pack(pack))
        except Exception as exc:
            failed = True
            results.append({"pack_dir": str(pack), "error": str(exc)})

    print(json.dumps(results, indent=2))
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
