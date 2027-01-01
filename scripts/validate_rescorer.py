"""Validate Ligentry pose rescorer packs without swapping active inference folders."""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts.ml.verify_pack import verify_pack

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("validate_rescorer")

DEFAULT_ACTIVE_ROOT = Path.home() / ".local/share/ligentry/models"


def _resolve_manifest_path(raw: str, manifest_dir: Path, repo_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    cand_manifest = (manifest_dir / p).resolve()
    if cand_manifest.is_file():
        return cand_manifest
    return (repo_root / p).resolve()


def _stage_override_dir(model_dir: Path | None, model_path: Path | None, strict_pack: bool) -> Path | None:
    if model_dir is not None:
        pack_dir = model_dir.resolve()
        if not pack_dir.is_dir():
            raise FileNotFoundError(f"--model-dir does not exist: {pack_dir}")
        if (pack_dir / "manifest.json").is_file():
            try:
                info = verify_pack(pack_dir)
                log.info(
                    "Verified pack %s (tier=%s, version=%s, sha256=%s...)",
                    pack_dir,
                    info.get("tier"),
                    info.get("version"),
                    str(info.get("onnx_sha256", ""))[:12],
                )
            except Exception as exc:
                if strict_pack:
                    raise
                log.warning("Pack verification failed for %s: %s", pack_dir, exc)
        return pack_dir

    if model_path is not None:
        resolved = model_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"--model-path does not exist: {resolved}")
        staged = Path(tempfile.mkdtemp(prefix="lig_pack_override_"))
        shutil.copy2(resolved, staged / "model.onnx")
        sidecar = resolved.with_suffix(resolved.suffix + ".data")
        if sidecar.is_file():
            shutil.copy2(sidecar, staged / "model.onnx.data")
        return staged

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Ligentry rescorer packs (swap-free)")
    parser.add_argument("--manifest", type=Path, default=Path("validation/external_manifest.json"))
    parser.add_argument("--tier", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument("--model-dir", type=Path, default=None, help="Explicit model pack directory")
    parser.add_argument("--model-path", type=Path, default=None, help="Explicit model.onnx path")
    parser.add_argument(
        "--strict-pack",
        action="store_true",
        help="Fail before evaluation if manifest.json or sidecar verification fails",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/val_override"))
    parser.add_argument(
        "--runner",
        type=Path,
        default=None,
        help="Optional downstream rescore CLI script to invoke per manifest entry",
    )
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest_dir = manifest_path.parent
    repo_root = Path.cwd().resolve()
    entries = json.loads(manifest_path.read_text())

    override_dir = _stage_override_dir(args.model_dir, args.model_path, args.strict_pack)
    active_root_before = sorted(p.name for p in DEFAULT_ACTIVE_ROOT.iterdir()) if DEFAULT_ACTIVE_ROOT.is_dir() else []

    missing_entries = []
    valid_entries = []
    for entry in entries:
        rec = _resolve_manifest_path(entry["receptor_pdbqt"], manifest_dir, repo_root)
        poses = _resolve_manifest_path(entry["poses_pdbqt"], manifest_dir, repo_root)
        if not rec.is_file() or not poses.is_file():
            missing_entries.append({"id": entry.get("id"), "receptor": str(rec), "poses": str(poses)})
        else:
            valid_entries.append({"id": entry.get("id"), "receptor": str(rec), "poses": str(poses)})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    if args.runner is not None and override_dir is not None:
        for item in valid_entries:
            out_file = args.out_dir / f"{item['id']}_rescored.pdbqt"
            cmd = [
                sys.executable,
                str(args.runner),
                "--receptor",
                item["receptor"],
                "--poses",
                item["poses"],
                "--model-dir",
                str(override_dir),
                "--out",
                str(out_file),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            results.append(
                {
                    "id": item["id"],
                    "returncode": proc.returncode,
                    "out": str(out_file),
                    "stderr_tail": proc.stderr.splitlines()[-5:] if proc.stderr else [],
                }
            )

    active_root_after = sorted(p.name for p in DEFAULT_ACTIVE_ROOT.iterdir()) if DEFAULT_ACTIVE_ROOT.is_dir() else []
    assert active_root_before == active_root_after, "Active inference folder was mutated!"

    summary = {
        "manifest": str(manifest_path),
        "tier": args.tier,
        "override_dir": str(override_dir) if override_dir else None,
        "strict_pack": args.strict_pack,
        "valid_count": len(valid_entries),
        "missing_count": len(missing_entries),
        "missing_entries": missing_entries,
        "active_models_untouched": True,
        "runs": results,
    }
    report_path = args.out_dir / "validation_summary.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    if not valid_entries:
        sys.exit(1)


if __name__ == "__main__":
    main()
