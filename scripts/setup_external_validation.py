"""Apply cpu_v1/gpu_v1 versioning and external-truth validation scaffolding."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _sha256_16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def patch_rescorer(rescorer_path: Path) -> None:
    src = rescorer_path.read_text(encoding="utf-8")
    if "model_sha256" in src:
        print(f"SKIP {rescorer_path}: model_sha256 already present")
        return

    helper = (
        "def _model_sha256(path: Path | None) -> str:\n"
        "    if path is None or not path.is_file():\n"
        "        return \"\"\n"
        "    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]\n\n\n"
    )
    if "import hashlib" not in src:
        src = src.replace("import logging\n", "import hashlib\nimport logging\n", 1)

    anchor = "def _get_session("
    if anchor not in src:
        raise RuntimeError(f"Could not find {anchor!r} in {rescorer_path}")
    src = src.replace(anchor, helper + anchor, 1)

    old_ret = (
        '            "poses_pdbqt": str(out_path),\n'
        '            "backend": status.active_tier,\n'
        '        }'
    )
    new_ret = (
        '            "poses_pdbqt": str(out_path),\n'
        '            "backend": status.active_tier,\n'
        '            "model_version": f"{status.active_tier}_v1",\n'
        '            "model_sha256": _model_sha256(status.model_path),\n'
        '        }'
    )
    if old_ret not in src:
        raise RuntimeError(f"Could not find return dict anchor in {rescorer_path}")
    src = src.replace(old_ret, new_ret, 1)

    rescorer_path.write_text(src, encoding="utf-8")
    print(f"UPDATED {rescorer_path}")


def patch_validate_script(script_path: Path) -> None:
    if not script_path.is_file():
        print(f"SKIP {script_path}: file not found")
        return
    src = script_path.read_text(encoding="utf-8")
    if "model_sha256" in src and "mae_pkd" in src:
        print(f"SKIP {script_path}: already patched")
        return

    if "import hashlib" not in src:
        src = src.replace("import json\n", "import hashlib\nimport json\n", 1)

    if "def _model_sha256" not in src:
        helper = (
            "def _model_sha256(path_str: str | None) -> str:\n"
            "    if not path_str:\n"
            '        return ""\n'
            "    p = Path(path_str)\n"
            "    if not p.is_file():\n"
            '        return ""\n'
            "    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]\n\n\n"
        )
        src = src.replace("def _spearman(", helper + "def _spearman(", 1)

    # Add model_version & model_sha256 to summary_rows entries
    target = '"backend": rs.get("backend", ""),'
    replacement = (
        '"backend": rs.get("backend", ""),\n'
        '                "model_version": rs.get("model_version", ""),\n'
        '                "model_sha256": rs.get("model_sha256", ""),'
    )
    if target in src and '"model_version"' not in src:
        src = src.replace(target, replacement, 1)

    # Add fields to summary CSV fieldnames
    old_fn = '"backend", "n_poses",'
    new_fn = '"backend", "model_version", "model_sha256", "n_poses",'
    if old_fn in src and '"model_version", "model_sha256"' not in src:
        src = src.replace(old_fn, new_fn, 1)

    # Print MAE alongside RMSE when pkd_pairs are present
    old_rmse = 'rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in pkd_pairs))'
    new_rmse = (
        'rmse = math.sqrt(statistics.mean((a - b) ** 2 for a, b in pkd_pairs))\n'
        '        mae = statistics.mean(abs(a - b) for a, b in pkd_pairs)'
    )
    if old_rmse in src and "mae =" not in src:
        src = src.replace(old_rmse, new_rmse, 1)
        src = src.replace(
            'RMSE={rmse:.2f}")',
            'RMSE={rmse:.2f}, MAE={mae:.2f}")',
        )

    script_path.write_text(src, encoding="utf-8")
    print(f"UPDATED {script_path}")


def scaffold_external_manifest(fetch_crystals: bool) -> None:
    val_dir = ROOT / "validation"
    crystals_dir = val_dir / "crystals"
    val_dir.mkdir(parents=True, exist_ok=True)
    crystals_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("1HSG_crystal", "1HSG", "MK1", "runs/redock_1hsg/1HSG_protein.pdbqt", "runs/redock_1hsg/poses/MK1_redock.pdbqt"),
        ("4DFR_crystal", "4DFR", "MTX", "runs/redock_4dfr_ex64/4DFR_protein.pdbqt", "runs/redock_4dfr_ex64/poses/MTX_redock.pdbqt"),
        ("3PTB_crystal", "3PTB", "BEN", "runs/test_pure_py_3ptb/3PTB_protein.pdbqt", "runs/test_pure_py_3ptb/poses/BEN_redock.pdbqt"),
    ]

    entries = []
    for cid, pdb_id, lig_code, rec, pose in candidates:
        if not ((ROOT / rec).is_file() and (ROOT / pose).is_file()):
            continue
        sdf_rel = f"validation/crystals/{pdb_id}_{lig_code}.sdf"
        sdf_path = ROOT / sdf_rel
        if fetch_crystals and not sdf_path.is_file():
            url = f"https://models.rcsb.org/v1/{pdb_id.lower()}/ligand?label_comp_id={lig_code}&encoding=sdf"
            try:
                data = urllib.request.urlopen(url, timeout=15).read()
                if b"$$$$" in data or len(data) > 50:
                    sdf_path.write_bytes(data)
                    print(f"FETCHED {sdf_rel}")
            except Exception as exc:
                print(f"WARN could not fetch {sdf_rel}: {exc}")

        entries.append(
            {
                "id": cid,
                "pdb_id": pdb_id,
                "ligand_resname": lig_code,
                "receptor_pdbqt": rec,
                "poses_pdbqt": pose,
                "crystal_ligand": sdf_rel if sdf_path.is_file() else "",
                "exp_pkd": None,
                "held_out": True,
            }
        )

    manifest_path = val_dir / "external_manifest.json"
    manifest_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {manifest_path} ({len(entries)} entries)")


def update_readme(readme_path: Path) -> None:
    if not readme_path.is_file():
        return
    text = readme_path.read_text(encoding="utf-8")
    marker = "<!-- ligentry-rescorer-versions -->"
    if marker in text:
        print(f"SKIP {readme_path}: version note already present")
        return

    block = (
        f"\n{marker}\n"
        "### Pose Rescorer Model Versions (`cpu_v1` vs. `gpu_v1`)\n"
        "- `cpu_v1` (`ligentry/models/cpu_v1/model.onnx`) and `gpu_v1` "
        "(`~/.local/share/ligentry/models/gpu_v1/model.onnx`) are distinct ONNX checkpoints "
        "with different weight hashes; treat their score distributions and external "
        "RMSD / pKd benchmarks as separate baselines rather than expecting bit-identical scores.\n"
    )
    readme_path.write_text(re.sub(r"\n*$", "\n", text) + block, encoding="utf-8")
    print(f"UPDATED {readme_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-crystals", action="store_true", help="Download ligand SDFs from RCSB")
    args = parser.parse_args()

    patch_rescorer(ROOT / "ligentry/plugins/rescorer.py")
    patch_validate_script(ROOT / "scripts/validate_rescorer.py")
    scaffold_external_manifest(fetch_crystals=args.fetch_crystals)
    update_readme(ROOT / "README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
