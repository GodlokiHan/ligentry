"""Lightweight offline smoke tests for Ligentry Phase 7 invariants."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from ligentry.ml.provenance import PoseProvenance, write_provenance
from scripts.ml.verify_pack import verify_pack


def test_shard_complex_ptr_slicing(tmp_path: Path) -> None:
    ptr = np.asarray([0, 3, 7], dtype=np.int64)
    node_x = np.arange(7 * 4, dtype=np.float32).reshape(7, 4)
    shard = tmp_path / "val_shard_0000.npz"
    np.savez(shard, node_x=node_x, complex_ptr=ptr)

    with np.load(shard) as data:
        loaded_ptr = data["complex_ptr"]
        arr = data["node_x"]
        slices = [
            arr[int(loaded_ptr[i]) : int(loaded_ptr[i + 1])]
            for i in range(len(loaded_ptr) - 1)
        ]

    assert [s.shape[0] for s in slices] == [3, 4]


def test_provenance_sidecar_and_remark(tmp_path: Path) -> None:
    poses = tmp_path / "poses.pdbqt"
    poses.write_text("MODEL 1\nENDMDL\n")
    prov = PoseProvenance.create("refined", poses, refiner="openmm_refiner")
    sidecar = write_provenance(poses, prov)

    payload = json.loads(sidecar.read_text())
    assert payload["stage"] == "refined"
    assert payload["refiner"] == "openmm_refiner"
    assert poses.read_text().startswith("REMARK LIGENTRY_STAGE=refined ")


def test_verify_cpu_v2_pack_if_present() -> None:
    pack = Path("ligentry/models/cpu_v2")
    if not (pack / "manifest.json").is_file():
        return
    info = verify_pack(pack)
    assert info["sha_match"] is True
    assert info["size_match"] is True


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="lig_p7_smoke_") as tmp:
        tmp_path = Path(tmp)
        test_shard_complex_ptr_slicing(tmp_path)
        test_provenance_sidecar_and_remark(tmp_path)
        test_verify_cpu_v2_pack_if_present()
    print("Phase 7 smoke checks passed.")


if __name__ == "__main__":
    main()
