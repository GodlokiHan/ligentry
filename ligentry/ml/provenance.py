"""Provenance tracking helpers for raw Vina, OpenMM-refined, and rescored poses."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

Stage = Literal["raw_vina", "refined", "rescored"]


@dataclass(frozen=True)
class PoseProvenance:
    stage: Stage
    source_path: str
    source_sha256: str
    model_pack: str | None = None
    model_sha256: str | None = None
    refiner: str | None = None
    created_utc: str = ""

    @staticmethod
    def create(
        stage: Stage,
        source_path: Path,
        *,
        model_pack: str | None = None,
        model_sha256: str | None = None,
        refiner: str | None = None,
    ) -> "PoseProvenance":
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path.is_file() else ""
        return PoseProvenance(
            stage=stage,
            source_path=str(source_path),
            source_sha256=digest,
            model_pack=model_pack,
            model_sha256=model_sha256,
            refiner=refiner,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )


def write_provenance(out_pdbqt: Path, prov: PoseProvenance) -> Path:
    """Write a JSON sidecar alongside a pose PDBQT and prepend a compact REMARK header."""
    sidecar = out_pdbqt.with_suffix(out_pdbqt.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(asdict(prov), indent=2))

    header = (
        f"REMARK LIGENTRY_STAGE={prov.stage} "
        f"REFINER={prov.refiner or 'none'} "
        f"MODEL={prov.model_pack or 'none'}\n"
    )
    if out_pdbqt.is_file():
        existing = out_pdbqt.read_text()
        if not existing.startswith("REMARK LIGENTRY_STAGE="):
            out_pdbqt.write_text(header + existing)
    return sidecar
