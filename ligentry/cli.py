"""Command-line interface: `ligentry dock`, `redock`, `benchmark`, `plugins`."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import ligentry.plugins  # noqa: F401
from ligentry.core.plugin import list_plugins
from ligentry.data.chembl import fetch_actives
from ligentry.plugins.ligand_prep import DEFAULT_MAX_ISOMERS, DEFAULT_PH
from ligentry.workflows.benchmark import run_benchmark
from ligentry.workflows.docking import run_docking
from ligentry.workflows.redock import run_redock


def _read_smiles_file(path: Path) -> list[tuple[str, str]]:
    ligands = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        ligands.append((parts[1] if len(parts) > 1 else f"lig{i}", parts[0]))
    return ligands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ligentry")
    sub = parser.add_subparsers(dest="command", required=True)

    dock = sub.add_parser("dock", help="Dock a ligand set into a PDB structure")
    dock.add_argument("--pdb", required=True, help="PDB ID with a bound ligand, e.g. 1HSG")
    src = dock.add_mutually_exclusive_group(required=True)
    src.add_argument("--chembl", help="ChEMBL target ID to pull actives from, e.g. CHEMBL243")
    src.add_argument("--smiles-file", type=Path, help="File with lines: SMILES [name]")
    dock.add_argument("--n", type=int, default=20, help="Max ligands from ChEMBL")
    dock.add_argument("--ligand-resname", help="Native ligand residue name (default: largest)")
    dock.add_argument("--exhaustiveness", type=int, default=8)
    dock.add_argument(
        "--ph",
        type=float,
        default=DEFAULT_PH,
        help=f"Target pH for ligand protonation (default: {DEFAULT_PH})",
    )
    dock.add_argument(
        "--no-protonate",
        action="store_true",
        help="Skip pH-dependent protonation and keep input charge states",
    )
    dock.add_argument(
        "--tautomers",
        action="store_true",
        help="Enumerate tautomers per ligand before 3D embedding",
    )
    dock.add_argument(
        "--enumerate-stereo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enumerate unspecified stereocentres (default: enabled)",
    )
    dock.add_argument(
        "--max-isomers",
        type=int,
        default=DEFAULT_MAX_ISOMERS,
        help=f"Maximum stereoisomers/tautomers per ligand (default: {DEFAULT_MAX_ISOMERS})",
    )
    dock.add_argument(
        "--keep-waters",
        action="store_true",
        help="Retain conserved water molecules within 5 A of the native ligand",
    )
    dock.add_argument(
        "--keep-metals",
        action="store_true",
        help="Retain catalytic/structural metal ions (ZN, MG, FE, CA, etc.) in the receptor",
    )
    dock.add_argument(
        "--keep-hetatm",
        nargs="+",
        dest="keep_hetatms",
        help="Retain specific HETATM residue names or CHAIN:RESNAME[:RESSEQ] selectors, e.g. HEM A:HOH:301",
    )
    dock.add_argument(
        "--engine",
        choices=["auto", "cpu", "gpu", "vina", "unidock"],
        default="auto",
        help="Docking backend: auto, cpu (Vina), or gpu (Uni-Dock) (default: auto)",
    )
    dock.add_argument("--out", type=Path, default=Path("runs/dock"))

    redock = sub.add_parser("redock", help="Re-dock one crystal ligand, report RMSD")
    redock.add_argument("--pdb", required=True, help="PDB ID with a bound ligand, e.g. 1HSG")
    redock.add_argument("--ligand-resname", help="Native ligand residue name (default: largest)")
    redock.add_argument(
        "--template-smiles",
        help="SMILES giving the ligand's bond orders (default: fetched from RCSB)",
    )
    redock.add_argument("--exhaustiveness", type=int, default=16)
    redock.add_argument("--n-poses", type=int, default=9)
    redock.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    redock.add_argument("--out", type=Path, default=Path("runs/redock"))

    bench = sub.add_parser("benchmark", help="Run the redocking benchmark suite")
    bench.add_argument("--only", nargs="*", help="Run only these PDB IDs, e.g. --only 3PTB 1STP")
    bench.add_argument("--exhaustiveness", type=int, default=16)
    bench.add_argument(
        "--seeds", nargs="+", type=int, default=[42],
        help="Seeds to run per complex, e.g. --seeds 42 7 123 2024 99",
    )
    bench.add_argument("--out", type=Path, default=Path("runs/benchmark"))

    sub.add_parser("plugins", help="List registered plugins and their availability")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.command == "plugins":
        for name, desc, missing in list_plugins():
            status = "OK" if not missing else f"missing: {', '.join(missing)}"
            print(f"{name:15s} {status:25s} {desc}")
        return 0

    if args.command == "benchmark":
        summary = run_benchmark(
            args.out,
            only=args.only,
            exhaustiveness=args.exhaustiveness,
            seeds=args.seeds,
        )
        print(
            f"\n{'PDB':<5} {'lig':<4} {'top RMSD':>9} {'best RMSD':>10} "
            f"{'seeds':>6} {'result':<7} target"
        )
        for r in summary["results"]:
            if r["status"] != "ok":
                result, top, best, passes = "ERROR", "-", "-", "-"
            else:
                result = "PASS" if r["passed"] else "FAIL"
                top, best = r["top_pose_rmsd"], r["best_rmsd_any_pose"]
                passes = f"{r['seed_passes']}/{r['seeds']}"
            print(
                f"{r['pdb']:<5} {r['ligand']:<4} {top:>9} {best:>10} "
                f"{passes:>6} {result:<7} {r['target']}"
            )
            if r["status"] != "ok":
                print(f"      {r['status']}")
        n = summary["n_total"]
        print(
            f"\nTop-pose success (<= {summary['threshold_angstrom']} A, majority of "
            f"{len(summary['seeds'])} seed(s)): {summary['n_passed_top_pose']}/{n}"
        )
        print(f"Per-seed top-pose pass rate: {summary['seed_pass_rate']}")
        print(f"Success with any pose in any seed: {summary['n_passed_any_pose']}/{n}")
        if summary["n_errors"]:
            print(f"Errors (counted as failures): {summary['n_errors']}")
        print(f"Median top-pose RMSD: {summary['median_top_pose_rmsd']} A")
        print(f"Details: {args.out / 'benchmark_results.csv'}")
        return 0

    if args.command == "redock":
        result = run_redock(
            args.pdb,
            args.out,
            ligand_resname=args.ligand_resname,
            template_smiles=args.template_smiles,
            exhaustiveness=args.exhaustiveness,
            n_poses=args.n_poses,
            seed=args.seed,
        )
        print(f"\nRedocking {result['ligand']} into {result['pdb']} (seed {result['seed']})")
        print(f"{'pose':>4}  {'vina':>8}  {'RMSD (A)':>9}")
        for p in result["poses"]:
            score = p["vina_score"] if p["vina_score"] is not None else "n/a"
            print(f"{p['pose']:>4}  {score:>8}  {p['rmsd']:>9}")
        verdict = "PASS" if result["success_top_pose"] else "FAIL"
        print(
            f"\nTop-pose RMSD {result['top_pose_rmsd']} A "
            f"(threshold {result['threshold']} A): {verdict}"
        )
        print(f"Best RMSD among all poses: {result['best_rmsd_any_pose']} A")
        print(f"Details: {args.out / 'redock_results.json'}")
        return 0

    if args.chembl:
        ligands = fetch_actives(args.chembl, limit=args.n)
    else:
        ligands = _read_smiles_file(args.smiles_file)
    if not ligands:
        print("No ligands to dock.", file=sys.stderr)
        return 1

    target_ph = None if args.no_protonate else args.ph
    rows = run_docking(
        args.pdb, ligands, args.out,
        ligand_resname=args.ligand_resname,
        exhaustiveness=args.exhaustiveness,
        enumerate_stereo=args.enumerate_stereo,
        max_isomers=args.max_isomers,
        ph=target_ph,
        enumerate_tautomers=args.tautomers,
        keep_waters=args.keep_waters,
        keep_metals=args.keep_metals,
        keep_hetatms=args.keep_hetatms,
        engine=args.engine,
    )

    print(f"\nTop results (full table: {args.out / 'results.csv'})")
    print(f"{'rank':>4}  {'score':>8}  name")
    for rank, row in enumerate(rows[:10], start=1):
        score = row["vina_score_kcal_mol"]
        print(f"{rank:>4}  {score if score is not None else 'n/a':>8}  {row['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
