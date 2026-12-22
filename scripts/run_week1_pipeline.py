"""Single-command reproducible runner for the full Week 1 MedPix 2.0 data pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_step(label: str, script_name: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / script_name), *(extra_args or [])]
    print(f"\n=== {label} ===")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        print(f"[run_week1_pipeline] FAILED at {script_name} (exit {proc.returncode})", file=sys.stderr)
        sys.exit(proc.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Week 1 MedPix 2.0 data pipeline.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction of unique patients.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    parser.add_argument("--force-download", action="store_true", help="Re-download raw MedPix 2.0 files.")
    args = parser.parse_args()

    dl_args = ["--force"] if args.force_download else []
    _run_step("Step 1/5: Download MedPix 2.0 (idempotent)", "download_medpix.py", dl_args)
    _run_step("Step 2/5: Audit raw MedPix 2.0 data", "audit_medpix.py")
    _run_step(
        "Step 3/5: Create deterministic patient-level stratified split",
        "create_splits.py",
        ["--test-size", str(args.test_size), "--seed", str(args.seed)],
    )
    _run_step("Step 4/5: Build processed JSONL & verify strict text separation", "build_dataset.py")
    _run_step("Step 5/5: Compute multi-granularity coverage & dataset stats", "compute_coverage.py")
    print("\n[run_week1_pipeline] Week 1 pipeline completed cleanly!")


if __name__ == "__main__":
    main()
