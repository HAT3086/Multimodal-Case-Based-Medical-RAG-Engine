"""Download MedPix 2.0 (CHILab1/MedPix-2.0) via GitHub sparse checkout.

Idempotent: skips downloading when Case_topic.json, Descriptions.json, and images/*.png
are already present unless --force is passed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from medrag.config import get_settings

REPO_URL = "https://github.com/CHILab1/MedPix-2.0.git"
SUBDIR = "MedPix-2-0"


def is_medpix_populated(target_dir: Path) -> bool:
    return (
        (target_dir / "Case_topic.json").is_file()
        and (target_dir / "Descriptions.json").is_file()
        and (target_dir / "images").is_dir()
        and any((target_dir / "images").glob("*.png"))
    )


def download_medpix(target_dir: Path, force: bool = False) -> None:
    if is_medpix_populated(target_dir) and not force:
        n_imgs = sum(1 for _ in (target_dir / "images").glob("*.png"))
        print(f"[download_medpix] Dataset already present at {target_dir} ({n_imgs} PNG images). Skipping.")
        return

    print(f"[download_medpix] Fetching {REPO_URL} ({SUBDIR}/) via sparse checkout...")
    with tempfile.TemporaryDirectory(prefix="medpix2_") as tmp_str:
        tmp_dir = Path(tmp_str) / "repo"
        for cmd in (
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(tmp_dir)],
            ["git", "-C", str(tmp_dir), "sparse-checkout", "set", SUBDIR],
        ):
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                print(f"[download_medpix] ERROR: command failed ({proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
                sys.exit(proc.returncode)

        src = tmp_dir / SUBDIR
        if not src.is_dir() or not (src / "Case_topic.json").is_file():
            print(f"[download_medpix] ERROR: expected {src / 'Case_topic.json'} not found.", file=sys.stderr)
            sys.exit(1)

        if target_dir.exists() and force:
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, target_dir, dirs_exist_ok=True)

    n_imgs = sum(1 for _ in (target_dir / "images").glob("*.png"))
    print(f"[download_medpix] Downloaded {n_imgs} PNG images to {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MedPix 2.0 dataset from GitHub.")
    parser.add_argument("--force", action="store_true", help="Re-download even if raw files already exist.")
    args = parser.parse_args()
    download_medpix(get_settings().raw_data_dir, force=args.force)


if __name__ == "__main__":
    main()
