"""Create deterministic patient-level (U_id) stratified 80/20 split manifest for MedPix 2.0."""

from __future__ import annotations

import argparse

from medrag.config import get_settings
from medrag.data.splits import build_case_summaries, save_splits, stratified_patient_split


def _print_balance_table(title: str, balance: dict[str, dict[str, float | int]]) -> None:
    print(f"\n  {title}:")
    print(f"    {'Stratum':<32} {'Idx C':>6} {'Tst C':>6} {'Tst%':>7} {'Idx I':>6} {'Tst I':>6} {'IdxI%':>7} {'TstI%':>7}")
    print("    " + "-" * 83)
    for k, v in balance.items():
        print(
            f"    {k:<32} {v['index_cases']:>6} {v['test_cases']:>6} "
            f"{v['test_fraction_of_stratum_cases']:>6.1f}% {v['index_images']:>6} {v['test_images']:>6} "
            f"{v['index_image_pct']:>6.1f}% {v['test_image_pct']:>6.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leak-free patient-level MedPix 2.0 split.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of unique patients held out for test.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()

    summaries = build_case_summaries(settings.raw_data_dir)
    manifest = stratified_patient_split(summaries, test_size=args.test_size, seed=args.seed)

    # Assert exact determinism across repeated calls
    manifest_check = stratified_patient_split(summaries, test_size=args.test_size, seed=args.seed)
    assert manifest == manifest_check, "Split determinism check failed!"

    save_splits(manifest, settings.splits_path)

    cnt = manifest["counts"]
    print("[create_splits] Split created and determinism verified!")
    print(
        f"  Cases  : {cnt['total_cases']} total | "
        f"index={cnt['index_cases']} ({cnt['index_case_pct']:.2f}%) | "
        f"test={cnt['test_cases']} ({cnt['test_case_pct']:.2f}%)"
    )
    print(
        f"  Images : {cnt['total_images']} total | "
        f"index={cnt['index_images']} ({cnt['index_image_pct']:.2f}%) | "
        f"test={cnt['test_images']} ({cnt['test_image_pct']:.2f}%)"
    )
    print(f"  Leakage: leaked_case_ids={manifest['leaked_case_ids']}, leaked_image_ids={manifest['leaked_image_ids']}")

    _print_balance_table("Balance by Organ System (Location Category)", manifest["balance_by_location_category"])
    _print_balance_table("Balance by Case Modality Profile", manifest["balance_by_modality_profile"])
    print(f"\n  Saved -> {settings.splits_path}")


if __name__ == "__main__":
    main()
