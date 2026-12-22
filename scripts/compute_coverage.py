"""Compute multi-granularity test-vs-index feasibility/coverage stats and canonical dataset_stats.json."""

from __future__ import annotations

import json

from medrag.config import get_settings
from medrag.data.coverage import compute_dataset_stats, render_coverage_markdown
from medrag.data.prepare import load_cases_jsonl, load_images_jsonl
from medrag.data.splits import load_splits


def main() -> None:
    settings = get_settings()
    settings.ensure_dirs()

    cases = load_cases_jsonl(settings.cases_path)
    images = load_images_jsonl(settings.images_jsonl_path)
    manifest = load_splits(settings.splits_path)

    stats = compute_dataset_stats(cases, images, splits_manifest=manifest)
    settings.stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    md_path = settings.project_root / "docs" / "split_coverage_report.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_coverage_markdown(stats), encoding="utf-8")

    cov = stats["test_coverage_in_index"]
    print("[compute_coverage] Coverage & dataset stats computed!")
    print(f"  Leakage check : leaked_cases={stats['leaked_case_ids']}, leaked_images={stats['leaked_image_ids']}")
    print("\n  Case-Level Feasibility (135 test cases vs 536 index cases):")
    for k, d in cov["case_level"].items():
        print(
            f"    {k:<20} {d['feasible_count']:>3}/{d['test_with_label']:<3} "
            f"({d['coverage_of_labeled_pct']:>6.2f}% of labeled | avg {d['mean_matching_index_cases']:>5.2f} idx cases)"
        )
    print("\n  Image-Level Feasibility (445 test images vs 1,605 index images):")
    for k, fc in cov["filtered_image_ceilings"].items():
        u = fc["unfiltered"]
        m = fc["modality_filtered"]
        mo = fc["modality_and_organ_filtered"]
        print(
            f"    {k:<20} unfilt={u['feasible_count']:>3}/{u['test_with_label']:<3} ({u['coverage_of_labeled_pct']:>5.1f}%) | "
            f"mod={m['feasible_count']:>3} ({m['coverage_of_labeled_pct']:>5.1f}%) | "
            f"mod+org={mo['feasible_count']:>3} ({mo['coverage_of_labeled_pct']:>5.1f}%)"
        )
    print(f"\n  Unseen test topic categories : {cov['unseen_test_topic_categories_count']}")
    print(f"  Saved JSON                   : {settings.stats_path}")
    print(f"  Saved Markdown               : {md_path}")


if __name__ == "__main__":
    main()
