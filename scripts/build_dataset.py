"""Build normalized JSONL records with strictly separated pre-diagnosis query & indexed text views."""

from __future__ import annotations

import json

from medrag.config import get_settings
from medrag.data.prepare import build_processed_records, write_jsonl


def main() -> None:
    settings = get_settings()
    settings.ensure_dirs()

    cases, images, sep_audit = build_processed_records(
        raw_dir=settings.raw_data_dir,
        splits_path=settings.splits_path,
    )

    write_jsonl(cases, settings.cases_path)
    write_jsonl(images, settings.images_jsonl_path)

    audit_path = settings.processed_data_dir / "text_separation_audit.json"
    audit_path.write_text(json.dumps(sep_audit, indent=2), encoding="utf-8")

    print("[build_dataset] Built processed records & verified strict text separation!")
    print(f"  cases.jsonl  : {len(cases)} cases  -> {settings.cases_path}")
    print(f"  images.jsonl : {len(images)} images -> {settings.images_jsonl_path}")
    print(f"  index/test   : {sep_audit['index_images']} / {sep_audit['test_images']}")
    print(f"  test_records_with_index_text      : {sep_audit['test_records_with_index_text']}")
    print(f"  index_records_missing_index_text  : {sep_audit['index_records_missing_index_text']}")
    print(f"  forbidden_query_prefix_violations : {sep_audit['forbidden_query_prefix_violations']}")
    print(f"  empty_query_text_images           : {sep_audit['empty_query_text_images']}")

    print("\n  Word-count summaries:")
    for k, v in sep_audit["word_counts"].items():
        print(f"    {k:<28} min={v['min']:.0f} med={v['median']:.1f} mean={v['mean']:.1f} p90={v['p90']:.1f} max={v['max']:.0f}")

    rh = sep_audit["raw_history_diagnosis_mention_check"]
    print(
        f"\n  Raw history transparency check: {rh['test_cases_verbatim_diag_in_history_exam']}/"
        f"{rh['test_cases_checked']} test cases mention their normalized diagnosis verbatim in raw History/Exam."
    )
    for ex in rh["examples"][:3]:
        print(f"    - {ex['case_id']} ({ex['diagnosis']}): {ex['query_excerpt']!r}")

    sample_idx = next(im for im in images if im.split == "index")
    sample_tst = next(im for im in images if im.split == "test")
    print("\n  --- Sample INDEX Record ---")
    print(f"  {sample_idx.case_id}/{sample_idx.image_id} ({sample_idx.modality}, {sample_idx.location})")
    print(f"    query_text_clinical : {sample_idx.query_text_clinical[:180]}")
    print(f"    index_text_full     : {(sample_idx.index_text_full or '')[:220]}")
    print(f"    index_text_compact  : {sample_idx.index_text_compact}")

    print("\n  --- Sample TEST Record ---")
    print(f"  {sample_tst.case_id}/{sample_tst.image_id} ({sample_tst.modality}, {sample_tst.location})")
    print(f"    query_text_clinical : {sample_tst.query_text_clinical[:180]}")
    print(f"    index_text_full     : {sample_tst.index_text_full}")
    print(f"    index_text_compact  : {sample_tst.index_text_compact}")


if __name__ == "__main__":
    main()
