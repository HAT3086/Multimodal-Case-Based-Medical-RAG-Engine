"""Run raw MedPix 2.0 integrity & exploratory data audit and export JSON + Markdown reports."""

from __future__ import annotations

import json
from pathlib import Path

from medrag.config import get_settings
from medrag.data.audit import audit_medpix_raw, render_audit_markdown


def main() -> None:
    settings = get_settings()
    settings.ensure_dirs()

    audit = audit_medpix_raw(settings.raw_data_dir)

    json_out = settings.processed_data_dir / "raw_audit.json"
    json_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    md_out = settings.project_root / "docs" / "medpix2_data_audit.md"
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(render_audit_markdown(audit), encoding="utf-8")

    ig = audit["integrity"]
    diag_lt = audit["long_tail"]["diagnosis_normalized"]
    print("[audit_medpix] Audit complete!")
    print(f"  Cases / Descs / PNGs : {ig['total_cases']} / {ig['total_descriptions']} / {ig['total_png_files_on_disk']}")
    print(f"  Missing on disk      : case_refs={ig['case_refs_missing_on_disk']}, desc_refs={ig['desc_refs_missing_on_disk']}, corrupt={ig['corrupt_images_count']}")
    print(f"  Multi-image cases    : {ig['multi_image_cases_ge2']} ({ig['multi_image_cases_pct']}%) | Both CT+MR: {ig['cases_both_ct_and_mr']}")
    print(f"  Modalities (Type)    : {audit['modality']['type_counts']}")
    print(f"  Organ Cats (images)  : {audit['organ_taxonomy']['location_category_images']}")
    print(f"  Color modes          : {ig['image_color_modes']}")
    print(f"  Diag long-tail       : {diag_lt['unique_labels']} unique norm | {diag_lt['singleton_1_case']} singletons ({diag_lt['singleton_pct']}%)")
    print(f"  Saved JSON           : {json_out}")
    print(f"  Saved Markdown       : {md_out}")


if __name__ == "__main__":
    main()
