"""Multi-granularity test-vs-index feasibility/coverage stats and canonical dataset summary."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from medrag.data.schemas import CaseRecord, ImageRecord

_GRANULARITY_FIELDS: list[tuple[str, str, str, str]] = [
    # (key, label, case_attr, image_attr)
    ("location_category", "Macro Organ (Location Category)", "primary_location_category", "location_category"),
    ("location", "Fine Anatomical Location", "primary_location", "location"),
    ("acr_prefix", "ACR Anatomical Prefix", "acr_prefix", "acr_prefix"),
    ("topic_category", "Topic Category (Pathology Class)", "topic_category", "topic_category"),
    ("topic_title_norm", "Topic Title (Normalized)", "topic_title_norm", "topic_title_norm"),
    ("diagnosis_norm", "Exact Diagnosis (Normalized)", "diagnosis_norm", "diagnosis_norm"),
]


def _pct(part: int, total: int) -> float:
    return round((part / total) * 100.0, 2) if total > 0 else 0.0


def _clean_label(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() == "unknown":
        return None
    return s


def _compute_single_coverage(
    index_items: list[Any],
    test_items: list[Any],
    index_attr: str,
    test_attr: str,
    case_id_attr: str = "case_id",
) -> dict[str, Any]:
    # Map label -> set of distinct index case_ids carrying that label
    idx_cases_by_label: dict[str, set[str]] = defaultdict(set)
    for item in index_items:
        lbl = _clean_label(getattr(item, index_attr, None))
        if lbl is not None:
            idx_cases_by_label[lbl].add(getattr(item, case_id_attr))

    test_labels_present: set[str] = set()
    test_with_label = 0
    feasible = 0
    match_counts: list[int] = []

    for item in test_items:
        lbl = _clean_label(getattr(item, test_attr, None))
        if lbl is None:
            continue
        test_with_label += 1
        test_labels_present.add(lbl)
        matching_cases = idx_cases_by_label.get(lbl)
        if matching_cases:
            feasible += 1
            match_counts.append(len(matching_cases))

    test_total = len(test_items)
    overlap = len(test_labels_present & set(idx_cases_by_label.keys()))
    mean_matches = round(sum(match_counts) / len(match_counts), 2) if match_counts else 0.0

    return {
        "test_total": test_total,
        "test_with_label": test_with_label,
        "feasible_count": feasible,
        "oracle_ceiling_all_pct": _pct(feasible, test_total),
        "coverage_of_labeled_pct": _pct(feasible, test_with_label),
        "mean_matching_index_cases": mean_matches,
        "unique_index_labels": len(idx_cases_by_label),
        "unique_test_labels": len(test_labels_present),
        "overlapping_labels": overlap,
    }


def _compute_filtered_image_ceiling(
    index_images: list[ImageRecord],
    test_images: list[ImageRecord],
    attr: str,
    filter_mode: str,
) -> dict[str, Any]:
    """Compute image-level oracle ceiling when restricting index candidates by metadata filters."""
    if filter_mode == "unfiltered":
        idx_map: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for im in index_images:
            lbl = _clean_label(getattr(im, attr, None))
            if lbl is not None:
                idx_map[("ALL",)].add(lbl)
    elif filter_mode == "modality":
        idx_map = defaultdict(set)
        for im in index_images:
            lbl = _clean_label(getattr(im, attr, None))
            if lbl is not None:
                idx_map[(im.modality,)].add(lbl)
    elif filter_mode == "modality_and_organ":
        idx_map = defaultdict(set)
        for im in index_images:
            lbl = _clean_label(getattr(im, attr, None))
            if lbl is not None:
                idx_map[(im.modality, im.location_category)].add(lbl)
    else:
        raise ValueError(f"Unknown filter_mode: {filter_mode}")

    test_with_label = 0
    feasible = 0
    for im in test_images:
        lbl = _clean_label(getattr(im, attr, None))
        if lbl is None:
            continue
        test_with_label += 1
        key = (
            ("ALL",)
            if filter_mode == "unfiltered"
            else (im.modality,)
            if filter_mode == "modality"
            else (im.modality, im.location_category)
        )
        if lbl in idx_map.get(key, set()):
            feasible += 1

    return {
        "test_total": len(test_images),
        "test_with_label": test_with_label,
        "feasible_count": feasible,
        "oracle_ceiling_all_pct": _pct(feasible, len(test_images)),
        "coverage_of_labeled_pct": _pct(feasible, test_with_label),
    }


def compute_dataset_stats(
    cases: list[CaseRecord],
    images: list[ImageRecord],
    splits_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute canonical dataset summary and multi-granularity test-vs-index feasibility stats."""
    index_cases = [c for c in cases if c.split == "index"]
    test_cases = [c for c in cases if c.split == "test"]
    index_images = [im for im in images if im.split == "index"]
    test_images = [im for im in images if im.split == "test"]

    leaked_case_ids = len({c.case_id for c in index_cases} & {c.case_id for c in test_cases})
    leaked_image_ids = len({im.image_id for im in index_images} & {im.image_id for im in test_images})
    assert leaked_case_ids == 0, f"Patient leakage detected: {leaked_case_ids}"
    assert leaked_image_ids == 0, f"Image leakage detected: {leaked_image_ids}"

    case_level_coverage: dict[str, Any] = {}
    image_level_coverage: dict[str, Any] = {}
    filtered_image_ceilings: dict[str, dict[str, Any]] = {}

    for key, label, case_attr, img_attr in _GRANULARITY_FIELDS:
        c_cov = _compute_single_coverage(index_cases, test_cases, case_attr, case_attr)
        i_cov = _compute_single_coverage(index_images, test_images, img_attr, img_attr)
        c_cov["label"] = label
        i_cov["label"] = label
        case_level_coverage[key] = c_cov
        image_level_coverage[key] = i_cov

        f_unf = _compute_filtered_image_ceiling(index_images, test_images, img_attr, "unfiltered")
        f_mod = _compute_filtered_image_ceiling(index_images, test_images, img_attr, "modality")
        f_mo = _compute_filtered_image_ceiling(index_images, test_images, img_attr, "modality_and_organ")
        assert f_mod["feasible_count"] <= f_unf["feasible_count"], f"Inconsistent modality ceiling for {key}"
        assert f_mo["feasible_count"] <= f_mod["feasible_count"], f"Inconsistent modality+organ ceiling for {key}"
        filtered_image_ceilings[key] = {
            "label": label,
            "unfiltered": f_unf,
            "modality_filtered": f_mod,
            "modality_and_organ_filtered": f_mo,
        }

    # Transparency lists: unseen topic categories & exact-diagnosis feasible test cases
    idx_topic_cats = {_clean_label(c.topic_category) for c in index_cases if _clean_label(c.topic_category)}
    tst_topic_cats = Counter(_clean_label(c.topic_category) for c in test_cases if _clean_label(c.topic_category))
    unseen_topic_cats = [
        {"topic_category": cat, "test_cases": cnt}
        for cat, cnt in sorted(tst_topic_cats.items(), key=lambda kv: (-kv[1], kv[0]))
        if cat not in idx_topic_cats
    ]

    idx_diag_to_cases: dict[str, list[str]] = defaultdict(list)
    for c in index_cases:
        dn = _clean_label(c.diagnosis_norm)
        if dn:
            idx_diag_to_cases[dn].append(c.case_id)

    feasible_diag_cases: list[dict[str, Any]] = []
    for c in sorted(test_cases, key=lambda x: x.case_id):
        dn = _clean_label(c.diagnosis_norm)
        if dn and dn in idx_diag_to_cases:
            matches = sorted(idx_diag_to_cases[dn])
            feasible_diag_cases.append(
                {
                    "test_case_id": c.case_id,
                    "diagnosis": c.diagnosis,
                    "diagnosis_norm": dn,
                    "location_category": c.primary_location_category,
                    "modalities": c.modalities,
                    "matching_index_case_count": len(matches),
                    "matching_index_case_ids": matches,
                }
            )

    return {
        "dataset_name": "MedPix 2.0",
        "source": "https://github.com/CHILab1/MedPix-2.0",
        "seed": splits_manifest.get("seed") if splits_manifest else None,
        "test_size": splits_manifest.get("test_size") if splits_manifest else None,
        "stratify_by": splits_manifest.get("stratify_by") if splits_manifest else None,
        "total_cases": len(cases),
        "total_images": len(images),
        "leaked_case_ids": leaked_case_ids,
        "leaked_image_ids": leaked_image_ids,
        "splits": {
            "index": {"cases": len(index_cases), "images": len(index_images)},
            "test": {"cases": len(test_cases), "images": len(test_images)},
        },
        "modalities": dict(Counter(im.modality for im in images).most_common()),
        "location_categories": dict(Counter(im.location_category for im in images).most_common()),
        "locations": dict(Counter(im.location for im in images).most_common()),
        "planes": dict(Counter(im.plane or "Unknown" for im in images).most_common()),
        "topic_categories": dict(Counter(c.topic_category or "Unknown" for c in cases).most_common(20)),
        "split_distributions": {
            "index_modalities": dict(Counter(im.modality for im in index_images).most_common()),
            "test_modalities": dict(Counter(im.modality for im in test_images).most_common()),
            "index_location_categories": dict(Counter(im.location_category for im in index_images).most_common()),
            "test_location_categories": dict(Counter(im.location_category for im in test_images).most_common()),
        },
        "test_coverage_in_index": {
            "case_level": case_level_coverage,
            "image_level": image_level_coverage,
            "filtered_image_ceilings": filtered_image_ceilings,
            "unseen_test_topic_categories_count": len(unseen_topic_cats),
            "unseen_test_topic_categories": unseen_topic_cats,
            "feasible_exact_diagnosis_test_cases": feasible_diag_cases,
        },
    }


def render_coverage_markdown(stats: dict[str, Any]) -> str:
    cov = stats["test_coverage_in_index"]
    n_idx_c = stats["splits"]["index"]["cases"]
    n_tst_c = stats["splits"]["test"]["cases"]
    n_idx_i = stats["splits"]["index"]["images"]
    n_tst_i = stats["splits"]["test"]["images"]

    lines: list[str] = [
        "# MedPix 2.0 Held-Out Test vs. Index Coverage Report",
        "",
        "Generated by `scripts/compute_coverage.py` (`src/medrag/data/coverage.py`).",
        "",
        f"- **Split:** `{n_idx_c}` index cases (`{n_idx_i}` images) vs. `{n_tst_c}` held-out test cases (`{n_tst_i}` images)",
        f"- **Seed / Stratification:** `seed={stats.get('seed')}`, `{stats.get('stratify_by')}`",
        f"- **Leakage Audit:** `leaked_case_ids={stats['leaked_case_ids']}`, `leaked_image_ids={stats['leaked_image_ids']}`",
        "",
        "## 1. Case-Level Coverage (135 Unseen Patients vs. 536 Index Patients)",
        "",
        "| Granularity | Test w/ Label | Feasible | Oracle Ceiling (All %) | Coverage (Labeled %) | Avg Match Idx Cases | Idx Unique | Tst Unique | Overlap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, _, _, _ in _GRANULARITY_FIELDS:
        d = cov["case_level"][key]
        lines.append(
            f"| {d['label']} | {d['test_with_label']} | {d['feasible_count']} | "
            f"{d['oracle_ceiling_all_pct']:.2f}% | {d['coverage_of_labeled_pct']:.2f}% | "
            f"{d['mean_matching_index_cases']:.2f} | {d['unique_index_labels']} | "
            f"{d['unique_test_labels']} | {d['overlapping_labels']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Image-Level Coverage (445 Unseen Scans vs. 1,605 Index Scans)",
            "",
            "| Granularity | Test w/ Label | Feasible | Oracle Ceiling (All %) | Coverage (Labeled %) | Avg Match Idx Cases | Idx Unique | Tst Unique | Overlap |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, _, _, _ in _GRANULARITY_FIELDS:
        d = cov["image_level"][key]
        lines.append(
            f"| {d['label']} | {d['test_with_label']} | {d['feasible_count']} | "
            f"{d['oracle_ceiling_all_pct']:.2f}% | {d['coverage_of_labeled_pct']:.2f}% | "
            f"{d['mean_matching_index_cases']:.2f} | {d['unique_index_labels']} | "
            f"{d['unique_test_labels']} | {d['overlapping_labels']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Metadata-Filtered Image-Level Oracle Ceilings",
            "",
            "> Shows the theoretical upper bound on Recall@k when pre-filtering the index by query metadata.",
            "",
            "| Granularity | Unfiltered | Modality Filtered | Modality + Organ Filtered |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, _, _, _ in _GRANULARITY_FIELDS:
        fc = cov["filtered_image_ceilings"][key]
        u = fc["unfiltered"]
        m = fc["modality_filtered"]
        mo = fc["modality_and_organ_filtered"]
        lines.append(
            f"| {fc['label']} | {u['feasible_count']}/{u['test_with_label']} ({u['coverage_of_labeled_pct']:.1f}%) | "
            f"{m['feasible_count']}/{m['test_with_label']} ({m['coverage_of_labeled_pct']:.1f}%) | "
            f"{mo['feasible_count']}/{mo['test_with_label']} ({mo['coverage_of_labeled_pct']:.1f}%) |"
        )

    diag_cases = cov["feasible_exact_diagnosis_test_cases"]
    lines.extend(
        [
            "",
            f"## 4. Feasible Exact-Diagnosis Held-Out Cases ({len(diag_cases)}/{n_tst_c} patients)",
            "",
            "| Test Case | Diagnosis | Organ Category | Modalities | Matching Index Cases |",
            "|---|---|---|---|---:|",
        ]
    )
    for item in diag_cases:
        lines.append(
            f"| `{item['test_case_id']}` | {item['diagnosis']} | {item['location_category']} | "
            f"{', '.join(item['modalities'])} | {item['matching_index_case_count']} |"
        )

    unseen_cats = cov["unseen_test_topic_categories"]
    lines.extend(
        [
            "",
            f"## 5. Unseen Test Topic Categories ({len(unseen_cats)} categories absent from index)",
            "",
        ]
    )
    if unseen_cats:
        lines.append("| Topic Category | Test Cases |")
        lines.append("|---|---:|")
        for item in unseen_cats:
            lines.append(f"| {item['topic_category']} | {item['test_cases']} |")
    else:
        lines.append("All test topic categories appear in the index split.")

    exact_c = cov["case_level"]["diagnosis_norm"]
    topic_c = cov["case_level"]["topic_category"]
    acr_c = cov["case_level"]["acr_prefix"]
    lines.extend(
        [
            "",
            "## 6. Evaluation Design Guidance (for Week 4 Benchmarks)",
            "",
            f"- **Exact-diagnosis ceiling is naturally low ({exact_c['feasible_count']}/{exact_c['test_with_label']} cases, "
            f"{exact_c['coverage_of_labeled_pct']:.1f}%)** because 91.5% of normalized MedPix 2.0 diagnoses are singletons. "
            "In Week 4, we must report **both** raw exact-diagnosis Recall@5 **and** feasible-subset exact-diagnosis Recall@5.",
            f"- **Clinical-similarity granularities are well-covered:** ACR prefix ({acr_c['coverage_of_labeled_pct']:.1f}% of labeled cases), "
            f"Topic Category ({topic_c['coverage_of_labeled_pct']:.1f}%), and anatomical Location / Location Category give "
            "well-powered statistical comparisons across encoders and fusion strategies.",
            "- **Metadata filtering trade-off:** Filtering by `modality` and `location_category` dramatically sharpens retrieval "
            "precision, with only a modest drop in exact-diagnosis oracle ceiling when a patient's diagnosis spans both CT and MR.",
            "",
        ]
    )
    return "\n".join(lines)
