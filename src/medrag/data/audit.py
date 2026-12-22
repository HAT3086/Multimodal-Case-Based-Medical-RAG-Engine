"""Comprehensive exploratory & integrity audit for raw MedPix 2.0 data."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_EMPTY_MARKERS = {"", "n/a", "na", "none", "null", "unknown", "not available", "-"}


def clean_text(value: Any) -> str | None:
    """Normalize whitespace and map placeholder strings (e.g. 'N/A', null) to None."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    if text.lower() in _EMPTY_MARKERS:
        return None
    return text


def normalize_diagnosis(value: str | None) -> str | None:
    """Lowercase alphanumeric normalization stripping parenthetical notes."""
    if not value:
        return None
    s = re.sub(r"\([^)]*\)", " ", value.lower())
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def extract_acr_prefix(acr_code: str | None) -> str | None:
    """Extract macro anatomical ACR prefix (e.g. '8.-1' -> '8', '1.3411' -> '1')."""
    if not acr_code:
        return None
    first = re.split(r"[,;/\s]+", acr_code.strip())[0]
    match = re.match(r"^(\d+)", first)
    return match.group(1) if match else None


def _numeric_summary(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 1),
        "median": round(float(np.median(arr)), 1),
        "mean": round(float(np.mean(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "max": round(float(np.max(arr)), 1),
    }


def _pct(part: int, total: int) -> float:
    return round((part / total) * 100.0, 2) if total > 0 else 0.0


def audit_medpix_raw(raw_dir: Path) -> dict[str, Any]:
    """Audit raw MedPix 2.0 JSON annotations and PNG images on disk."""
    case_topic_path = raw_dir / "Case_topic.json"
    descriptions_path = raw_dir / "Descriptions.json"
    images_dir = raw_dir / "images"

    if not case_topic_path.is_file() or not descriptions_path.is_file():
        raise FileNotFoundError(f"Expected Case_topic.json and Descriptions.json in {raw_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ directory in {raw_dir}")

    raw_cases: list[dict[str, Any]] = json.loads(case_topic_path.read_text(encoding="utf-8"))
    raw_descs: list[dict[str, Any]] = json.loads(descriptions_path.read_text(encoding="utf-8"))
    disk_pngs = sorted(p.name for p in images_dir.glob("*.png"))
    disk_stems = {name.removesuffix(".png") for name in disk_pngs}

    # --- 1. Observed Schema Keys ---
    case_top_keys = sorted({k for c in raw_cases for k in c.keys()})
    case_inner_keys = sorted({k for c in raw_cases for k in (c.get("Case") or {}).keys()})
    topic_inner_keys = sorted({k for c in raw_cases for k in (c.get("Topic") or {}).keys()})
    desc_top_keys = sorted({k for d in raw_descs for k in d.keys()})
    desc_inner_keys = sorted({k for d in raw_descs for k in (d.get("Description") or {}).keys()})

    # --- 2. Cross-Reference Integrity & Multi-Slice Distribution ---
    ct_stems_in_cases: set[str] = set()
    mr_stems_in_cases: set[str] = set()
    all_case_uids: set[str] = set()
    imgs_per_case: list[int] = []
    cases_with_both_ct_mr = 0
    cases_ct_only = 0
    cases_mr_only = 0
    cases_no_imgs = 0

    for c in raw_cases:
        uid = clean_text(c.get("U_id"))
        if uid:
            all_case_uids.add(uid)
        tac = [clean_text(x).removesuffix(".png") for x in (c.get("TAC") or []) if clean_text(x)]
        mri = [clean_text(x).removesuffix(".png") for x in (c.get("MRI") or []) if clean_text(x)]
        ct_stems_in_cases.update(tac)
        mr_stems_in_cases.update(mri)
        union_stems = set(tac) | set(mri)
        imgs_per_case.append(len(union_stems))
        if tac and mri:
            cases_with_both_ct_mr += 1
        elif tac:
            cases_ct_only += 1
        elif mri:
            cases_mr_only += 1
        else:
            cases_no_imgs += 1

    all_case_stems = ct_stems_in_cases | mr_stems_in_cases
    desc_stems: set[str] = set()
    desc_uids: set[str] = set()
    duplicate_desc_stems = 0
    seen_desc: set[str] = set()
    for d in raw_descs:
        uid = clean_text(d.get("U_id"))
        if uid:
            desc_uids.add(uid)
        stem = clean_text(d.get("image"))
        if stem:
            stem = stem.removesuffix(".png")
            if stem in seen_desc:
                duplicate_desc_stems += 1
            seen_desc.add(stem)
            desc_stems.add(stem)

    # PIL integrity, dimensions & color modes
    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()
    corrupt_images: list[dict[str, str]] = []
    for fname in disk_pngs:
        fpath = images_dir / fname
        try:
            with Image.open(fpath) as im:
                im.load()
                w, h = im.size
                widths.append(w)
                heights.append(h)
                modes[im.mode] += 1
        except Exception as exc:
            corrupt_images.append({"file": fname, "error": str(exc)})

    multi_image_cases = sum(1 for n in imgs_per_case if n >= 2)

    # --- 3. Modality & Imaging Metadata Balance ---
    type_counts = Counter(clean_text(d.get("Type")) or "MISSING" for d in raw_descs)
    modality_detail_counts = Counter(
        clean_text((d.get("Description") or {}).get("Modality")) or "MISSING" for d in raw_descs
    )
    plane_counts = Counter(
        clean_text((d.get("Description") or {}).get("Plane")) or "MISSING" for d in raw_descs
    )

    # --- 4. Organ / Location Taxonomy (Image-Level & Case-Level) ---
    img_loc_cat_counts = Counter(clean_text(d.get("Location Category")) or "MISSING" for d in raw_descs)
    img_loc_counts = Counter(clean_text(d.get("Location")) or "MISSING" for d in raw_descs)
    case_loc_cats: dict[str, list[str]] = defaultdict(list)
    case_locs: dict[str, list[str]] = defaultdict(list)
    for d in raw_descs:
        uid = clean_text(d.get("U_id"))
        if not uid:
            continue
        case_loc_cats[uid].append(clean_text(d.get("Location Category")) or "MISSING")
        case_locs[uid].append(clean_text(d.get("Location")) or "MISSING")
    case_primary_loc_cat = Counter(Counter(v).most_common(1)[0][0] for v in case_loc_cats.values())
    case_primary_loc = Counter(Counter(v).most_common(1)[0][0] for v in case_locs.values())

    # --- 5. ACR Codes & Topic Categories ---
    case_acr_present = 0
    case_acr_prefixes: Counter[str] = Counter()
    topic_category_counts: Counter[str] = Counter()
    for c in raw_cases:
        topic = c.get("Topic") or {}
        acr = clean_text(topic.get("ACR Code"))
        if acr:
            case_acr_present += 1
            pref = extract_acr_prefix(acr)
            case_acr_prefixes[pref or "unparsed"] += 1
        else:
            case_acr_prefixes["MISSING"] += 1
        topic_category_counts[clean_text(topic.get("Category")) or "MISSING"] += 1

    img_acr_present = 0
    img_acr_prefixes: Counter[str] = Counter()
    for d in raw_descs:
        acr = clean_text((d.get("Description") or {}).get("ACR Codes"))
        if acr:
            img_acr_present += 1
            pref = extract_acr_prefix(acr)
            img_acr_prefixes[pref or "unparsed"] += 1
        else:
            img_acr_prefixes["MISSING"] += 1

    # --- 6. Missing / Placeholder Field Audit + Text Word Lengths ---
    n_cases = len(raw_cases)
    n_descs = len(raw_descs)

    def _missing_stats(items: list[dict[str, Any]], section: str | None, keys: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        total = len(items)
        for k in keys:
            missing = 0
            for item in items:
                container = (item.get(section) or {}) if section else item
                if clean_text(container.get(k)) is None:
                    missing += 1
            out[k] = {"missing": missing, "present": total - missing, "missing_pct": _pct(missing, total)}
        return out

    missing_case_fields = _missing_stats(raw_cases, "Case", case_inner_keys)
    missing_topic_fields = _missing_stats(raw_cases, "Topic", topic_inner_keys)
    missing_desc_top = _missing_stats(raw_descs, None, ["Type", "U_id", "image", "Location", "Location Category"])
    missing_desc_inner = _missing_stats(raw_descs, "Description", desc_inner_keys)

    def _word_counts(items: list[dict[str, Any]], section: str, key: str) -> dict[str, float]:
        lens: list[int] = []
        for item in items:
            txt = clean_text((item.get(section) or {}).get(key))
            if txt:
                lens.append(len(txt.split()))
        return _numeric_summary(lens)

    text_lengths = {
        "Case.History": _word_counts(raw_cases, "Case", "History"),
        "Case.Exam": _word_counts(raw_cases, "Case", "Exam"),
        "Case.Findings": _word_counts(raw_cases, "Case", "Findings"),
        "Case.Differential Diagnosis": _word_counts(raw_cases, "Case", "Differential Diagnosis"),
        "Topic.Disease Discussion": _word_counts(raw_cases, "Topic", "Disease Discussion"),
        "Description.Caption": _word_counts(raw_descs, "Description", "Caption"),
    }

    # --- 7. Diagnosis & Topic Long-Tail Distribution ---
    raw_diags = []
    norm_diags = []
    raw_titles = []
    norm_titles = []
    for c in raw_cases:
        cd = clean_text((c.get("Case") or {}).get("Case Diagnosis")) or clean_text((c.get("Case") or {}).get("Title"))
        if cd:
            raw_diags.append(cd)
            nd = normalize_diagnosis(cd)
            if nd:
                norm_diags.append(nd)
        tt = clean_text((c.get("Topic") or {}).get("Title"))
        if tt:
            raw_titles.append(tt)
            nt = normalize_diagnosis(tt)
            if nt:
                norm_titles.append(nt)

    diag_freq = Counter(norm_diags)
    title_freq = Counter(norm_titles)

    def _tail_buckets(freq: Counter[str]) -> dict[str, Any]:
        unique_total = len(freq)
        b1 = sum(1 for v in freq.values() if v == 1)
        b2 = sum(1 for v in freq.values() if v == 2)
        b3_4 = sum(1 for v in freq.values() if 3 <= v <= 4)
        b5p = sum(1 for v in freq.values() if v >= 5)
        return {
            "unique_labels": unique_total,
            "singleton_1_case": b1,
            "singleton_pct": _pct(b1, unique_total),
            "freq_2_cases": b2,
            "freq_3_4_cases": b3_4,
            "freq_5_plus_cases": b5p,
            "top_15": [{"label": k, "count": v} for k, v in freq.most_common(15)],
        }

    try:
        portable_source = raw_dir.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        portable_source = raw_dir.name

    return {
        "dataset": "MedPix 2.0 (raw)",
        "source_dir": portable_source,
        "schema": {
            "case_topic_top_keys": case_top_keys,
            "case_inner_keys": case_inner_keys,
            "topic_inner_keys": topic_inner_keys,
            "descriptions_top_keys": desc_top_keys,
            "descriptions_inner_keys": desc_inner_keys,
        },
        "integrity": {
            "total_cases": n_cases,
            "unique_case_uids": len(all_case_uids),
            "total_descriptions": n_descs,
            "unique_desc_image_stems": len(desc_stems),
            "duplicate_desc_image_stems": duplicate_desc_stems,
            "total_png_files_on_disk": len(disk_pngs),
            "case_image_refs_total": len(all_case_stems),
            "case_refs_missing_on_disk": len(all_case_stems - disk_stems),
            "desc_refs_missing_on_disk": len(desc_stems - disk_stems),
            "disk_pngs_missing_in_cases": len(disk_stems - all_case_stems),
            "disk_pngs_missing_in_descs": len(disk_stems - desc_stems),
            "desc_uids_not_in_cases": len(desc_uids - all_case_uids),
            "case_uids_not_in_descs": len(all_case_uids - desc_uids),
            "cases_ct_only": cases_ct_only,
            "cases_mr_only": cases_mr_only,
            "cases_both_ct_and_mr": cases_with_both_ct_mr,
            "cases_no_images": cases_no_imgs,
            "multi_image_cases_ge2": multi_image_cases,
            "multi_image_cases_pct": _pct(multi_image_cases, n_cases),
            "images_per_case": _numeric_summary(imgs_per_case),
            "corrupt_images_count": len(corrupt_images),
            "corrupt_images_sample": corrupt_images[:10],
            "image_width_px": _numeric_summary(widths),
            "image_height_px": _numeric_summary(heights),
            "image_color_modes": dict(modes.most_common()),
        },
        "modality": {
            "type_counts": dict(type_counts.most_common()),
            "detail_top_15": dict(modality_detail_counts.most_common(15)),
            "detail_unique_count": len(modality_detail_counts),
            "plane_counts": dict(plane_counts.most_common()),
        },
        "organ_taxonomy": {
            "location_category_images": dict(img_loc_cat_counts.most_common()),
            "location_category_cases": dict(case_primary_loc_cat.most_common()),
            "location_images": dict(img_loc_counts.most_common()),
            "location_cases": dict(case_primary_loc.most_common()),
            "unique_locations": len([k for k in img_loc_counts if k != "MISSING"]),
        },
        "acr_and_topics": {
            "case_acr_present": case_acr_present,
            "case_acr_present_pct": _pct(case_acr_present, n_cases),
            "image_acr_present": img_acr_present,
            "image_acr_present_pct": _pct(img_acr_present, n_descs),
            "case_acr_prefix_counts": dict(case_acr_prefixes.most_common()),
            "image_acr_prefix_counts": dict(img_acr_prefixes.most_common()),
            "topic_category_counts": dict(topic_category_counts.most_common()),
            "unique_topic_categories": len([k for k in topic_category_counts if k != "MISSING"]),
        },
        "missing_fields": {
            "Case": missing_case_fields,
            "Topic": missing_topic_fields,
            "Descriptions_top": missing_desc_top,
            "Descriptions_inner": missing_desc_inner,
        },
        "text_word_lengths": text_lengths,
        "long_tail": {
            "unique_raw_diagnoses": len(set(raw_diags)),
            "diagnosis_normalized": _tail_buckets(diag_freq),
            "unique_raw_topic_titles": len(set(raw_titles)),
            "topic_title_normalized": _tail_buckets(title_freq),
        },
    }


def _md_kv_table(d: dict[str, int], total: int, col1: str, col2: str = "Count") -> list[str]:
    lines = [f"| {col1} | {col2} | % |", "|---|---:|---:|"]
    for k, v in d.items():
        lines.append(f"| {k} | {v} | {_pct(v, total):.2f}% |")
    return lines


def render_audit_markdown(audit: dict[str, Any]) -> str:
    ig = audit["integrity"]
    mod = audit["modality"]
    org = audit["organ_taxonomy"]
    acr = audit["acr_and_topics"]
    lt = audit["long_tail"]
    diag_lt = lt["diagnosis_normalized"]
    title_lt = lt["topic_title_normalized"]
    n_cases = ig["total_cases"]
    n_descs = ig["total_descriptions"]

    lines: list[str] = [
        "# MedPix 2.0 Raw Data Audit",
        "",
        "Generated by `scripts/audit_medpix.py` (`src/medrag/data/audit.py`).",
        "",
        "## 1. Schema & Integrity Checks",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total clinical cases (`Case_topic.json`) | {ig['total_cases']} ({ig['unique_case_uids']} unique `U_id`) |",
        f"| Total image descriptions (`Descriptions.json`) | {ig['total_descriptions']} ({ig['unique_desc_image_stems']} unique stems, {ig['duplicate_desc_image_stems']} duplicates) |",
        f"| Total PNG files on disk (`images/`) | {ig['total_png_files_on_disk']} |",
        f"| Case refs missing on disk / Desc refs missing on disk | {ig['case_refs_missing_on_disk']} / {ig['desc_refs_missing_on_disk']} |",
        f"| Disk PNGs unreferenced by `Case_topic` / `Descriptions` | {ig['disk_pngs_missing_in_cases']} / {ig['disk_pngs_missing_in_descs']} |",
        f"| `U_id` mismatch (in Desc only / in Case only) | {ig['desc_uids_not_in_cases']} / {ig['case_uids_not_in_descs']} |",
        f"| Cases with CT only / MR only / **both CT & MR** / none | {ig['cases_ct_only']} / {ig['cases_mr_only']} / **{ig['cases_both_ct_and_mr']}** / {ig['cases_no_images']} |",
        f"| Multi-image cases (`>=2` scans per patient) | {ig['multi_image_cases_ge2']} ({ig['multi_image_cases_pct']}%) |",
        f"| Images per case (`min / median / mean / p90 / max`) | {ig['images_per_case']['min']:.0f} / {ig['images_per_case']['median']:.1f} / {ig['images_per_case']['mean']:.2f} / {ig['images_per_case']['p90']:.1f} / {ig['images_per_case']['max']:.0f} |",
        f"| Corrupt PNG files (PIL `load()` check) | {ig['corrupt_images_count']} |",
        f"| Image width px (`min / median / p90 / max`) | {ig['image_width_px']['min']:.0f} / {ig['image_width_px']['median']:.0f} / {ig['image_width_px']['p90']:.0f} / {ig['image_width_px']['max']:.0f} |",
        f"| Image height px (`min / median / p90 / max`) | {ig['image_height_px']['min']:.0f} / {ig['image_height_px']['median']:.0f} / {ig['image_height_px']['p90']:.0f} / {ig['image_height_px']['max']:.0f} |",
        f"| Image color modes | `{ig['image_color_modes']}` |",
        "",
        "Observed JSON keys:",
        f"- `Case_topic.json` top-level: `{audit['schema']['case_topic_top_keys']}`",
        f"- `Case_topic.json` -> `Case`: `{audit['schema']['case_inner_keys']}`",
        f"- `Case_topic.json` -> `Topic`: `{audit['schema']['topic_inner_keys']}`",
        f"- `Descriptions.json` top-level: `{audit['schema']['descriptions_top_keys']}` *(note Title Case `Location` / `Location Category`)*",
        f"- `Descriptions.json` -> `Description`: `{audit['schema']['descriptions_inner_keys']}`",
        "",
        "## 2. Modality & Plane Balance",
        "",
        "### Macro Modality (`Type`, image-level)",
        *_md_kv_table(mod["type_counts"], n_descs, "Modality"),
        "",
        f"### Fine-Grained Modality Detail (Top 15 of {mod['detail_unique_count']})",
        *_md_kv_table(mod["detail_top_15"], n_descs, "Description.Modality"),
        "",
        "### Imaging Plane",
        *_md_kv_table(mod["plane_counts"], n_descs, "Plane"),
        "",
        "## 3. Organ / Location Taxonomy",
        "",
        "### Macro Organ (`Location Category`, image-level)",
        *_md_kv_table(org["location_category_images"], n_descs, "Location Category"),
        "",
        "### Macro Organ (`Location Category`, case-level primary)",
        *_md_kv_table(org["location_category_cases"], n_cases, "Location Category"),
        "",
        f"### Fine Anatomical Location (`Location`, image-level — {org['unique_locations']} unique)",
        *_md_kv_table(org["location_images"], n_descs, "Location"),
        "",
        "## 4. ACR Codes & Topic Categories",
        "",
        f"- Case-level `Topic.ACR Code` present: **{acr['case_acr_present']}/{n_cases} ({acr['case_acr_present_pct']}%)**",
        f"- Image-level `Description.ACR Codes` present: **{acr['image_acr_present']}/{n_descs} ({acr['image_acr_present_pct']}%)**",
        "",
        "### Image-Level ACR Anatomical Prefix",
        *_md_kv_table(acr["image_acr_prefix_counts"], n_descs, "ACR Prefix"),
        "",
        f"### Topic Categories (case-level — {acr['unique_topic_categories']} unique)",
        *_md_kv_table(acr["topic_category_counts"], n_cases, "Topic.Category"),
        "",
        "## 5. Missing / Placeholder Field Audit & Text Lengths",
        "",
        "> Values matching `null`, empty string, `N/A`, `NA`, `none`, `unknown`, `-` are counted as missing.",
        "",
        "| Section | Field | Missing | Present | Missing % |",
        "|---|---|---:|---:|---:|",
    ]

    for sec_name, fields in audit["missing_fields"].items():
        for fname, st in fields.items():
            lines.append(f"| `{sec_name}` | `{fname}` | {st['missing']} | {st['present']} | {st['missing_pct']:.2f}% |")

    lines.extend(
        [
            "",
            "### Text Field Word-Count Distribution (non-missing entries)",
            "",
            "| Field | Count | Min | Median | Mean | p90 | Max |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fname, st in audit["text_word_lengths"].items():
        lines.append(
            f"| `{fname}` | {st['count']} | {st['min']:.0f} | {st['median']:.1f} | "
            f"{st['mean']:.1f} | {st['p90']:.1f} | {st['max']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Diagnosis & Topic Long-Tail Distribution",
            "",
            "| Label Granularity | Unique Raw | Unique Norm | Singletons (1 case) | 2 cases | 3–4 cases | 5+ cases |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| `Case Diagnosis` | {lt['unique_raw_diagnoses']} | {diag_lt['unique_labels']} | "
            f"{diag_lt['singleton_1_case']} ({diag_lt['singleton_pct']}%) | {diag_lt['freq_2_cases']} | "
            f"{diag_lt['freq_3_4_cases']} | {diag_lt['freq_5_plus_cases']} |",
            f"| `Topic.Title` | {lt['unique_raw_topic_titles']} | {title_lt['unique_labels']} | "
            f"{title_lt['singleton_1_case']} ({title_lt['singleton_pct']}%) | {title_lt['freq_2_cases']} | "
            f"{title_lt['freq_3_4_cases']} | {title_lt['freq_5_plus_cases']} |",
            "",
            "### Top 15 Normalized Diagnoses (case-level)",
            "| Diagnosis (normalized) | Cases |",
            "|---|---:|",
        ]
    )
    for item in diag_lt["top_15"]:
        lines.append(f"| {item['label']} | {item['count']} |")

    lines.extend(
        [
            "",
            "## 7. Engineering & Research Implications",
            "",
            f"- **Strict Patient-Level Split Required:** {ig['multi_image_cases_pct']}% of cases have 2+ images "
            f"(up to {ig['images_per_case']['max']:.0f} slices, with {ig['cases_both_ct_and_mr']} cases spanning **both CT and MR**). "
            "A random image-level split would severely leak patients across train/test.",
            f"- **Case-Level Deduplication in Retrieval:** Without deduplicating retrieved points by `U_id`, top-5 results "
            "would collapse onto multiple slices from the same patient case.",
            f"- **Long-Tail Diagnosis Ceiling:** {diag_lt['singleton_pct']}% of normalized diagnoses appear in only **1 case**. "
            "Exact-diagnosis Recall@5 alone under-measures retrieval quality; Week 1 Bullet 5 & Week 4 benchmarks must report "
            "multi-granularity metrics (`Location Category`, `Location`, `Topic.Category`, `ACR Prefix`, and feasible exact diagnosis).",
            "- **Encoder Text-Budget Trade-off:** Combined `Findings` + `Caption` + `History` easily exceeds MedSigLIP's **64-token** "
            "limit (where ~1 word ≈ 1.3 subword tokens). Week 2 should feed a compact high-signal text view to MedSigLIP and the full "
            "clinical view to BiomedCLIP (256 tokens).",
            "- **Pre-Diagnosis Query Hygiene:** `Case.Exam` has high missingness while `Case.History` is densely populated; "
            "`query_text_clinical` (Bullet 4) must strictly exclude `Findings`, `Caption`, `Case Diagnosis`, `Title`, and `Topic`.",
            "- **Image Resolution Note:** Auditing actual PNG pixel dimensions vs. encoder input sizes (`224px` BiomedCLIP vs. "
            "`448px` MedSigLIP) motivates testing whether higher visual resolution improves fine-grained radiology retrieval.",
            "",
        ]
    )
    return "\n".join(lines)
