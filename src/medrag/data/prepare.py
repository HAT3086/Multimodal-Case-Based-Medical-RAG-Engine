"""Build processed MedPix 2.0 CaseRecord and ImageRecord JSONL files using frozen patient-level splits."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from medrag.data.audit import clean_text, extract_acr_prefix, normalize_diagnosis
from medrag.data.schemas import CaseRecord, ImageRecord
from medrag.data.splits import deterministic_mode, load_splits
from medrag.data.text_views import (
    audit_text_separation,
    build_index_text_compact,
    build_index_text_full,
    build_query_text_clinical,
    normalize_location,
    normalize_modality,
)


def build_processed_records(
    raw_dir: Path,
    splits_path: Path,
) -> tuple[list[CaseRecord], list[ImageRecord], dict[str, Any]]:
    """Join raw MedPix 2.0 JSONs with frozen splits.json and build separated text views."""
    manifest = load_splits(splits_path)
    case_to_split: dict[str, str] = manifest["case_to_split"]

    case_topic_path = raw_dir / "Case_topic.json"
    descriptions_path = raw_dir / "Descriptions.json"
    images_dir = raw_dir / "images"

    raw_cases: list[dict[str, Any]] = json.loads(case_topic_path.read_text(encoding="utf-8"))
    raw_descs: list[dict[str, Any]] = json.loads(descriptions_path.read_text(encoding="utf-8"))

    desc_by_stem: dict[str, dict[str, Any]] = {}
    stems_by_uid: dict[str, set[str]] = defaultdict(set)
    for d in raw_descs:
        uid = clean_text(d.get("U_id"))
        stem = clean_text(d.get("image"))
        if not uid or not stem:
            continue
        stem = stem.removesuffix(".png")
        desc_by_stem[stem] = d
        stems_by_uid[uid].add(stem)

    case_map = {clean_text(c.get("U_id")): c for c in raw_cases if clean_text(c.get("U_id"))}

    missing_in_manifest = sorted(set(case_map.keys()) - set(case_to_split.keys()))
    if missing_in_manifest:
        raise ValueError(f"Cases present in raw data but missing in splits.json: {missing_in_manifest[:5]}")

    case_records: list[CaseRecord] = []
    image_records: list[ImageRecord] = []

    for uid in sorted(case_map.keys()):
        split = case_to_split[uid]
        c = case_map[uid]
        case_dict = c.get("Case") or {}
        topic_dict = c.get("Topic") or {}

        candidate_stems: set[str] = set(stems_by_uid.get(uid, set()))
        for key in ("TAC", "MRI"):
            for item in c.get(key) or []:
                s = clean_text(item)
                if s:
                    candidate_stems.add(s.removesuffix(".png"))
        valid_stems = sorted(s for s in candidate_stems if (images_dir / f"{s}.png").is_file())
        if not valid_stems:
            continue

        title = clean_text(case_dict.get("Title"))
        case_diag = clean_text(case_dict.get("Case Diagnosis")) or title
        topic_title = clean_text(topic_dict.get("Title"))
        topic_category = clean_text(topic_dict.get("Category"))
        history = clean_text(case_dict.get("History"))
        exam = clean_text(case_dict.get("Exam"))
        findings = clean_text(case_dict.get("Findings"))
        diff_diag = clean_text(case_dict.get("Differential Diagnosis"))
        diag_by = clean_text(case_dict.get("Diagnosis By"))
        discussion = clean_text(topic_dict.get("Disease Discussion"))
        case_acr = clean_text(topic_dict.get("ACR Code"))

        ages: list[str] = []
        sexes: list[str] = []
        loc_cats: list[str] = []
        locs: list[str] = []
        modalities: set[str] = set()
        case_img_records: list[ImageRecord] = []

        for s in valid_stems:
            d = desc_by_stem.get(s, {})
            inner = d.get("Description") or {}

            modality_detail = clean_text(inner.get("Modality"))
            modality = normalize_modality(d.get("Type"), modality_detail)
            plane = clean_text(inner.get("Plane"))
            loc_cat = normalize_location(d.get("Location Category") or d.get("location category"))
            loc = normalize_location(d.get("Location") or d.get("location"))
            age = clean_text(inner.get("Age"))
            sex = clean_text(inner.get("Sex"))
            caption = clean_text(inner.get("Caption"))
            img_acr = clean_text(inner.get("ACR Codes")) or case_acr
            acr_prefix = extract_acr_prefix(img_acr)

            if age:
                ages.append(age)
            if sex:
                sexes.append(sex)
            loc_cats.append(loc_cat)
            locs.append(loc)
            modalities.add(modality)

            q_text = build_query_text_clinical(age=age, sex=sex, history=history, exam=exam)

            # Structural guarantee: held-out test records NEVER carry indexed reference text views
            if split == "index":
                idx_full: str | None = build_index_text_full(
                    modality=modality,
                    modality_detail=modality_detail,
                    plane=plane,
                    location_category=loc_cat,
                    location=loc,
                    diagnosis=case_diag,
                    caption=caption,
                    findings=findings,
                    history=history,
                )
                idx_compact: str | None = build_index_text_compact(
                    modality=modality,
                    location=loc,
                    diagnosis=case_diag,
                    caption=caption,
                    findings=findings,
                )
            else:
                idx_full = None
                idx_compact = None

            case_img_records.append(
                ImageRecord(
                    image_id=s,
                    image_filename=f"{s}.png",
                    case_id=uid,
                    split=split,  # type: ignore[arg-type]
                    modality=modality,
                    modality_detail=modality_detail,
                    plane=plane,
                    location_category=loc_cat,
                    location=loc,
                    age=age,
                    sex=sex,
                    caption=caption,
                    acr_code=img_acr,
                    acr_prefix=acr_prefix,
                    diagnosis=case_diag,
                    diagnosis_norm=normalize_diagnosis(case_diag),
                    topic_title=topic_title,
                    topic_title_norm=normalize_diagnosis(topic_title),
                    topic_category=topic_category,
                    history=history,
                    exam=exam,
                    findings=findings,
                    differential_diagnosis=diff_diag,
                    query_text_clinical=q_text,
                    index_text_full=idx_full,
                    index_text_compact=idx_compact,
                )
            )

        case_age = deterministic_mode(ages, default="") or None
        case_sex = deterministic_mode(sexes, default="") or None
        case_query_text = build_query_text_clinical(age=case_age, sex=case_sex, history=history, exam=exam)

        case_records.append(
            CaseRecord(
                case_id=uid,
                split=split,  # type: ignore[arg-type]
                title=title,
                diagnosis=case_diag,
                diagnosis_norm=normalize_diagnosis(case_diag),
                differential_diagnosis=diff_diag,
                diagnosis_by=diag_by,
                history=history,
                exam=exam,
                findings=findings,
                topic_title=topic_title,
                topic_title_norm=normalize_diagnosis(topic_title),
                topic_category=topic_category,
                disease_discussion=discussion,
                acr_code=case_acr,
                acr_prefix=extract_acr_prefix(case_acr),
                primary_location_category=deterministic_mode(loc_cats),
                primary_location=deterministic_mode(locs),
                modalities=sorted(modalities),
                image_ids=[r.image_id for r in case_img_records],
                image_filenames=[r.image_filename for r in case_img_records],
                query_text_clinical=case_query_text,
            )
        )
        image_records.extend(case_img_records)

    # Conservation & disjointness assertions against frozen split manifest
    idx_cases = {c.case_id for c in case_records if c.split == "index"}
    tst_cases = {c.case_id for c in case_records if c.split == "test"}
    assert idx_cases.isdisjoint(tst_cases), "Patient-level leakage detected!"
    assert len(case_records) == manifest["counts"]["total_cases"]
    assert len(image_records) == manifest["counts"]["total_images"]

    separation_audit = audit_text_separation(image_records)
    assert separation_audit["test_records_with_index_text"] == 0
    assert separation_audit["index_records_missing_index_text"] == 0
    assert separation_audit["forbidden_query_prefix_violations"] == 0

    return case_records, image_records, separation_audit


def write_jsonl(records: list[CaseRecord] | list[ImageRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")


def load_cases_jsonl(path: Path) -> list[CaseRecord]:
    with path.open("r", encoding="utf-8") as f:
        return [CaseRecord.model_validate_json(line) for line in f if line.strip()]


def load_images_jsonl(path: Path) -> list[ImageRecord]:
    with path.open("r", encoding="utf-8") as f:
        return [ImageRecord.model_validate_json(line) for line in f if line.strip()]
