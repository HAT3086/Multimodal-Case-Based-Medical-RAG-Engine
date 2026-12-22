"""Deterministic, leak-free patient-level (U_id) stratified train/index vs. test splitting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedShuffleSplit

from medrag.data.audit import clean_text
from medrag.data.text_views import normalize_location, normalize_modality


def deterministic_mode(values: list[str], default: str = "Unknown") -> str:
    """Return most frequent value, breaking ties alphabetically for full determinism."""
    if not values:
        return default
    counts = Counter(values)
    # Sort by (-count, label) so ties always resolve identically
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def build_case_summaries(raw_dir: Path) -> list[dict[str, Any]]:
    """Build deterministic per-case summaries validated against PNG files on disk."""
    case_topic_path = raw_dir / "Case_topic.json"
    descriptions_path = raw_dir / "Descriptions.json"
    images_dir = raw_dir / "images"

    if not case_topic_path.is_file() or not descriptions_path.is_file():
        raise FileNotFoundError(f"Expected Case_topic.json and Descriptions.json in {raw_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Expected images/ directory in {raw_dir}")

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

    summaries: list[dict[str, Any]] = []
    case_map = {clean_text(c.get("U_id")): c for c in raw_cases if clean_text(c.get("U_id"))}

    for uid in sorted(case_map.keys()):
        c = case_map[uid]
        candidate_stems: set[str] = set(stems_by_uid.get(uid, set()))
        for key in ("TAC", "MRI"):
            for item in c.get(key) or []:
                s = clean_text(item)
                if s:
                    candidate_stems.add(s.removesuffix(".png"))

        valid_stems = sorted(s for s in candidate_stems if (images_dir / f"{s}.png").is_file())
        if not valid_stems:
            continue

        loc_cats: list[str] = []
        modalities: set[str] = set()
        for s in valid_stems:
            d = desc_by_stem.get(s, {})
            inner = d.get("Description") or {}
            loc_cats.append(normalize_location(d.get("Location Category") or d.get("location category")))
            mod = normalize_modality(d.get("Type"), inner.get("Modality"))
            if mod in {"CT", "MR"}:
                modalities.add(mod)

        if "CT" in modalities and "MR" in modalities:
            modality_profile = "CT+MR"
        elif "CT" in modalities:
            modality_profile = "CT"
        elif "MR" in modalities:
            modality_profile = "MR"
        else:
            modality_profile = "Unknown"

        summaries.append(
            {
                "case_id": uid,
                "image_ids": valid_stems,
                "image_count": len(valid_stems),
                "primary_location_category": deterministic_mode(loc_cats),
                "modality_profile": modality_profile,
            }
        )

    return summaries


def _compute_balance(
    items: list[dict[str, Any]],
    index_ids: set[str],
    test_ids: set[str],
    field: str,
) -> dict[str, dict[str, Any]]:
    idx_case_cnt: Counter[str] = Counter()
    tst_case_cnt: Counter[str] = Counter()
    idx_img_cnt: Counter[str] = Counter()
    tst_img_cnt: Counter[str] = Counter()

    for it in items:
        key = str(it[field])
        if it["case_id"] in index_ids:
            idx_case_cnt[key] += 1
            idx_img_cnt[key] += int(it["image_count"])
        elif it["case_id"] in test_ids:
            tst_case_cnt[key] += 1
            tst_img_cnt[key] += int(it["image_count"])

    all_keys = sorted(set(idx_case_cnt) | set(tst_case_cnt))
    idx_total_cases = max(sum(idx_case_cnt.values()), 1)
    tst_total_cases = max(sum(tst_case_cnt.values()), 1)
    idx_total_imgs = max(sum(idx_img_cnt.values()), 1)
    tst_total_imgs = max(sum(tst_img_cnt.values()), 1)

    balance: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        ic, tc = idx_case_cnt[k], tst_case_cnt[k]
        ii, ti = idx_img_cnt[k], tst_img_cnt[k]
        balance[k] = {
            "index_cases": ic,
            "test_cases": tc,
            "index_case_pct": round((ic / idx_total_cases) * 100.0, 2),
            "test_case_pct": round((tc / tst_total_cases) * 100.0, 2),
            "test_fraction_of_stratum_cases": round((tc / max(ic + tc, 1)) * 100.0, 2),
            "index_images": ii,
            "test_images": ti,
            "index_image_pct": round((ii / idx_total_imgs) * 100.0, 2),
            "test_image_pct": round((ti / tst_total_imgs) * 100.0, 2),
        }
    return balance


def stratified_patient_split(
    case_summaries: list[dict[str, Any]],
    test_size: float = 0.2,
    seed: int = 42,
    min_stratum_count: int = 5,
) -> dict[str, Any]:
    """Split cases strictly by unique U_id, stratified jointly on organ category & modality profile."""
    if not case_summaries:
        raise ValueError("case_summaries is empty.")
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    ordered = sorted(case_summaries, key=lambda c: c["case_id"])
    case_ids = [c["case_id"] for c in ordered]
    assert len(case_ids) == len(set(case_ids)), "Duplicate U_id detected in case_summaries!"

    # Joint stratification key: macro organ category + modality profile (CT / MR / CT+MR)
    joint_keys = [f"{c['primary_location_category']}|{c['modality_profile']}" for c in ordered]
    joint_counts = Counter(joint_keys)

    # Gracefully fall back rare joint strata to primary_location_category
    strata = [
        jk if joint_counts[jk] >= min_stratum_count else c["primary_location_category"]
        for jk, c in zip(joint_keys, ordered)
    ]
    strata_counts = Counter(strata)
    strata = [s if strata_counts[s] >= 2 else "__rare__" for s in strata]
    final_counts = Counter(strata)
    if final_counts.get("__rare__", 0) == 1:
        largest = final_counts.most_common(1)[0][0]
        if largest != "__rare__":
            strata = [largest if s == "__rare__" else s for s in strata]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_train, idx_test = next(splitter.split(case_ids, strata))

    index_case_ids = {case_ids[i] for i in idx_train}
    test_case_ids = {case_ids[i] for i in idx_test}

    index_image_ids: set[str] = set()
    test_image_ids: set[str] = set()
    total_images = 0
    for c in ordered:
        imgs = set(c["image_ids"])
        total_images += len(imgs)
        if c["case_id"] in index_case_ids:
            index_image_ids.update(imgs)
        else:
            test_image_ids.update(imgs)

    # Hard zero-leakage and conservation assertions
    leaked_cases = index_case_ids & test_case_ids
    leaked_images = index_image_ids & test_image_ids
    assert not leaked_cases, f"Patient-level leakage detected: {sorted(leaked_cases)[:5]}"
    assert not leaked_images, f"Image-level leakage detected: {sorted(leaked_images)[:5]}"
    assert len(index_case_ids) + len(test_case_ids) == len(ordered), "Case count conservation failed!"
    assert len(index_image_ids) + len(test_image_ids) == total_images, "Image count conservation failed!"

    case_to_split = {cid: ("index" if cid in index_case_ids else "test") for cid in case_ids}

    return {
        "seed": seed,
        "test_size": test_size,
        "min_stratum_count": min_stratum_count,
        "stratify_by": "primary_location_category|modality_profile (fallback: primary_location_category)",
        "leaked_case_ids": len(leaked_cases),
        "leaked_image_ids": len(leaked_images),
        "counts": {
            "total_cases": len(ordered),
            "total_images": total_images,
            "index_cases": len(index_case_ids),
            "test_cases": len(test_case_ids),
            "index_case_pct": round((len(index_case_ids) / len(ordered)) * 100.0, 2),
            "test_case_pct": round((len(test_case_ids) / len(ordered)) * 100.0, 2),
            "index_images": len(index_image_ids),
            "test_images": len(test_image_ids),
            "index_image_pct": round((len(index_image_ids) / total_images) * 100.0, 2),
            "test_image_pct": round((len(test_image_ids) / total_images) * 100.0, 2),
        },
        "balance_by_location_category": _compute_balance(
            ordered, index_case_ids, test_case_ids, "primary_location_category"
        ),
        "balance_by_modality_profile": _compute_balance(
            ordered, index_case_ids, test_case_ids, "modality_profile"
        ),
        "index_case_ids": sorted(index_case_ids),
        "test_case_ids": sorted(test_case_ids),
        "case_to_split": case_to_split,
    }


def save_splits(manifest: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_splits(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest not found at {path}. Run `python scripts/create_splits.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))
