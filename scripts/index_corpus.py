"""Index the MedPix 2.0 `index` split into Qdrant for BiomedCLIP and/or MedSigLIP-448."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from medrag.config import Settings, get_settings
from medrag.data.prepare import load_images_jsonl
from medrag.data.schemas import ImageRecord
from medrag.encoders import (
    MedSigLIPAccessError,
    MedicalBM25Encoder,
    clear_encoder_cache,
    get_encoder,
)
from medrag.retrieval import FusionMode, HybridRetriever, RetrievalFilters
from medrag.vectordb import MedPixQdrantStore, build_point_struct

DEFAULT_BATCH_SIZES: dict[str, int] = {
    "biomedclip": 32,
    "medsiglip": 16,
}


def load_or_fit_bm25(
    index_records: list[ImageRecord],
    vocab_path: Path,
    refit: bool = False,
) -> MedicalBM25Encoder:
    if vocab_path.is_file() and not refit:
        bm25 = MedicalBM25Encoder.load(vocab_path)
        print(
            f"[index_corpus] Loaded BM25 vocab ({len(bm25.vocab)} terms, "
            f"source_split={bm25.source_split}, num_docs={bm25.num_docs}) from {vocab_path.name}"
        )
        if bm25.source_split != "index":
            raise ValueError(f"Refusing BM25 vocab fit on non-index split: {bm25.source_split}")
        return bm25

    bm25 = MedicalBM25Encoder.fit_from_records(index_records)
    bm25.save(vocab_path)
    print(f"[index_corpus] Fit & saved BM25 vocab ({len(bm25.vocab)} terms, index split ONLY) -> {vocab_path.name}")
    return bm25


def _load_rgb_images(records: list[ImageRecord], images_dir: Path) -> tuple[list[ImageRecord], list[Image.Image]]:
    valid_recs: list[ImageRecord] = []
    pil_images: list[Image.Image] = []
    for rec in records:
        path = images_dir / rec.image_filename
        try:
            with Image.open(path) as im:
                pil_images.append(im.convert("RGB"))
            valid_recs.append(rec)
        except Exception as exc:
            print(f"[index_corpus] WARNING: skipping unreadable image {path.name}: {exc}")
    return valid_recs, pil_images


def _run_smoke_test(
    retriever: HybridRetriever,
    test_records: list[ImageRecord],
    images_dir: Path,
) -> dict[str, Any]:
    # Pick a clean held-out Thorax CT case with pre-diagnosis notes (fallback to first test case)
    sample = next(
        (r for r in test_records if r.modality == "CT" and r.location_category == "Thorax" and len(r.query_text_clinical.split()) >= 10),
        test_records[0],
    )
    with Image.open(images_dir / sample.image_filename) as im:
        q_img = im.convert("RGB")

    # Warm-up query
    _ = retriever.retrieve(
        image=q_img,
        clinical_notes=sample.query_text_clinical,
        fusion_mode=FusionMode.RRF_HYBRID,
        top_k=5,
        filters=RetrievalFilters(modality=sample.modality, location_category=sample.location_category),
    )

    res = retriever.retrieve(
        image=q_img,
        clinical_notes=sample.query_text_clinical,
        fusion_mode=FusionMode.RRF_HYBRID,
        top_k=5,
        filters=RetrievalFilters(modality=sample.modality, location_category=sample.location_category),
    )
    cids = [c.case_id for c in res.cases]
    assert len(cids) == len(set(cids)), f"Duplicate case_id in smoke test: {cids}"
    assert sample.case_id not in cids, f"Leakage! Held-out test case {sample.case_id} appeared in index!"

    print(
        f"  [smoke_test] Query [{sample.case_id} | {sample.modality} | {sample.location_category} | "
        f"GT={sample.diagnosis}] -> {res.latency.total_ms:.1f} ms "
        f"(enc={res.latency.encode_ms:.1f}, qdrant={res.latency.search_ms:.1f}, fuse={res.latency.fusion_ms:.1f})"
    )
    for c in res.cases:
        print(
            f"    #{c.rank} {c.case_id} [{c.modality}/{c.location}] "
            f"vis={c.visual_score} txt={c.text_score} lex={c.lexical_score} — {c.diagnosis}"
        )

    return {
        "query_case_id": sample.case_id,
        "query_image_id": sample.image_id,
        "query_diagnosis": sample.diagnosis,
        "latency_ms": res.latency.model_dump(),
        "top5_case_ids": cids,
        "top1_diagnosis": res.cases[0].diagnosis if res.cases else None,
        "unique_cases_returned": len(cids),
    }


def index_single_encoder(
    encoder_name: str,
    valid_records: list[ImageRecord],
    pil_images: list[Image.Image],
    test_records: list[ImageRecord],
    bm25: MedicalBM25Encoder,
    store: MedPixQdrantStore,
    settings: Settings,
    batch_size: int,
    recreate: bool,
    smoke_test: bool,
) -> dict[str, Any]:
    assert all(r.split == "index" for r in valid_records), "Leakage guard: non-index record passed to indexer!"

    print(f"\n[index_corpus] === Indexing '{encoder_name}' (batch_size={batch_size}) ===")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    encoder = get_encoder(encoder_name, settings=settings)
    load_sec = time.perf_counter() - t_load
    print(
        f"[index_corpus] Loaded {encoder.model_id} on {encoder.device} "
        f"(dim={encoder.embedding_dim}, img={encoder.image_size}px, tok={encoder.max_text_tokens}, "
        f"text_field={encoder.recommended_text_field}) in {load_sec:.2f}s"
    )

    collection = settings.collection_name(encoder_name)
    store.ensure_collection(collection, dim=encoder.embedding_dim, recreate=recreate)

    # Encode images in batches
    t_img = time.perf_counter()
    img_batches: list[np.ndarray] = []
    for i in tqdm(range(0, len(pil_images), batch_size), desc=f"{encoder_name} images"):
        img_batches.append(encoder.encode_images(pil_images[i : i + batch_size], batch_size=batch_size))
    img_embeddings = np.vstack(img_batches)
    img_sec = time.perf_counter() - t_img
    img_ips = len(valid_records) / max(img_sec, 1e-6)
    print(f"[index_corpus] Encoded {len(valid_records)} images in {img_sec:.2f}s ({img_ips:.1f} img/s)")

    # Encode encoder-appropriate clinical reference texts
    ref_texts = [encoder.select_index_text(r) for r in valid_records]
    t_txt = time.perf_counter()
    txt_batches: list[np.ndarray] = []
    txt_bs = 64
    for i in tqdm(range(0, len(ref_texts), txt_bs), desc=f"{encoder_name} texts"):
        txt_batches.append(encoder.encode_texts(ref_texts[i : i + txt_bs], batch_size=txt_bs))
    txt_embeddings = np.vstack(txt_batches)
    txt_sec = time.perf_counter() - t_txt
    txt_tps = len(valid_records) / max(txt_sec, 1e-6)
    print(f"[index_corpus] Encoded {len(valid_records)} texts in {txt_sec:.2f}s ({txt_tps:.1f} txt/s)")

    # Build points & upsert into Qdrant
    t_up = time.perf_counter()
    points = [
        build_point_struct(
            record=rec,
            image_vector=img_embeddings[i].tolist(),
            text_vector=txt_embeddings[i].tolist(),
            lexical_sparse=bm25.encode_document(rec.index_text_full or ""),
        )
        for i, rec in enumerate(valid_records)
    ]
    store.upsert_points(collection, points, batch_size=128)
    upsert_sec = time.perf_counter() - t_up

    total_pts = store.count_points(collection)
    assert total_pts == len(valid_records), f"Expected {len(valid_records)} points in '{collection}', found {total_pts}"
    unique_cases = len({r.case_id for r in valid_records})
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    print(
        f"[index_corpus] Upserted {total_pts} points ({unique_cases} unique cases) into '{collection}' "
        f"in {upsert_sec:.2f}s | peak_vram={peak_vram_mb:.1f} MB"
    )

    smoke_summary = None
    if smoke_test and test_records:
        retriever = HybridRetriever(store=store, encoder=encoder, collection_name=collection, bm25=bm25)
        smoke_summary = _run_smoke_test(retriever, test_records, settings.images_dir)

    return {
        "encoder": encoder_name,
        "collection": collection,
        "model_id": encoder.model_id,
        "device": encoder.device,
        "embedding_dim": encoder.embedding_dim,
        "image_size": encoder.image_size,
        "max_text_tokens": encoder.max_text_tokens,
        "text_field_used": encoder.recommended_text_field,
        "batch_size": batch_size,
        "points_indexed": total_pts,
        "unique_cases_indexed": unique_cases,
        "load_sec": round(load_sec, 2),
        "image_encode_sec": round(img_sec, 2),
        "image_throughput_ips": round(img_ips, 2),
        "text_encode_sec": round(txt_sec, 2),
        "text_throughput_tps": round(txt_tps, 2),
        "upsert_sec": round(upsert_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "smoke_test": smoke_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Index MedPix 2.0 `index` split into Qdrant.")
    parser.add_argument("--encoder", choices=["biomedclip", "medsiglip", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=0, help="Override image batch size (0 = per-encoder default).")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection(s).")
    parser.add_argument("--refit-bm25", action="store_true", help="Re-fit BM25 vocab strictly on index split.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a held-out test query after indexing.")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()

    all_records = load_images_jsonl(settings.images_jsonl_path)
    index_records = [r for r in all_records if r.split == "index"]
    test_records = [r for r in all_records if r.split == "test"]
    print(f"[index_corpus] Loaded {len(index_records)} index images ({len(test_records)} held-out test kept excluded).")

    bm25 = load_or_fit_bm25(index_records, settings.bm25_vocab_path, refit=args.refit_bm25)
    valid_records, pil_images = _load_rgb_images(index_records, settings.images_dir)
    print(f"[index_corpus] Preloaded {len(pil_images)} RGB PIL images.")

    target_encoders = ["biomedclip", "medsiglip"] if args.encoder == "both" else [args.encoder]
    results: dict[str, Any] = {}

    with MedPixQdrantStore.from_settings(settings) as store:
        print(f"[index_corpus] Qdrant connected: mode={store.mode}")
        for enc_name in target_encoders:
            bs = args.batch_size if args.batch_size > 0 else DEFAULT_BATCH_SIZES[enc_name]
            try:
                results[enc_name] = index_single_encoder(
                    encoder_name=enc_name,
                    valid_records=valid_records,
                    pil_images=pil_images,
                    test_records=test_records,
                    bm25=bm25,
                    store=store,
                    settings=settings,
                    batch_size=bs,
                    recreate=args.recreate,
                    smoke_test=args.smoke_test,
                )
            except MedSigLIPAccessError as exc:
                print(f"\n[index_corpus] SKIPPED medsiglip:\n{exc}\n", file=sys.stderr)
                if args.encoder == "medsiglip":
                    sys.exit(2)
            finally:
                # Free GPU VRAM cleanly before loading the next encoder
                clear_encoder_cache()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        summary_payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "qdrant_mode": store.mode,
            "bm25_vocab_terms": len(bm25.vocab),
            "encoders": results,
        }

    out_path = settings.processed_data_dir / "indexing_summary.json"
    out_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[index_corpus] Saved portable telemetry -> {out_path.name}")


if __name__ == "__main__":
    main()
