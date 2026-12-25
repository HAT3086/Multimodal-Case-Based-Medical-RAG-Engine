"""Fit the clinical Okapi BM25 sparse encoder strictly on the MedPix 2.0 `index` split."""

from __future__ import annotations

import argparse

from medrag.config import get_settings
from medrag.data.prepare import load_images_jsonl
from medrag.encoders.sparse import MedicalBM25Encoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit clinical BM25 vocab strictly on index split.")
    parser.add_argument("--min-df", type=int, default=2, help="Minimum document frequency.")
    parser.add_argument("--max-vocab", type=int, default=12000, help="Maximum vocabulary size.")
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()

    all_recs = load_images_jsonl(settings.images_jsonl_path)
    index_recs = [r for r in all_recs if r.split == "index"]
    test_recs = [r for r in all_recs if r.split == "test"]

    bm25 = MedicalBM25Encoder.fit_from_records(index_recs, min_df=args.min_df, max_vocab=args.max_vocab)
    bm25.save(settings.bm25_vocab_path)

    sorted_by_idf = sorted(bm25.idf.items(), key=lambda kv: (kv[1], kv[0]))
    common_terms = [t for t, _ in sorted_by_idf[:10]]
    rare_terms = [t for t, _ in sorted_by_idf[-10:]]

    size_kb = settings.bm25_vocab_path.stat().st_size / 1024.0
    print("[fit_bm25] Saved clinical BM25 vocabulary (index split ONLY)!")
    print(f"  source_split : {bm25.source_split} | num_docs={bm25.num_docs} | num_cases={bm25.num_cases}")
    print(f"  vocab_size   : {len(bm25.vocab)} terms | avgdl={bm25.avgdl:.2f} | min_df={bm25.min_df}")
    print(f"  output       : {settings.bm25_vocab_path} ({size_kb:.1f} KB)")
    print(f"  lowest IDF   : {common_terms}")
    print(f"  highest IDF  : {rare_terms}")

    # Quick lexical sanity check using one held-out test query (pre-diagnosis query_text_clinical only)
    sample_q = next(r for r in test_recs if r.location_category == "Head" and len(r.query_text_clinical.split()) >= 15)
    scored: dict[str, tuple[float, str, str]] = {}
    for rec in index_recs:
        sc = bm25.score_pair(sample_q.query_text_clinical, rec.index_text_full or "")
        prev = scored.get(rec.case_id)
        if prev is None or sc > prev[0]:
            scored[rec.case_id] = (sc, rec.location_category, rec.diagnosis or "Unknown")

    top3 = sorted(scored.items(), key=lambda kv: kv[1][0], reverse=True)[:3]
    print(f"\n  Sanity check query [{sample_q.case_id} | {sample_q.location_category} | GT={sample_q.diagnosis}]:")
    print(f"    {sample_q.query_text_clinical[:160]}")
    for cid, (sc, cat, diag) in top3:
        print(f"    -> {cid} score={sc:.3f} [{cat}] {diag}")


if __name__ == "__main__":
    main()
