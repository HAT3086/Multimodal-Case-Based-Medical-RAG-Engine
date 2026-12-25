"""Unit & artifact verification tests for clinical Okapi BM25 sparse encoder."""

from __future__ import annotations

import math

import pytest

from medrag.config import get_settings
from medrag.data.schemas import ImageRecord
from medrag.encoders import MedicalBM25Encoder, tokenize_medical


def test_tokenize_medical_preserves_acronyms_and_codes():
    toks = tokenize_medical("73-year-old male CT/MR T1W T2W L4-L5 C2 3D AVM PE FLAIR 140/90 patient history")
    assert "t1w" in toks
    assert "t2w" in toks
    assert "l4-l5" in toks
    assert "c2" in toks
    assert "3d" in toks
    assert "avm" in toks
    assert "pe" in toks
    assert "flair" in toks
    assert "ct" in toks
    assert "mr" in toks
    # Pure numbers & boilerplate stopwords filtered out
    for dropped in ("73", "140", "90", "year", "old", "male", "patient", "history"):
        assert dropped not in toks


def test_fit_from_records_blocks_test_split():
    idx_rec = ImageRecord(
        image_id="I1", image_filename="I1.png", case_id="MPX1", split="index",
        modality="CT", location_category="Thorax", location="Lung",
        query_text_clinical="50-year-old male.",
        index_text_full="Modality: CT. pulmonary embolism right heart strain.",
        index_text_compact="CT Lung. pulmonary embolism.",
    )
    tst_rec = ImageRecord(
        image_id="T1", image_filename="T1.png", case_id="MPX2", split="test",
        modality="CT", location_category="Thorax", location="Lung",
        query_text_clinical="55-year-old female.",
    )
    with pytest.raises(ValueError, match="Leakage guard"):
        MedicalBM25Encoder.fit_from_records([idx_rec, tst_rec], min_df=1)


def test_exact_okapi_bm25_dot_product_and_idf_ranking():
    docs = [
        "brain mass glioma edema",
        "brain mass meningioma calcification",
        "pulmonary embolism thrombus artery",
    ]
    bm25 = MedicalBM25Encoder(k1=1.5, b=0.75).fit(docs, min_df=1)

    # Exact closed-form check for query "glioma glioma" against doc 0
    q = "glioma glioma"
    d = docs[0]
    n = 3
    df_glioma = 1
    idf_glioma = math.log(1.0 + (n - df_glioma + 0.5) / (df_glioma + 0.5))
    tf_d = 1
    dl = 4
    avgdl = 4.0
    expected_doc_w = idf_glioma * (tf_d * 2.5) / (tf_d + 1.5 * (0.25 + 0.75 * dl / avgdl))
    expected_q_w = 1.0 + math.log(2)
    expected_score = expected_doc_w * expected_q_w
    assert math.isclose(bm25.score_pair(q, d), expected_score, rel_tol=1e-4)

    # Rare term ("glioma", df=1) must outweigh common term ("brain", df=2)
    assert bm25.score_pair("glioma", docs[0]) > bm25.score_pair("brain", docs[0])

    # Ascending unique indices & positive weights
    di, dv = bm25.encode_document(docs[2])
    qi, qv = bm25.encode_query("pulmonary embolism unknownxyz")
    assert di == sorted(set(di)) and all(v > 0 for v in dv)
    assert qi == sorted(set(qi)) and all(v > 0 for v in qv)

    # OOV / empty query returns empty sparse vector
    assert bm25.encode_query("") == ([], [])
    assert bm25.encode_query("zzzz_unseen_term") == ([], [])


def test_save_and_load_round_trip(tmp_path):
    docs = ["renal cell carcinoma mass", "renal cyst benign", "hepatic hemangioma liver"]
    bm25 = MedicalBM25Encoder(k1=1.2, b=0.8).fit(docs, min_df=1, source_split="index", num_cases=3)
    out = tmp_path / "bm25.json"
    bm25.save(out)
    loaded = MedicalBM25Encoder.load(out)

    assert loaded.k1 == 1.2 and loaded.b == 0.8
    assert loaded.num_docs == 3 and loaded.num_cases == 3
    assert loaded.source_split == "index"
    assert loaded.vocab == bm25.vocab
    assert loaded.idf == bm25.idf
    assert math.isclose(loaded.score_pair("renal carcinoma", docs[0]), bm25.score_pair("renal carcinoma", docs[0]))


def test_real_bm25_vocab_artifact_fit_on_index_only():
    settings = get_settings()
    if not settings.bm25_vocab_path.is_file():
        pytest.skip("data/processed/bm25_vocab.json not generated")

    bm25 = MedicalBM25Encoder.load(settings.bm25_vocab_path)
    assert bm25.source_split == "index"
    assert bm25.num_docs == 1605
    assert bm25.num_cases == 536
    assert len(bm25.vocab) >= 1000
    assert all(v > 0 for v in bm25.idf.values())
