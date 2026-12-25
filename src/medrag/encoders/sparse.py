"""Clinical Okapi BM25 sparse encoder fit strictly on the index split (no test-set IDF leakage)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from medrag.data.schemas import ImageRecord

# Matches alphanumeric/hyphenated medical tokens (e.g., avm, t1w, l4-l5, c2, 3d, flair, dwi)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HAS_LETTER_RE = re.compile(r"[a-z]")

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "has", "have", "had", "not", "but", "all", "can", "into", "over", "under",
    "there", "their", "been", "also", "more", "most", "which", "when", "then",
    "than", "about", "after", "before", "between", "during", "within", "without",
    "patient", "old", "year", "years", "male", "female", "man", "woman", "history",
    "exam", "case", "image", "images", "scan", "scans", "show", "shows", "showing",
    "noted", "seen", "present", "presents", "presented", "evidence", "compatible",
    "consistent", "likely", "findings", "caption", "modality", "organ", "diagnosis",
    "left", "right", "bilateral", "no", "of", "in", "on", "to", "at", "by", "or", "is",
    "it", "as", "an", "be", "if", "up", "so", "yo",
}


def tokenize_medical(text: str) -> list[str]:
    """Tokenize clinical text preserving acronyms and anatomical codes (e.g., t1w, l4-l5, 3d, pe)."""
    if not text:
        return []
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tok = raw.strip("-")
        if len(tok) < 2:
            continue
        if not _HAS_LETTER_RE.search(tok):
            continue
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


class MedicalBM25Encoder:
    """Exact Okapi BM25 sparse vector encoder for Qdrant sparse dot-product retrieval.

    Factorization avoids double-counting IDF:
      - Document weight: ``idf[t] * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))``
      - Query weight   : ``1.0 + log(q_tf)``  (equals 1.0 for unique query terms)
      - Dot product    : exact canonical Okapi BM25 score
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl: float = 1.0
        self.num_docs: int = 0
        self.num_cases: int | None = None
        self.source_split: str = "unknown"
        self.min_df: int = 2

    @property
    def is_fitted(self) -> bool:
        return bool(self.vocab) and self.num_docs > 0

    def fit(
        self,
        documents: Sequence[str],
        min_df: int = 2,
        max_vocab: int = 12000,
        source_split: str = "index",
        num_cases: int | None = None,
    ) -> MedicalBM25Encoder:
        df: Counter[str] = Counter()
        lengths: list[int] = []

        for doc in documents:
            toks = tokenize_medical(doc)
            lengths.append(len(toks))
            for tok in set(toks):
                df[tok] += 1

        n = len(documents)
        self.num_docs = n
        self.num_cases = num_cases
        self.source_split = source_split
        self.min_df = min_df
        self.avgdl = (sum(lengths) / max(n, 1)) if lengths else 1.0

        kept = [(tok, freq) for tok, freq in df.items() if freq >= min_df]
        kept.sort(key=lambda kv: (-kv[1], kv[0]))
        kept = kept[:max_vocab]

        self.vocab = {tok: idx for idx, (tok, _) in enumerate(kept)}
        self.idf = {
            tok: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
            for tok, freq in kept
        }
        return self

    @classmethod
    def fit_from_records(
        cls,
        records: Sequence[ImageRecord],
        k1: float = 1.5,
        b: float = 0.75,
        min_df: int = 2,
        max_vocab: int = 12000,
    ) -> MedicalBM25Encoder:
        """Fit strictly on index-split ImageRecords; refuses any held-out test record."""
        if not records:
            raise ValueError("Cannot fit MedicalBM25Encoder on empty records.")

        docs: list[str] = []
        case_ids: set[str] = set()
        for rec in records:
            if rec.split != "index":
                raise ValueError(
                    f"Leakage guard: refusing to fit BM25 IDF on non-index record "
                    f"'{rec.image_id}' (split='{rec.split}')."
                )
            if not (rec.index_text_full and rec.index_text_full.strip()):
                raise ValueError(f"Index record '{rec.image_id}' is missing non-empty index_text_full.")
            docs.append(rec.index_text_full)
            case_ids.add(rec.case_id)

        enc = cls(k1=k1, b=b)
        enc.fit(
            docs,
            min_df=min_df,
            max_vocab=max_vocab,
            source_split="index",
            num_cases=len(case_ids),
        )
        return enc

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        """Encode indexed document with BM25 IDF + length-normalized TF weights."""
        if not self.is_fitted:
            return [], []
        toks = tokenize_medical(text)
        if not toks:
            return [], []
        tf = Counter(toks)
        dl = len(toks)
        denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-12)))

        pairs: list[tuple[int, float]] = []
        for tok, count in tf.items():
            idx = self.vocab.get(tok)
            if idx is None:
                continue
            w = self.idf[tok] * (count * (self.k1 + 1.0)) / (count + denom_norm)
            if w > 0.0:
                pairs.append((idx, float(round(w, 6))))

        if not pairs:
            return [], []
        pairs.sort(key=lambda p: p[0])
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        """Encode query text with log-saturated TF (no double IDF when dotted with doc vector)."""
        if not self.is_fitted:
            return [], []
        toks = tokenize_medical(text)
        if not toks:
            return [], []
        tf = Counter(toks)

        pairs: list[tuple[int, float]] = []
        for tok, count in tf.items():
            idx = self.vocab.get(tok)
            if idx is None:
                continue
            w = 1.0 + math.log(count)
            if w > 0.0:
                pairs.append((idx, float(round(w, 6))))

        if not pairs:
            return [], []
        pairs.sort(key=lambda p: p[0])
        return [p[0] for p in pairs], [p[1] for p in pairs]

    def score_pair(self, query_text: str, doc_text: str) -> float:
        """Compute exact Okapi BM25 sparse dot product between query and document."""
        qi, qv = self.encode_query(query_text)
        if not qi:
            return 0.0
        di, dv = self.encode_document(doc_text)
        if not di:
            return 0.0
        doc_map = dict(zip(di, dv))
        return float(sum(w * doc_map.get(idx, 0.0) for idx, w in zip(qi, qv)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "num_docs": self.num_docs,
            "num_cases": self.num_cases,
            "source_split": self.source_split,
            "min_df": self.min_df,
            "vocab": self.vocab,
            "idf": self.idf,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MedicalBM25Encoder:
        data = json.loads(path.read_text(encoding="utf-8"))
        enc = cls(k1=float(data["k1"]), b=float(data["b"]))
        enc.avgdl = float(data["avgdl"])
        enc.num_docs = int(data["num_docs"])
        enc.num_cases = int(data["num_cases"]) if data.get("num_cases") is not None else None
        enc.source_split = str(data.get("source_split", "unknown"))
        enc.min_df = int(data.get("min_df", 2))
        enc.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        enc.idf = {str(k): float(v) for k, v in data["idf"].items()}
        return enc
