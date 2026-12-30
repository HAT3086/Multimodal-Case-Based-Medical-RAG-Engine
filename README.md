# Multimodal Case-Based Medical RAG Engine (`medrag`)

When clinicians encounter an ambiguous scan, retrieving visually and clinically similar confirmed cases is far more reliable than relying on a model's parametric memory alone.

This project builds a reproducible **hybrid multimodal retrieval + grounded VLM synthesis engine** over **MedPix 2.0** (real, de-identified CT and MR clinical cases), designed both as a portfolio engineering showcase and a research foundation for medical AI benchmarking.

See [ROADMAP.md](ROADMAP.md) for the live 4-week milestone tracker.

---

## Project Status

- **Week 1 — Foundations, Data Audit & Leak-Free Splits:** **Done (7/7)**
- **Week 2 — Dual Encoders (`BiomedCLIP` + `MedSigLIP-448`), BM25 & Qdrant Hybrid Retrieval:** **Done (8/8)**
- **Week 3 — FastAPI Service, Grounded VLM Synthesis & Citation Verification:** **Done (7/7)**
- **Week 4 — Research Ablations, PACS-Style React UI & Final Report:** Not Started

---

## Quickstart (Environment Setup)

Requires Python 3.11–3.12 (managed via [`uv`](https://docs.astral.sh/uv/)).

```powershell
# 1. Create virtualenv and install CUDA PyTorch + dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -e .

# 2. Configure environment (optional: Qdrant defaults to auto server -> local disk fallback)
Copy-Item .env.example .env

# 3. (Optional) Start Qdrant vector DB server with Docker
docker compose up -d
```

---

## Reproducible Week 1 Data Pipeline

Run the entire MedPix 2.0 acquisition, integrity audit, patient-level splitting, strict text-separation build, and multi-granularity coverage report in one command:

```powershell
.venv\Scripts\python.exe scripts\run_week1_pipeline.py
.venv\Scripts\pytest.exe -v
```

*(Raw medical images in `data/raw/` and generated JSONL files are gitignored; the dataset is fetched cleanly from `CHILab1/MedPix-2.0`.)*

---

## Week 2: Multimodal Indexing & Hybrid Retrieval

Both vision-language encoders share a pluggable `BaseMultimodalEncoder` interface with thread-safe lazy singleton caching (`src/medrag/encoders/`). Every `index`-split scan is stored in Qdrant (`src/medrag/vectordb/`) with:
- **Two named Cosine dense vectors:** `image` and `text`
- **One exact Okapi BM25 sparse vector:** `lexical` (`4,737` clinical terms fit strictly on the `index` split — IDF on document vectors only, log-TF on query vectors to avoid double-counting)
- **Six filterable payload fields:** `modality`, `location_category`, `location`, `plane`, `case_id`, `topic_category`

`HybridRetriever` (`src/medrag/retrieval/`) supports **5 ablation modes** (`image_only`, `cross_modal`, `text_only`, `weighted_fusion`, `rrf_hybrid`), metadata pre-filtering, and strict **`case_id` deduplication** (over-fetching `max(top_k × 12, 60)` candidates so multi-slice patients never starve unique top-k results).

```powershell
# 1. Fit clinical BM25 vocabulary strictly on the index split
.venv\Scripts\python.exe scripts\fit_bm25.py

# 2. Index MedPix 2.0 index split for BiomedCLIP and MedSigLIP-448 (run smoke test on held-out case)
#    Note: gated google/medsiglip-448 requires accepting the HAI-DEF license on Hugging Face
#    and setting a read-only HF_TOKEN in .env (gitignored).
.venv\Scripts\python.exe scripts\index_corpus.py --encoder both --recreate --smoke-test
```

### Verified Dual-Encoder Indexing (RTX 4060 Laptop GPU, `QDRANT_MODE=local`)

| Metric | `medpix_biomedclip` | `medpix_medsiglip` |
|---|---:|---:|
| Points / Unique Patients | `1,605` / `536` | `1,605` / `536` |
| Dim / Image Size / Text Budget | `512d` / `224px` / `256` tok | `1152d` / `448px` / `64` tok |
| Reference Text View | `index_text_full` | `index_text_compact` |
| Image Encode Time (Throughput) | **`8.87s`** (`181.0 img/s`) | `134.27s` (`12.0 img/s`) |
| Text Encode Time (Throughput) | `6.76s` (`237.5 txt/s`) | **`5.67s`** (`283.2 txt/s`) |
| Qdrant Upsert Time | `3.97s` | `4.16s` |
| Peak CUDA VRAM | `1,134.3 MB` | `2,136.6 MB` |

Total local Qdrant footprint (both collections combined): **`57.18 MB`** in `data/qdrant_local/` (gitignored).

---

## Week 3: Grounded VLM Synthesis, Citation Verification & FastAPI Service

### VLM Abstraction, Caching & Free Backends (`src/medrag/vlm/`)
- **`BaseVLMClient` + SHA-256 Disk Cache (`cache.py`):** Thread-safe sharded JSON cache (`data/cache/vlm/`, gitignored) keyed by provider, model, prompts, generation config, and format-independent RGB pixel hashes — saves free-tier quota and ensures reproducible reruns.
- **`GeminiVLMClient` (`gemini_client.py`):** Uses the official `google-genai` SDK against **Google AI Studio Free Tier** (default `gemini-3.5-flash-lite`, \$0, rate-limited) with a thread-safe sliding-window RPM limiter, exponential backoff + jitter on `429`/`500`/`502`/`503`/`504`/timeouts, fast-fail on auth errors, and lossless PNG multimodal inputs.
- **`LocalOllamaVLMClient` (`local_client.py`):** Calls an OpenAI-compatible local server (default `http://localhost:11434/v1`, `qwen2.5vl:3b`) with 8 GB VRAM-friendly JPEG resizing (`max_image_side=448`) and automatic `response_format` fallback.
- **`MockVLMClient` (`mock_client.py`):** Deterministic offline preview/test client (`is_mock=True`); explicitly excluded from `/api/benchmarks` so synthetic outputs never pollute real research metrics.
- **Matched Prompts & Citation Verification (`prompts.py`, `citation.py`):** Paired **Zero-Shot Baseline** vs. **Case-Based RAG** templates emitting structured JSON (`summary`, `key_visual_findings`, `comparative_reasoning`, top-3 ranked `differentials`, `caveats`, `[Case MPXxxxx]` citations), audited automatically for valid vs. hallucinated case IDs, citation precision, and grounded differential ratio.

### FastAPI Service (`src/medrag/api/`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Non-secret status for Qdrant, encoders, BM25 vocab, VLM backend & corpus counts |
| `GET` | `/api/filters` | Distinct metadata facets & counts computed strictly from the `index` split |
| `GET` | `/api/samples` | Curated held-out `test` cases with isolated `ground_truth` & feasibility flag |
| `GET` | `/api/cases/{case_id}` | Full case detail and all associated image slices |
| `GET` | `/api/images/{filename}` | Path-traversal-safe PNG serving from `data/raw/medpix2/images/` |
| `POST` | `/api/retrieve` | Hybrid retrieval (upload/sample/notes, encoder, 5 fusion modes, pre-filters, dedup) |
| `POST` | `/api/analyze` | `rag` \| `zero_shot` \| `compare` VLM synthesis with automated citation verification |
| `GET` | `/api/benchmarks` | Real benchmark JSONs & figures from `eval/results/` (mock runs excluded) |
| `GET` | `/api/stats` | Dataset stats, indexing summary, text-separation audit & raw audit summary |

```powershell
# Run the API server locally (Swagger UI at http://127.0.0.1:8000/docs)
.venv\Scripts\uvicorn.exe medrag.api.app:app --host 127.0.0.1 --port 8000

# Run all 100 offline unit & integration tests
.venv\Scripts\python.exe -m pytest -v
```

---

## Verified Week 1 Findings (MedPix 2.0)

| Metric | Verified Value | Engineering / Research Implication |
|---|---|---|
| **Cases / Images** | `671` patients / `2,050` PNGs (`0` missing, `0` corrupt) | Clean baseline with `1,762` RGB & `288` RGBA slices (always `.convert("RGB")`) |
| **Multi-image / Dual-modality** | `445/671` (**66.3%**) have `>=2` slices; **77** span CT **+** MR | Strict patient-level (`U_id`) split & case deduplication required |
| **Modality balance** | CT `1,062` (**51.8%**), MR `988` (**48.2%**) | Balanced across 28 sequence/contrast variants (`68.5%` axial) |
| **Leak-free 80/20 split** | `536` index (`1,605` imgs) / `135` test (`445` imgs) | `0` leaked patients, `0` leaked images; 19.5%–20.4% test share per stratum |
| **Diagnosis long-tail** | `603` unique norm diagnoses (**91.5%** singletons) | Exact-diagnosis ceiling is `23/135` (`17.0%`); benchmarks must be multi-granularity |
| **Text separation** | `0` test records carry index text; `<=48`-word MedSigLIP view | Prevents label leakage & respects BiomedCLIP (256 tok) vs. MedSigLIP (64 tok) budgets |

Full generated reports:
- [docs/medpix2_data_audit.md](docs/medpix2_data_audit.md) — full schema, integrity, modality, organ, ACR, missingness, text-length, and long-tail audit
- [docs/split_coverage_report.md](docs/split_coverage_report.md) — case-level, image-level, and metadata-filtered oracle ceilings

---

## Dataset Citation

If you use MedPix 2.0, please cite the original authors:

```bibtex
@article{siragusa2025medpix20comprehensivemultimodal,
  title={MedPix 2.0: A Comprehensive Multimodal Biomedical Data set for Advanced AI Applications with Retrieval Augmented Generation and Knowledge Graphs},
  author={Irene Siragusa and Salvatore Contino and Massimo La Ciura and Rosario Alicata and Roberto Pirrone},
  journal={Data Science and Engineering},
  pages={1--17},
  year={2025},
  publisher={Springer},
  doi={https://doi.org/10.1007/s41019-025-00297-8}
}
```

## Disclaimer

This repository is a research and educational decision-support prototype built on public, de-identified teaching data. It is **not** a medical device and is **not** intended for direct clinical diagnosis or patient care.
