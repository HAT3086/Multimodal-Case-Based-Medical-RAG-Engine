# Multimodal Case-Based Medical RAG Engine — 4-Week Roadmap

> **Dual Goal:** Portfolio-grade end-to-end engineering showcase **and** reproducible research foundation suitable for medical AI lab applications.
> **Working Principle:** Deliberate, week-by-week execution — each week ends with tested code, verified metrics/artifacts, and a clean Git milestone.

---

## Environment & Stack Snapshot

| Component | Configuration | Status |
|---|---|---|
| **Hardware** | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), 16 GB RAM, ~180 GB free on `D:` | Ready |
| **Python Environment** | `uv`-managed Python 3.12 + CUDA PyTorch (`.venv/`) | Preserved |
| **Dataset (Raw)** | MedPix 2.0 (`data/raw/medpix2/` — 671 cases, 2,050 CT/MR PNGs, `Case_topic.json`, `Descriptions.json`) | Preserved |
| **Vector DB** | Qdrant (Docker server or persistent local disk fallback — `57.18 MB` total) | Active (local) |
| **Encoders** | `BiomedCLIP` (512d, 224px, 256 tok) & `MedSigLIP-448` (1152d, 448px, 64 tok) | Indexed (`1,605` pts / `536` cases each) |
| **VLM Backend** | Google AI Studio Free Tier (`gemini-3.5-flash-lite`) + Local Ollama fallback (`qwen2.5vl:3b` / `gemma3:4b`) | Active (`gemini-3.5-flash-lite`, cached) |
| **API & UI** | FastAPI + React/Vite/TypeScript/Tailwind PACS-style Workstation | FastAPI Ready (9 endpoints); UI Planned (Week 4) |
| **Git Repository** | [HAT3086/Multimodal-Case-Based-Medical-RAG-Engine](https://github.com/HAT3086/Multimodal-Case-Based-Medical-RAG-Engine) (`origin/main` linked, SHA-256) | Linked |

---

## Progress Overview

| Phase | Focus | Target Git Milestone | Status |
|---|---|---|---|
| **Setup** | Option A cleanup, `.gitignore`, Git init, 4-Week Roadmap | `chore: initialize repo & roadmap` | Done |
| **Week 1** | Foundations, MedPix 2.0 Data Audit & Leak-Free Patient Split | `feat(data): verified MedPix 2.0 audit & splits` | Done (7/7) |
| **Week 2** | Shared Multimodal Space (BiomedCLIP + MedSigLIP) & Hybrid Retrieval | `feat(retrieval): Qdrant named-vector hybrid engine` | Done (8/8) |
| **Week 3** | FastAPI Service, Grounded VLM Synthesis & Citation Verification | `feat(api): FastAPI + grounded VLM + citation audit` | Done (7/7) |
| **Week 4** | Research Benchmarking, Clinical PACS UI & Portfolio/Lab Polish | `feat(eval,ui): full ablations, React UI & README` | Not Started |

---

## Weekly Checklists

### Week 1 — Foundations, Data Audit & Leak-Free Split Design
- [x] Configure `pyproject.toml`, `.env.example`, and `docker-compose.yml` (Qdrant service + local fallback strategy).
- [x] Audit MedPix 2.0 (`Case_topic.json` + `Descriptions.json`): modality balance (CT vs. MR), organ/location taxonomy, ACR codes, missing fields, and diagnosis long-tail distribution.
- [x] Implement deterministic **patient-level (`U_id`) stratified split** (80% index / 20% held-out test) with hard zero-leakage assertion.
- [x] Enforce strict separation between **pre-diagnosis query text** (age/sex/history/exam only) and **indexed reference text** (captions, findings, confirmed diagnosis).
- [x] Record feasibility/coverage stats of held-out test diagnoses, topic titles, topic categories, and ACR prefixes against the index split.
- [x] Add unit tests verifying normalization, zero patient overlap, and zero label leakage in test query text.
- [x] *Deliverable:* Reproducible dataset pipeline + audit report (`dataset_stats.json`) + passing Week 1 tests + Git commit.

### Week 2 — Shared Multimodal Embedding Space & Hybrid Retrieval Engine
- [x] Build pluggable `BaseMultimodalEncoder` interface with lazy singleton registry.
- [x] Implement **BiomedCLIP** encoder (224px image, 256-token PubMedBERT text, 512-dim L2-normalized).
- [x] Implement **MedSigLIP-448** encoder (448px image, 64-token text, 1152-dim L2-normalized) with compact high-signal text view and gated-access error guidance.
- [x] Build clinical **BM25 sparse encoder** fit strictly on the `index` split (no test-set IDF leakage).
- [x] Implement `MedPixQdrantStore` with named dense vectors (`image`, `text`), sparse lexical vector (`lexical`), and payload indexes (`modality`, `location_category`, `location`, `plane`, `case_id`, `topic_category`).
- [x] Build `HybridRetriever` supporting 5 ablation modes: `image_only`, `cross_modal`, `text_only`, `weighted_fusion`, and `rrf_hybrid`, with metadata pre-filtering and strict `case_id` deduplication.
- [x] Index MedPix 2.0 `index` split for BiomedCLIP (and MedSigLIP once `HF_TOKEN` is configured).
- [x] *Deliverable:* Indexed Qdrant collections + passing retrieval/filter/dedup tests + Git commit.

### Week 3 — FastAPI Service, Grounded VLM Synthesis & Citation Verification
- [x] Implement provider-agnostic `BaseVLMClient` with SHA-256 disk caching (saves free-tier API quota and ensures reproducible reruns).
- [x] Implement **Gemini AI Studio Free Tier** client (`google-genai`, RPM rate limiter, 429/503 exponential backoff) and **Local Ollama** client (8 GB VRAM-friendly image resizing).
- [x] Design matched **Zero-Shot Baseline** vs. **Case-Based RAG** clinical prompt templates outputting structured JSON (summary, visual findings, comparative reasoning, top-3 ranked differentials, caveats, `[Case MPXxxxx]` citations).
- [x] Implement automated **citation faithfulness verifier** (valid vs. hallucinated case IDs, citation precision, grounded differential ratio).
- [x] Build FastAPI endpoints: `/api/health`, `/api/filters`, `/api/samples`, `/api/cases/{case_id}`, `/api/images/{filename}`, `/api/retrieve`, `/api/analyze` (`rag` | `zero_shot` | `compare`), `/api/benchmarks`, `/api/stats`.
- [x] Write citation verification & FastAPI integration tests.
- [x] *Deliverable:* Live tested API with Swagger docs + verified side-by-side Zero-Shot vs. RAG synthesis + Git commit.

### Week 4 — Research Benchmarking, Clinical PACS UI & Portfolio/Lab Polish
- [ ] Run multi-granularity retrieval ablation suite (Recall@1/5/10, MRR@5, nDCG@5) across **BiomedCLIP vs. MedSigLIP**, all 5 fusion strategies, and filtered vs. unfiltered search, with **95% bootstrap CIs** and **p50/p95 latency breakdowns**.
- [ ] Run paired **Zero-Shot VLM vs. Case-Based RAG** evaluation on held-out cases: Top-1/Top-3 accuracy, accuracy lift, **McNemar's test p-value**, citation precision, and end-to-end latency.
- [ ] Generate publication-quality Matplotlib/Seaborn figures and per-query error analysis tables.
- [ ] Build **React + Vite + TypeScript + Tailwind** PACS-style clinical UI:
  - Case Workbench (upload or pick held-out test scans, ground-truth reveal toggle, clickable citations highlighting source cards, side-by-side Zero-Shot vs. RAG comparison).
  - Benchmarks Explorer (interactive charts & full ablation tables).
  - Corpus & Architecture Inspector (dataset stats, leakage audit badge, Qdrant health, pipeline diagram).
- [ ] Write portfolio- and lab-application-ready `README.md` (problem framing, architecture, encoder trade-offs, reproducible setup, benchmark tables, failure cases & limitations).
- [ ] *Deliverable:* Polished GitHub release, interactive demo UI, and reproducible research report.

---

## Future / Lab Research Extensions (Post-Week 4 Backlog)
- [ ] **Cross-Dataset Generalization:** Evaluate retrieval transfer on MIMIC-CXR (pending PhysioNet credentialing) or CheXpert.
- [ ] **Hard-Negative Fine-Tuning:** Contrastive fine-tuning of image/text projection heads on same-organ, different-pathology hard negatives.
- [ ] **VLM Ablations:** Compare `gemini-3.5-flash-lite` vs. `qwen2.5vl:3b` vs. `MedGemma-4B-IT` and quantify hallucination reduction vs. context length (`top_k = 1, 3, 5, 7`).
- [ ] **Clinician-Style Rubric Evaluation:** Add blinded LLM-as-a-judge (0/1/2 diagnostic equivalence rubric) + failure mode taxonomy (anatomy mismatch, rare-case tail, modality ambiguity).

---

## Prerequisite / Account Checklist (User Action)
- [x] Share **GitHub repository URL** so `origin` can be linked when ready to push.
- [x] *(Before Week 2 MedSigLIP run)* Accept HAI-DEF license at `https://huggingface.co/google/medsiglip-448` and create a free read-only `HF_TOKEN`.
- [x] *(Before Week 3 VLM synthesis)* Choose free VLM path:
  - **Option A:** Free API key from Google AI Studio (`https://aistudio.google.com/apikey`) — **configured & verified (`gemini-3.5-flash-lite`)**, *or*
  - **Option B:** Local Ollama (`ollama pull qwen2.5vl:3b` for private offline inference on RTX 4060).
- [ ] *(Optional)* Start Docker Desktop if you want containerized Qdrant Server instead of persistent local disk mode.
