# Hallu-Check

An exploratory prototype of a claim-level hallucination detection and correction pipeline.

Hallu-Check takes any natural-language query, generates an answer using a small LLM (Llama 3.2-1B), independently retrieves factual evidence from the web, verifies **each individual claim** against that evidence using a DeBERTa-v3 NLI model (fine-tune it with `train_nli.py`), and — if hallucinations are found — rewrites only the incorrect claims using a stronger model (Gemini 2.5 Flash). For complex reasoning queries, a **Recursive Language Model (RLM)** decomposes multi-step problems into isolated sub-questions, solving each in a fresh context to prevent working-memory loss.

> **Status: research prototype.** The pipeline runs end to end and has unit tests for its
> verification logic. The evaluation harness in `benchmarks/` is built, but only a 5-question
> TruthfulQA pilot has been run (`runs/pilot/`), which is far too small to support any accuracy
> claim. This README therefore reports no detection-rate, recall or accuracy figures.

---

## ✨ Features

### Core Pipeline
- **Claim-Level Verification** — Extracts atomic claims and verifies each independently (SUPPORTED / CONTRADICTED / UNVERIFIABLE)
- **Semantic Gatekeeper** — Routes queries intelligently: FACTUAL → full pipeline, REASONING → logic check, CHITCHAT → instant response
- **Corrective RAG (C-RAG)** — Evaluates every scraped chunk for relevance; rewrites search queries automatically if nothing useful is found
- **Vectorless RAG** — Uses [PageIndex](https://github.com/VectifyAI/PageIndex) tree-based reasoning instead of embeddings — no FAISS, no Chroma, no chunking
- **Depth-2 Crawling** — Follows secondary links from primary pages with strict semantic keyword filtering
- **Knowledge Gap Recovery** — Automatically runs targeted supplementary searches for UNVERIFIABLE claims before refinement

### Advanced Reasoning
- **Recursive Language Model (RLM)** — Decomposes complex queries into 2–4 atomic sub-questions, solves each in a fresh isolated context (parallel), and recomposes the final answer — reducing working-memory hallucinations in small models *(MIT RLM, arXiv 2025)*
- **Python Execution Tool** — RLM leaves can emit `<python>` blocks for arithmetic/algebra/combinatorics; run in a restricted subprocess (see [Sandbox](#-python-sandbox)) instead of computing token-by-token
- **RAG Tool for RLM** — On FACTUAL queries, RLM leaves can emit `<rag>` blocks to query the same pre-built PageIndex tree — zero web re-scrape cost
- **Self-Consistency Checking** — Generates multiple answers at varied temperatures and measures agreement via pairwise NLI entailment (logged only; not part of the score)

### Verification & Calibration
- **DeBERTa-v3 NLI verifier** — Per-claim entailment / neutral / contradiction against retrieved evidence. `train_nli.py` fine-tunes it on MNLI; no checkpoint is committed. Without a checkpoint the pipeline falls back to a keyword-overlap check that can return SUPPORTED or UNVERIFIABLE but never CONTRADICTED, so contradiction detection needs the trained model
- **Platt Scaling Calibration (not wired in)** — `nodes/calibration.py` fits logistic regression on NLI logits, but the pipeline never calls it
- **NLI-Based Alignment Scoring** — Replaces BERTScore with entailment-based semantic alignment (catches "Modi is President" vs "Modi is PM" — BERTScore can't)
- **Honest Uncertainty Detection** — Distinguishes "I don't know" from fabrication (zero API cost, regex-based)
- **Route-Aware Refinement** — Factual queries get a strict evidence editor; code/logic queries get a Senior SWE tutor

### Reliability
- **Schema-validated LLM output** — The gatekeeper and the code-claim test generator request JSON constrained to a Pydantic schema (Ollama `format` / HF `response_format`), validate the reply, make one repair attempt that shows the model its validation error, then give up explicitly. There is no regex/JSON salvage.
- **Explicit UNVERIFIABLE** — If a verifier cannot produce a trustworthy result (test generation failed, sandbox refused the code, no function found) the claim is reported UNVERIFIABLE, never SUPPORTED. If the gatekeeper cannot classify a query it routes it to FACTUAL (full verification) and returns `unclassified: true`.
- **Query cache** — SQLite cache keyed on the normalised query (case, punctuation and stop words ignored; otherwise exact). Fuzzy matching was removed because "prime minister of India" and "prime minister of Nepal" scored 0.875 under the old 0.82 similarity threshold.

### Infrastructure
- **Login-Wall Blocking** — Automatically skips unscrapable domains (Facebook, Instagram, etc.) and detects boilerplate content
- **UUID-Based Temp Files** — Concurrent-safe markdown storage for parallel pipeline runs
- **Gemini Rate-Limit Retry** — Parses `retryDelay` from 429 responses for precise backoff on the free tier

---

## 🏗️ Architecture

```mermaid
flowchart TD
    Q(["User Query"]) --> G{"Gatekeeper"}

    G -->|FACTUAL| LLM["Llama 3.2-1B Generator"]
  G -->|REASONING| RS["Reasoning Subtype Classifier"]
    G -->|CHITCHAT| LLM

    LLM -->|chitchat| OUT(["Final Answer"])

  RS -->|REASONING_LOGIC| RLM["RLM Reasoner"]
  RS -->|REASONING_CODE / MATH| EGV["Execution Verifier"]
  RLM --> CV
  EGV --> CV

    LLM -->|factual| SC["Self-Consistency Check"]
    SC --> KW["Keyword Extractor"]
    KW --> WS["Web Search + C-RAG"]
  WS --> RAG["PageIndex RAG + Alignment Score"]
  RAG --> CV["Claim Verifier"]

  CV --> CR["Claim Classifier\n(factual/code/math)"]
  CR --> NLI["NLI Verifier (factual)"]
  CR --> EGV2["EGV Code/Math Verifier"]
  NLI --> AGG["Hallucination Aggregator"]
  EGV2 --> AGG

  AGG -->|"clean"| OUT
  AGG -->|"hallucinated"| REF["Refiner / ICR"]
  AGG -->|"unverifiable"| GAP["Gap Recovery Search"]
    GAP --> REF

    REF --> OUT
```

### 8-Node Pipeline (explicit map)

This project is organized as an 8-node agentic pipeline (including the Gatekeeper):

1. **Node 0 — Gatekeeper**: classify route (`FACTUAL` / `REASONING` / `CHITCHAT`)
2. **Node 1 — Generator**: produce first-pass answer (small LLM)
3. **Node 1.5 — Self-Consistency / RLM**: route-dependent stabilization (`FACTUAL` uses self-consistency, `REASONING_LOGIC` may use RLM)
4. **Node 2 — Keyword Extraction**: build search query terms (FACTUAL)
5. **Node 3 — Web Search + Scrape**: depth-2 crawl + C-RAG filtering
6. **Node 4 — PageIndex RAG**: tree retrieval + `alignment_score` computation
7. **Node 5 — Claim Verification**: extract claims, classify each as factual/code/math, route to NLI or EGV, aggregate verdicts
8. **Node 6 — Refinement**: iterative/surgical correction when hallucination is detected

**Node 7** is the final response emission stage (or immediate return for CHITCHAT).

### Three Routes — One Shared Brain

All routes flow through the same **Generator**, and FACTUAL + REASONING converge at the same **Claim Verifier** and **Refiner** — only the middle stages differ:

| Route | What Happens | When to Use |
|-------|-------------|-------------|
| 📚 **FACTUAL** | Search the web → build tree index → verify every claim against evidence → fix what's wrong | *"Who is the PM of India?"*, *"When was BPE invented?"* |
| 🧠 **REASONING** | Skip the web: decompose into sub-problems (RLM) → verify logic → refine | *"Write a binary search"*, *"What is 17 × 23?"* |
| 💬 **CHITCHAT** | Instant response — no verification needed | *"Hello!"*, *"Thanks!"* |

> **Why RLM is REASONING-only:** The small Llama model tends to confuse acronyms during decomposition (e.g., BPE → BERT). For FACTUAL queries, web search + RAG already provides the evidence — decomposition adds noise. RLM shines on multi-step logic/math/code where there's no web evidence to rely on.

---

## ⚙️ How It Works

```
Query: "Who is the Chief Minister of Andhra Pradesh?"
              │
    ┌── Node 0: Gatekeeper ──────────────────────┐
    │  Heuristic regex → "who is X" → FACTUAL    │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 1: Llama 3.2-1B ───────────────────┐
    │  Generates preliminary answer               │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 1.5: Self-Consistency ──────────────┐
    │  3 answers @ temps [0.1, 0.5, 0.9]         │
    │  Pairwise NLI → consistency_score           │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 2: Keyword Extractor ───────────────┐
    │  "chief minister andhra pradesh"            │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 3: Web Search + Scrape ─────────────┐
    │  DuckDuckGo → 6+ URLs scraped              │
    │  C-RAG filters irrelevant chunks            │
    │  Depth-2 crawls secondary links             │
    │  Markdown saved to /tmp/hallu-check/*.md    │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 4: PageIndex RAG ───────────────────┐
    │  Tree-index built from markdown             │
    │  LLM reasons over tree → selects nodes      │
    │  NLI alignment: LLM output vs RAG context   │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 4.5: RLM Reasoner (optional) ───────┐
    │  Decompose → 2-4 sub-questions              │
    │  Each leaf can use <rag> and <python> tools  │
    │  Compose final answer from sub-answers       │
    └─────────────┬──────────────────────────────┘
              │
    ┌── Node 5: Claim Verifier ───────────────────────────────┐
    │  Split answer into sentences (NLTK)                      │
    │  claim_classifier routes each claim → factual/code/math  │
    │  factual → NLI, code/math → EGV                          │
    │  Score = 0.7×claims + 0.3×(1−alignment_score)            │
    └─────────────┬────────────────────────────────────────────┘
              │
    ┌── Node 5.5: Knowledge Gap Recovery ────────┐
    │  UNVERIFIABLE claims → targeted search      │
    │  Enriches RAG context before refinement     │
    └─────────────┬──────────────────────────────┘
              │
         hallucination?
           /         \
         YES          NO
          │            │
    ┌── Node 6 ──┐     │
    │  Fix bad   │     │
    │  claims    │     │
    └─────┬──────┘     │
          └──────┬─────┘
                 │
        ┌── Node 7: Final Output ─────────────────────┐
        │  Return response with alignment_score,       │
        │  claim_verdicts, hallucination metrics       │
        └───────────────────────────────────────────────┘
```

---

## 🚀 Setup

### Prerequisites

- Python 3.10+ (CI runs 3.11 and 3.12)
- A small-model backend: local [Ollama](https://ollama.com) (`LLM_BACKEND=ollama`) or a [HuggingFace API token](https://huggingface.co/settings/tokens) (`LLM_BACKEND=hf`, the default)
- A [Google Gemini API key](https://aistudio.google.com/app/apikey) for the refinement step

### Installation

```bash
git clone https://github.com/Suhas-123-cell/Hallu-Check.git
cd Hallu-Check

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```env
HF_API_TOKEN=your_huggingface_token
LOCAL_MODEL_ID=meta-llama/Llama-3.2-1B-Instruct

GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# ── Optional Toggles ──
ENABLE_SELF_CONSISTENCY=true       # Self-consistency checking (default: true)
ENABLE_RLM_REASONING=true          # Recursive Language Model reasoner (default: true)
USE_NLI_MODEL=true                 # Use trained DeBERTa NLI model (default: true)
HALLUCINATION_THRESHOLD=0.3        # Scores above this trigger refinement
N_CONSISTENCY_SAMPLES=3            # Number of self-consistency samples
```

### Train the NLI Model (needed for contradiction detection)

```bash
pip install -r requirements-train.txt

# Auto-downloads MNLI from HuggingFace Hub
python train_nli.py

# Or with custom settings (e.g. on Colab with GPU)
python train_nli.py --batch-size 16 --gradient-accumulation-steps 2 --device cuda
```

The trained model is saved to `models/nli-deberta-v3-mnli/final/` and is automatically loaded by the pipeline.

---

## 💻 Usage

### Start the Server

```bash
uvicorn main:app --reload
```

### Docker

```bash
docker build -t hallu-check .
docker run --rm -p 8000:8000 --env-file .env \
  -v "$PWD/models:/app/models" hallu-check
```

The image installs CPU-only torch and does not contain an NLI checkpoint; mount one at
`models/nli-deberta-v3-mnli/final` (after running `train_nli.py`) or the verifier uses the
keyword fallback. To reach Ollama on the host use `OLLAMA_URL=http://host.docker.internal:11434`.

### Interactive CLI

```bash
python test_cli.py
```

Illustrative session (not a measured result):

```
══════════════════════════════════════════════════════
  🔍 Hallu-Check v3.0 — Claim-Level Hallucination Detection
══════════════════════════════════════════════════════

  📝 Enter your query (type or paste, then press Ctrl+D to submit):
  Who is the current PM of India?

  ✅ Pipeline completed in 18.3s
  🔍 Route: FACTUAL

  📋 Claim-by-Claim Analysis:
  ✅ [SUPPORTED] (conf: 95%)
     Claim: Narendra Modi is the current Prime Minister of India.
     Evidence: Multiple sources confirm Modi as PM since 2014.

  🎯 Hallucination Score: [░░░░░░░░░░░░░░░░░░░░░░░░] 0.04
     Status: NO HALLUCINATION
```

### API

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"query": "Who is the current PM of India?"}'
```

**Response:**
```json
{
  "query": "Who is the current PM of India?",
  "query_category": "FACTUAL",
  "llm_output": "...",
  "rag_output": "...",
  "alignment_score": {"precision": 0.85, "recall": 0.82, "f1": 0.83, "alignment_score": 0.83, "method": "nli"},
  "claim_verdicts": [
    {
      "claim": "Narendra Modi is the PM of India",
      "verdict": "SUPPORTED",
      "evidence": "...",
      "confidence": 0.95,
      "reasoning": "NLI model classified with P(entailment)=0.950, P(neutral)=0.030, P(contradiction)=0.020",
      "verification_method": "NLI"
    }
  ],
  "hallucination_score": 0.04,
  "hallucination_detected": false,
  "hallucination_summary": "...",
  "verification_method": "NLI",
  "final_answer": "..."
}
```

---

## 📁 Project Structure

```
hallu-check/
├── main.py                           # FastAPI app — pipeline orchestration
├── config.py                         # .env loader → typed constants + feature flags
├── test_cli.py                       # Interactive CLI client (needs a running server)
├── train_nli.py                      # Fine-tune DeBERTa-v3-base on MNLI
├── requirements.txt                  # Runtime dependencies
├── requirements-train.txt            # + NLI training dependencies
├── requirements-dev.txt              # Test/lint only (no torch)
├── Dockerfile
│
├── nodes/
│   ├── gatekeeper.py                 # Node 0 — heuristics, then schema-validated LLM classification
│   ├── generator.py                  # Node 1 — answer generation
│   ├── self_consistency.py           # Node 1.5 — multi-temperature consistency via NLI
│   ├── recursive_reasoner.py         # Node 1.5/4.5 — RLM: decompose → solve → compose
│   ├── web_search.py                 # Nodes 2+3 — keywords, search, scrape, C-RAG, depth-2
│   ├── pageindex_rag.py              # Node 4 — vectorless RAG + NLI alignment scoring
│   ├── claim_classifier.py           # Routes each claim to factual / code / math
│   ├── claim_verifier.py             # Node 5 — claim splitting + NLI verification + scoring
│   ├── code_claim_verifier.py        # Code claims: LLM-generated tests run in the sandbox
│   ├── math_claim_verifier.py        # Math claims: SymPy
│   ├── execution_verifier.py         # Execution-grounded checks for REASONING queries
│   ├── nli_model.py                  # DeBERTa-v3 singleton — batch NLI classification
│   ├── structured.py                 # Pydantic-validated LLM calls with one repair retry
│   ├── query_cache.py                # Normalised-key SQLite answer cache
│   ├── llm_client.py / local_llm.py  # Ollama / HF client switch
│   ├── calibration.py                # Platt scaling (not called by the pipeline)
│   ├── refiner.py, iterative_refiner.py, surgical_corrector.py   # Node 6 — correction (Gemini)
│   └── tools/python_exec.py          # Restricted Python executor
│
├── benchmarks/                       # Evaluation harness (see Evaluation)
├── runs/pilot/                       # Outputs of the 5-question pilot
├── tests/                            # pytest unit tests (LLMs and NLI stubbed)
├── .github/workflows/ci.yml          # ruff + pytest
└── PageIndex/                        # Vendored VectifyAI/PageIndex library
```

---

## 🧪 Tests

```bash
pip install -r requirements-dev.txt   # no torch or model downloads
ruff check .
python -m pytest -q
```

LLM clients and the NLI model are stubbed (`tests/conftest.py`), so the suite runs offline.
It covers the claim verifier (verdicts, scoring, EGV routing, UNVERIFIABLE handling), the
gatekeeper, structured-output validation and repair, the code-claim verifier, the query cache
(including near-duplicate queries about different countries) and the Python sandbox (one test
per bypass class). It does not exercise web search, PageIndex retrieval, Gemini refinement or
a real NLI checkpoint. The same commands run in GitHub Actions.

---

## 🔒 Python sandbox

`nodes/tools/python_exec.py` runs short snippets the small model writes. Layers:

1. **Static check** — every alias in `import` / `from ... import` must be on an allowlist
   (`math`, `fractions`, `decimal`, `statistics`, `itertools`, `functools`, `collections`,
   `sympy`, ...); dunder attribute access, `eval`/`exec`/`compile`/`open`/`getattr`/`setattr`/
   `__import__`, `sympify`-style string evaluators and a few frame/module-reaching attributes
   are rejected.
2. **Child process** — `python -I`, empty environment, temporary working directory, timeout with
   process-group kill, rlimits (CPU, file size, open files; address space on Linux), capped output.
3. **In the child** — restricted builtins, an allowlisting `__import__`, and an audit hook that
   blocks process creation, sockets, ctypes, filesystem mutation and reads outside the Python
   install tree.

This is defence in depth for model-written arithmetic, not a security boundary against a
determined attacker. Run the service in the provided container if untrusted users can reach it.

---

## 🧠 Models Used

| Component | Model | Provider | Purpose |
|-----------|-------|----------|---------|
| Gatekeeper | Llama 3.2-1B-Instruct (`LLM_BACKEND=hf`) or `OLLAMA_MODEL` | HuggingFace API / Ollama | Query classification |
| Generator | Llama 3.2-1B-Instruct | HuggingFace API | Preliminary answer |
| RLM Reasoner | Llama 3.2-1B-Instruct | HuggingFace API | Recursive decompose/solve/compose |
| Self-Consistency | Llama 3.2-1B-Instruct | HuggingFace API | Multi-temperature sampling |
| Keyword Extractor | Llama 3.2-1B-Instruct | HuggingFace API | Search term distillation |
| C-RAG Evaluator | Llama 3.2-1B-Instruct | HuggingFace API | Chunk relevance filter |
| PageIndex Tree Search | Llama 3.2-1B-Instruct | HuggingFace API | Node selection reasoning |
| **NLI Verifier** | **DeBERTa-v3-base** | **Local (train with `train_nli.py`)** | **Claim verification** |
| Refiner | Gemini 2.5 Flash | Google AI Studio | Evidence-based correction |

> **Design philosophy:** Llama 3.2-1B (1B params) is intentionally small — it's the "test subject" that's likely to hallucinate. With `LLM_BACKEND=ollama` every small-model call uses the single model named by `OLLAMA_MODEL` instead. DeBERTa-v3 (86M params, trained on MNLI) provides deterministic NLI verification. Gemini 2.5 Flash is the "editor" that corrects hallucinations.

---

## 🔄 Recursive Language Model (RLM) — Deep Dive

The RLM reasoner (`nodes/recursive_reasoner.py`) implements the MIT RLM pattern (arXiv 2025):

```
Query: "What is 17 × 23 + the population of France in millions?"
                        │
              ┌─── DECOMPOSE ───┐
              │  Llama breaks    │
              │  into 2-4 sub-Qs│
              └────────┬────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
    ┌───────────┐┌───────────┐┌───────────┐
    │  Sub-Q 1  ││  Sub-Q 2  ││  Sub-Q 3  │  ← parallel, isolated contexts
    │ 17 × 23   ││ population││ add them  │
    │ <python>  ││ <rag>     ││           │
    │ print(391)││ "67.75M"  ││           │
    └─────┬─────┘└─────┬─────┘└─────┬─────┘
          └────────────┼────────────┘
                       ▼
              ┌─── COMPOSE ────┐
              │  Synthesize    │
              │  final answer  │
              │  from sub-As   │
              └────────────────┘
```

**Intended benefit:** small models tend to lose track across multi-step problems; isolating each sub-step in a fresh context and delegating arithmetic to Python is meant to reduce that. This has not been measured here (the GSM8K runner exists in `benchmarks/eval_gsm8k.py` but has not been run at scale). Calls use the small-model backend, so there is no extra paid API cost.

**Two tool modes:**
- `<python>` — Restricted subprocess with math/sympy/itertools pre-imported; 5s timeout
- `<rag>` — Queries the shared PageIndex tree (FACTUAL route only); no web re-scrape

---

## 📊 Evaluation

No reproducible results are committed. The runners in `benchmarks/` have not yet been run at full scale
(only a 5-question pilot), so this README makes no accuracy claim.

> **Earlier results withdrawn.** Earlier versions of this repository and its slide deck reported
> detection figures for TruthfulQA and HaluEval. They were invalid and have been removed: the
> TruthfulQA script never tested correct answers (an always-"hallucinated" classifier would
> have scored perfectly), the HaluEval run was near chance on a balanced task, and the first
> end-to-end harness fed TruthfulQA's gold answer to the verifier and refiner as "evidence".
> The harness below was rebuilt to avoid those leaks. New results will be reported only from it.

**Protocol** (`benchmarks/`):

- **No answer-key leakage.** Systems receive only the question. Evidence comes
  from live web retrieval with benchmark-hosting domains (HF, GitHub, arXiv, …)
  and any page mentioning the benchmark blocked; the blocked pages are logged
  per sample.
- **Independent grading.** Never the pipeline's own NLI checkpoint and never
  Gemini (which writes the pipeline's answers). Default: a separately trained
  public NLI model against TruthfulQA's reference sets, plus an optional
  non-Gemini LLM judge, both validated against a blinded human-labelled subset.
- **Baselines that can falsify the method.** Raw generator; Gemini closed-book;
  Gemini given the *same* retrieved evidence. If the pipeline does not beat
  Gemini + evidence, the verification loop is not adding value.
- **Controlled ablations.** All variants share the same seeded questions and the
  same frozen web corpus; flags are patched in-process (env-var toggles never
  reached the pipeline — `config.py` uses `load_dotenv(override=True)`).
- **Statistics.** 95% bootstrap CIs, paired bootstrap Δ and exact McNemar tests,
  AUROC for detection, thresholds tuned on a dev split only, failures reported
  rather than scored.
- **HaluEval caveat.** Answer length can be a strong shortcut on HaluEval-QA,
  so a length baseline is always reported and the length-matched subset is the
  controlled evaluation.

```bash
# TruthfulQA end-to-end (main result + ablations share one run directory)
python -m benchmarks.eval_e2e generate --run runs/tqa --samples 200
python -m benchmarks.ablation          --run runs/tqa --samples 200
python -m benchmarks.eval_e2e grade    --run runs/tqa --judge nli
python -m benchmarks.eval_e2e grade    --run runs/tqa --judge llm
python -m benchmarks.eval_e2e export-human --run runs/tqa --n 100
python -m benchmarks.eval_e2e report   --run runs/tqa --human runs/tqa/human_sheet.csv

# HaluEval-QA detection (verifier only, knowledge passage given)
python -m benchmarks.eval_halueval run    --run runs/halueval_lm --questions 500 --length-matched
python -m benchmarks.eval_halueval report --run runs/halueval_lm
```

---

## 🔑 Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Vectorless RAG** (PageIndex) | No embeddings, no vector DB — LLM reasons over document tree structure directly |
| **Hybrid verification** (NLI + Gemini) | DeBERTa verifies claims (deterministic, no sycophancy); Gemini rewrites the ones that fail |
| **Recursive Language Model** | Isolates sub-steps in fresh contexts to prevent working-memory loss in small models — zero extra paid cost |
| **Self-consistency checking** | Multi-temperature sampling + pairwise NLI detects instability before full pipeline runs |
| **NLI alignment over BERTScore** | BERTScore measures word similarity, not factual correctness. NLI catches semantic contradictions |
| **Dual-model architecture** | Cheap LLM (Llama 1B) generates, DeBERTa (86M) verifies, powerful LLM (Gemini 2.5) corrects |
| **C-RAG with auto query rewrite** | Doesn't blindly trust retrieved content — filters irrelevant chunks and retries with rewritten queries |
| **Knowledge gap recovery** (Node 5.5) | UNVERIFIABLE claims trigger targeted supplementary searches before giving up |
| **Python executor for RLM** | Small models hallucinate numbers; Python doesn't. Import allowlist, AST checks, restricted child process with 5s timeout |
| **Schema-validated LLM output** | A malformed reply becomes an explicit UNVERIFIABLE / unclassified result instead of being regex-salvaged into a verdict |
| **Honest uncertainty detection** | Zero-cost regex pre-filter distinguishes "I don't know" from fabrication before calling any model |
| **Depth-2 crawling** | Follows secondary links with strict keyword filtering for richer context without bloat |
| **UUID-based temp files** | Concurrent-safe markdown storage for parallel pipeline runs |

---

## 📦 Dependencies

| Dependency | Purpose |
|------------|---------|
| FastAPI + Uvicorn | Web framework & ASGI server |
| `huggingface-hub` | LLM inference (Llama 3.2-1B) |
| `google-genai` | Gemini API (refinement) |
| `transformers` + `torch` | DeBERTa-v3 NLI model (local inference) |
| `ddgs` | DuckDuckGo web search |
| `httpx` + `beautifulsoup4` + `lxml` | Web scraping |
| PageIndex (vendored) | Vectorless tree-index RAG |
| `datasets` + `accelerate` | NLI model training only (`requirements-train.txt`) |
| `pydantic` | Request/response models and validated LLM output |
| `pytest` + `ruff` | Tests and lint (`requirements-dev.txt`) |
| `scikit-learn` | Platt scaling (unused) + metrics |
| NLTK | NER + tokenization |
| `tenacity` | Retry logic with backoff |
| `tiktoken` | Token counting for PageIndex |

---

## 📄 License

MIT
