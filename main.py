from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, List


import nltk  # type: ignore[import-untyped]
from fastapi import FastAPI, HTTPException  # type: ignore[import-untyped, import-not-found]
from fastapi.middleware.cors import CORSMiddleware  # type: ignore[import-untyped, import-not-found]
from pydantic import BaseModel, Field  # type: ignore[import-untyped, import-not-found]

# ── Config ────────────────────────────────────────────────────────────────────
from config import (  # type: ignore[import-not-found]
    generate_md_path,
    ENABLE_SELF_CONSISTENCY,
    ENABLE_RLM_REASONING,
    ENABLE_ICR,
    ENABLE_EGV,
)

# ── Node imports ──────────────────────────────────────────────────────────────
from nodes.gatekeeper import classify_query, classify_reasoning_subtype  # type: ignore[import-not-found] # Node 0
from nodes.generator import generate_llm_output               # type: ignore[import-not-found] # Node 1
from nodes.web_search import extract_keywords, search_and_scrape, targeted_gap_search  # type: ignore[import-not-found] # Nodes 2-3
from nodes.pageindex_rag import run_pageindex_rag_with_bertscore  # type: ignore[import-not-found] # Node 4+BERTScore
from nodes.claim_verifier import verify_claims                 # type: ignore[import-not-found] # Node 5
from nodes.refiner import refine_with_evidence, refine_response  # type: ignore[import-not-found] # Node 6
from nodes.recursive_reasoner import recursive_reason  # type: ignore[import-not-found] # Node 1.5 (RLM)
from nodes.iterative_refiner import iterative_refine  # type: ignore[import-not-found] # ICR (Contribution 1)
from nodes.execution_verifier import verify_code, verify_math, has_code, has_math  # type: ignore[import-not-found] # EGV (Contribution 2)
from nodes.query_cache import get_cache  # type: ignore[import-not-found] # Query cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("hallu-check")


# ── NLTK resource bootstrap ──────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    for name in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{name}")
        except LookupError:
            logger.info("Downloading NLTK %s…", name)
            nltk.download(name, quiet=True)
    logger.info("NLTK ready. Hallu-Check Agentic Pipeline is live.")
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Hallu-Check — Agentic LLM Hallucination Detection API",
    description=(
        "Agentic multi-hop hallucination detection pipeline with semantic routing "
        "(Gatekeeper), Corrective RAG (C-RAG), claim-level NLI verification, "
        "and BERTScore."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
        "https://hallu-check.vercel.app",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        json_schema_extra={"examples": ["What is the capital of France?"]},
    )
    conversation_history: list[dict] | None = Field(
        default=None,
        description="Prior turns as [{role, content}] to maintain multi-turn context.",
    )


class SummarizeRequest(BaseModel):
    history: list[dict] = Field(..., description="Conversation turns to summarize.")


class SummarizeResponse(BaseModel):
    summary: str


class ClaimVerdictSchema(BaseModel):
    claim: str
    verdict: str           # SUPPORTED, CONTRADICTED, UNVERIFIABLE, NO_CLAIM, HONEST_UNCERTAINTY
    evidence: str          # RAG snippet backing the verdict
    confidence: float      # 0.0–1.0
    reasoning: str = ""    # Brief reasoning chain for the verdict
    verification_method: str = "NLI"  # "NLI", "EGV_CODE", "EGV_MATH" — per-claim verifier used


class GenerateResponse(BaseModel):
    query: str
    query_category: str                       # FACTUAL, REASONING, CHITCHAT
    llm_output: str
    rag_output: str
    alignment_score: Dict[str, Any]           # NLI-based alignment (replaces bertscore)
    claim_verdicts: List[ClaimVerdictSchema]   # Per-claim breakdown
    hallucination_score: float                 # 0.0 (clean) → 1.0 (fully hallucinated)
    hallucination_detected: bool              # Clear boolean flag
    hallucination_summary: str                # Human-readable summary
    verification_method: str = "gemini"       # "nli" or "gemini" — which verifier was used
    final_answer: str
    cache_hit: bool = False
    refinement_failed: bool = False           # True if hallucination was detected but refinement couldn't fix it


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", tags=["meta"])
async def health() -> dict:
    return {"status": "ok", "service": "hallu-check", "version": "3.0.0"}


# ── CHITCHAT handler ─────────────────────────────────────────────────────────
async def _handle_chitchat(query: str, history: list | None = None) -> GenerateResponse:
    logger.info("── Route: CHITCHAT → Node 1 only")

    llm_output = await asyncio.to_thread(generate_llm_output, query, history)

    return GenerateResponse(
        query=query,
        query_category="CHITCHAT",
        llm_output=llm_output,
        rag_output="",
        alignment_score={"precision": 1.0, "recall": 1.0, "f1": 1.0},
        claim_verdicts=[],
        hallucination_score=0.0,
        hallucination_detected=False,
        hallucination_summary="Conversational query — no fact-checking required.",
        final_answer=llm_output,
    )


# ── REASONING handler ────────────────────────────────────────────────────────
async def _handle_reasoning(query: str, history: list | None = None) -> GenerateResponse:
    # Sub-classify the REASONING query
    reasoning_subtype = await asyncio.to_thread(classify_reasoning_subtype, query)
    logger.info("── Route: %s → specialized pipeline", reasoning_subtype)

    # ── Node 1: LLM Generator ────────────────────────────────────────
    logger.info("── Node 1: Generating answer with LLM…")
    llm_output = await asyncio.to_thread(generate_llm_output, query, history)

    # ── Node 1.5: Recursive Language Model reasoning (optional) ──────
    # RLM only runs for REASONING_LOGIC. For CODE/MATH, the LLM's code
    # output must be preserved — RLM's _compose step would summarize it
    # into a brief answer (e.g., "2") destroying the code solution.
    reasoned_output = llm_output
    if ENABLE_RLM_REASONING and reasoning_subtype == "REASONING_LOGIC":
        logger.info("── Node 1.5: Recursive reasoning (RLM)…")
        try:
            reasoned_output = await recursive_reason(query, llm_output)
        except Exception as rlm_exc:
            logger.warning("── Node 1.5: RLM failed (%s) — using Node 1 output.", rlm_exc)
            reasoned_output = llm_output
    elif reasoning_subtype != "REASONING_LOGIC":
        logger.info("── Node 1.5: Skipping RLM for %s (EGV handles verification).", reasoning_subtype)

    # ── Synthetic context for reasoning queries ──────────────────────
    rag_output = "No external context required for reasoning/logic queries."
    alignment = {"precision": 0.5, "recall": 0.5, "f1": 0.5}

    # ── EGV: Execution-Grounded Verification (for CODE/MATH) ─────────
    execution_verdict = None
    if ENABLE_EGV and reasoning_subtype in ("REASONING_CODE", "REASONING_MATH"):
        logger.info("── EGV: Execution-based verification (%s)…", reasoning_subtype)
        try:
            if reasoning_subtype == "REASONING_CODE" and has_code(reasoned_output):
                execution_verdict = await asyncio.to_thread(
                    verify_code, reasoned_output, query
                )
                logger.info(
                    "── EGV: Code verdict=%s score=%.2f (%d/%d tests passed)",
                    execution_verdict.verdict,
                    execution_verdict.score,
                    execution_verdict.passed_tests,
                    execution_verdict.total_tests,
                )
            elif reasoning_subtype == "REASONING_MATH" and has_math(reasoned_output):
                execution_verdict = await asyncio.to_thread(
                    verify_math, reasoned_output, query
                )
                logger.info(
                    "── EGV: Math verdict=%s score=%.2f",
                    execution_verdict.verdict,
                    execution_verdict.score,
                )
        except Exception as egv_exc:
            logger.warning("── EGV: Execution verification failed (%s).", egv_exc)

    # ── Node 5: Claim Verification ───────────────────────────────────
    logger.info("── Node 5: Claim verification…")
    nli_alignment = alignment.get("alignment_score", alignment.get("f1", 0.5))
    hallu_report = await asyncio.to_thread(
        verify_claims,
        reasoned_output,
        rag_output,
        query,
        alignment["f1"],
        nli_alignment,
    )

    # If EGV found failures, boost the hallucination score
    if execution_verdict and execution_verdict.verdict == "FAIL":
        # Execution failures are more reliable than NLI for code/math
        egv_penalty = (1.0 - execution_verdict.score) * 0.7
        original_score = hallu_report.hallucination_score
        hallu_report.hallucination_score = min(
            1.0, max(hallu_report.hallucination_score, egv_penalty)
        )
        hallu_report.hallucination_detected = True
        hallu_report.summary += (
            f" Execution verification: {execution_verdict.failed_tests}/"
            f"{execution_verdict.total_tests} tests failed."
        )
        logger.info(
            "── EGV: Boosted hallucination score %.4f → %.4f (EGV penalty=%.4f)",
            original_score, hallu_report.hallucination_score, egv_penalty,
        )

    logger.info(
        "── Node 5: hallucination_score=%.4f  detected=%s  claims=%d",
        hallu_report.hallucination_score,
        hallu_report.hallucination_detected,
        len(hallu_report.claim_verdicts),
    )

    # ── Node 6: ICR (Iterative Convergent Refinement) ────────────────
    final_answer = reasoned_output
    report_dict = hallu_report.to_dict()
    report_dict["original_output"] = reasoned_output

    # Pass the specific reasoning subtype so the refiner can select
    # the appropriate prompt (e.g., code-aware for REASONING_CODE)
    refiner_route = reasoning_subtype  # REASONING_CODE, REASONING_MATH, or REASONING_LOGIC

    if hallu_report.hallucination_detected:
        logger.info("── Node 6: Hallucination detected — starting ICR…")
        if ENABLE_ICR:
            try:
                icr_result = await asyncio.to_thread(
                    iterative_refine,
                    query,
                    reasoned_output,
                    rag_output,
                    hallu_report,
                    refiner_route,
                )
                if icr_result.final_answer:
                    final_answer = icr_result.final_answer
                    logger.info(
                        "── ICR: %s after %d rounds (%.4f → %.4f)",
                        "Converged" if icr_result.converged else "Stopped",
                        icr_result.total_rounds,
                        icr_result.initial_score,
                        icr_result.final_score,
                    )
            except Exception as icr_exc:
                logger.warning("── ICR failed (%s), trying one-shot refine.", icr_exc)
                try:
                    refined = await asyncio.to_thread(
                        refine_with_evidence, query, rag_output, report_dict, refiner_route,
                    )
                    if refined:
                        final_answer = refined
                except Exception as refine_exc:
                    logger.warning("── One-shot refine also failed (%s).", refine_exc)
        else:
            # ICR disabled — use original one-shot refiner
            try:
                refined = await asyncio.to_thread(
                    refine_with_evidence, query, rag_output, report_dict, refiner_route,
                )
                if refined:
                    final_answer = refined
            except Exception as refine_exc:
                logger.warning("── Node 6: Refinement failed (%s).", refine_exc)
    else:
        logger.info("── Node 6: No hallucination — keeping original answer.")

    refinement_failed = (
        hallu_report.hallucination_detected
        and final_answer.strip() == reasoned_output.strip()
    )

    return GenerateResponse(
        query=query,
        query_category="REASONING",
        llm_output=llm_output,
        rag_output=rag_output,
        alignment_score=alignment,
        claim_verdicts=[
            ClaimVerdictSchema(
                claim=cv.claim,
                verdict=cv.verdict,
                evidence=cv.evidence,
                confidence=cv.confidence,
                reasoning=cv.reasoning,
                verification_method=cv.verification_method,
            )
            for cv in hallu_report.claim_verdicts
        ],
        hallucination_score=hallu_report.hallucination_score,
        hallucination_detected=hallu_report.hallucination_detected,
        hallucination_summary=hallu_report.summary,
        verification_method=hallu_report.verification_method,
        final_answer=final_answer,
        refinement_failed=refinement_failed,
    )


# ── FACTUAL handler ──────────────────────────────────────────────────────────
async def _handle_factual(query: str, history: list | None = None) -> GenerateResponse:
    logger.info("── Route: FACTUAL → full pipeline")

    # ── Cache check ───────────────────────────────────────────────────────────
    cache = get_cache()
    cached = cache.lookup(query)
    if cached:
        logger.info("── Cache HIT — skipping pipeline")
        return GenerateResponse(
            query=query,
            query_category="FACTUAL",
            llm_output=cached["final_answer"],
            rag_output="",
            alignment_score={"precision": 1.0, "recall": 1.0, "f1": 1.0},
            claim_verdicts=[],
            hallucination_score=cached["hallucination_score"],
            hallucination_detected=False,
            hallucination_summary="Answered from cache — previously verified.",
            verification_method=cached["verification_method"],
            final_answer=cached["final_answer"],
            cache_hit=True,
        )

    # Generate a unique temp markdown path for this request
    md_path = generate_md_path()

    try:
        # ── Node 1: LLM Generator ────────────────────────────────────
        logger.info("── Node 1: Generating preliminary answer with LLM…")
        llm_output = await asyncio.to_thread(generate_llm_output, query, history)

        # ── Node 1.5: Self-Consistency Check (optional) ──────────────
        consistency_result = None
        if ENABLE_SELF_CONSISTENCY:
            logger.info("── Node 1.5: Self-consistency check…")
            try:
                from nodes.self_consistency import check_self_consistency  # type: ignore[import-not-found]
                consistency_result = await asyncio.to_thread(
                    check_self_consistency, query, llm_output
                )
                logger.info(
                    "── Node 1.5: consistency_score=%.3f  consistent=%s  high_risk=%s",
                    consistency_result["consistency_score"],
                    consistency_result["is_consistent"],
                    consistency_result["is_high_risk"],
                )
            except Exception as e:
                logger.warning("── Node 1.5: Self-consistency check failed (%s), proceeding.", e)

        # ── Node 2: Keyword Extraction ────────────────────────────────
        logger.info("── Node 2: Extracting search keywords…")
        keywords = await asyncio.to_thread(extract_keywords, query)

        # ── Node 3: Web Search + Scrape + C-RAG ──────────────────────
        logger.info("── Node 3: Searching & scraping (depth-2 + C-RAG)…")
        md_path, _ = await asyncio.to_thread(
            search_and_scrape,
            keywords,
            True,       # enable_depth2
            query,
            md_path,    # UUID-based temp file
        )

        # ── Node 4: PageIndex RAG + BERTScore ────────────────────────
        logger.info("── Node 4: Building tree index, retrieving context…")
        eval_result = await run_pageindex_rag_with_bertscore(md_path, query, llm_output)
        rag_output = eval_result["rag_output"]
        alignment = eval_result["alignment_score"]

        # ── Node 4.5: RLM reasoning (DISABLED on FACTUAL route) ──────
        # RLM is designed for REASONING queries (math, logic, code) where
        # the model needs to decompose multi-step problems. On FACTUAL
        # queries, web search + RAG already provides the evidence, and the
        # small Llama model tends to confuse acronyms during decomposition
        # (e.g., BPE → BERT), making the output worse. RLM only runs on
        # the REASONING route (see _handle_reasoning).
        reasoned_output = llm_output

        # ── Node 5: Claim-Level Verification ─────────────────────────
        logger.info("── Node 5: Claim extraction + NLI verification…")
        nli_alignment = alignment.get("alignment_score", alignment.get("f1", 0.0))
        hallu_report = await asyncio.to_thread(
            verify_claims,
            reasoned_output,
            rag_output,
            query,
            alignment["f1"],
            nli_alignment,
        )
        report_dict = hallu_report.to_dict()

        logger.info(
            "── Node 5: hallucination_score=%.4f  detected=%s  claims=%d",
            hallu_report.hallucination_score,
            hallu_report.hallucination_detected,
            len(hallu_report.claim_verdicts),
        )

        # ── Node 5.5: Knowledge Gap Recovery ──────────────────────────
        # If there are UNVERIFIABLE claims, run a targeted search for
        # the specific missing information before refinement.
        unverifiable_claims = [
            cv.claim for cv in hallu_report.claim_verdicts
            if cv.verdict == "UNVERIFIABLE"
        ]

        enriched_rag = rag_output  # default: use original RAG output
        if unverifiable_claims and hallu_report.hallucination_detected:
            logger.info(
                "── Node 5.5: %d unverifiable claim(s) — running gap recovery…",
                len(unverifiable_claims),
            )
            try:
                supplementary = await asyncio.to_thread(
                    targeted_gap_search,
                    unverifiable_claims,
                    query,
                )
                if supplementary:
                    enriched_rag = rag_output + "\n\n" + supplementary
                    logger.info(
                        "── Node 5.5: Enriched RAG context with %d chars of supplementary data.",
                        len(supplementary),
                    )
                else:
                    logger.info("── Node 5.5: No supplementary context found.")
            except Exception as gap_exc:
                logger.warning(
                    "── Node 5.5: Gap recovery failed (%s), proceeding without.",
                    gap_exc,
                )

        # ── Node 6: ICR (Iterative Convergent Refinement) ────────────
        final_answer = reasoned_output

        if hallu_report.hallucination_detected:
            logger.info("── Node 6: Hallucination detected — starting ICR…")
            if ENABLE_ICR:
                try:
                    icr_result = await asyncio.to_thread(
                        iterative_refine,
                        query,
                        reasoned_output,
                        enriched_rag[:15000],
                        hallu_report,
                        "FACTUAL",
                    )
                    if icr_result.final_answer:
                        final_answer = icr_result.final_answer
                        logger.info(
                            "── ICR: %s after %d rounds (%.4f → %.4f)",
                            "Converged" if icr_result.converged else "Stopped",
                            icr_result.total_rounds,
                            icr_result.initial_score,
                            icr_result.final_score,
                        )
                except Exception as icr_exc:
                    logger.warning("── ICR failed (%s), trying one-shot refine.", icr_exc)
                    try:
                        refined = await asyncio.to_thread(
                            refine_with_evidence,
                            query,
                            enriched_rag[:15000],
                            report_dict,
                            "FACTUAL",
                        )
                        if refined:
                            final_answer = refined
                    except Exception as refine_exc:
                        logger.warning("── One-shot refine also failed (%s).", refine_exc)
            else:
                # ICR disabled — use original one-shot refiner
                try:
                    refined = await asyncio.to_thread(
                        refine_with_evidence,
                        query,
                        enriched_rag[:15000],
                        report_dict,
                        "FACTUAL",
                    )
                    if refined:
                        final_answer = refined
                    else:
                        logger.warning(
                            "── Node 6: Evidence-based refinement empty. Trying basic…"
                        )
                        basic_refined = await asyncio.to_thread(
                            refine_response,
                            query,
                            enriched_rag[:15000],
                        )
                        if basic_refined:
                            final_answer = basic_refined
                except Exception as refine_exc:
                    logger.warning(
                        "── Node 6: Refinement failed (%s). Using original.", refine_exc,
                    )
        else:
            logger.info("── Node 6: No hallucination — keeping original answer.")

        # ── Node 7: Final Output ─────────────────────────────────────
        logger.info(
            "═══════ Pipeline complete | hallu_score=%.4f | alignment F1=%.4f ═══════",
            hallu_report.hallucination_score,
            alignment["f1"],
        )

        # ── Cache store: persist only verified answers ────────────────────────
        if hallu_report.hallucination_score < 0.35:
            try:
                get_cache().store(
                    query, final_answer,
                    hallu_report.hallucination_score,
                    hallu_report.verification_method,
                )
            except Exception as cache_exc:
                logger.debug("Cache store skipped: %s", cache_exc)

        refinement_failed = (
            hallu_report.hallucination_detected
            and final_answer.strip() == reasoned_output.strip()
        )

        return GenerateResponse(
            query=query,
            query_category="FACTUAL",
            llm_output=llm_output,
            rag_output=rag_output,
            alignment_score=alignment,
            claim_verdicts=[
                ClaimVerdictSchema(
                    claim=cv.claim,
                    verdict=cv.verdict,
                    evidence=cv.evidence,
                    confidence=cv.confidence,
                    reasoning=cv.reasoning,
                    verification_method=cv.verification_method,
                )
                for cv in hallu_report.claim_verdicts
            ],
            hallucination_score=hallu_report.hallucination_score,
            hallucination_detected=hallu_report.hallucination_detected,
            hallucination_summary=hallu_report.summary,
            verification_method=hallu_report.verification_method,
            final_answer=final_answer,
            refinement_failed=refinement_failed,
        )

    finally:
        # ── Cleanup: Remove UUID-based temp markdown file ─────────────
        try:
            if os.path.exists(md_path):
                os.remove(md_path)
                logger.debug("Cleaned up temp markdown: %s", md_path)
        except OSError as e:
            logger.warning("Failed to cleanup temp file %s: %s", md_path, e)


# ── Pipeline-level timeout (seconds) ─────────────────────────────────────────
_PIPELINE_TIMEOUT = 300  # 5 minutes — enough for massive inputs through all nodes

# ── Main pipeline endpoint ───────────────────────────────────────────────────
@app.post("/generate", response_model=GenerateResponse, tags=["pipeline"])
async def generate(payload: GenerateRequest) -> GenerateResponse:
    query = payload.query
    history = payload.conversation_history or []
    logger.info("═══════ Pipeline start: %r (history=%d turns) ═══════", query, len(history))

    try:
        return await asyncio.wait_for(
            _run_pipeline(query, history), timeout=_PIPELINE_TIMEOUT
        )

    except asyncio.TimeoutError:
        logger.error("Pipeline timed out after %ds for query: %r", _PIPELINE_TIMEOUT, query[:100])
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline timed out after {_PIPELINE_TIMEOUT}s. Try a shorter query.",
        )
    except ValueError as exc:
        # Payload-too-large errors raised by generator.py
        logger.warning("Pipeline payload error: %s", exc)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except HTTPException:
        raise  # Re-raise HTTP exceptions as-is
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline error: {exc}",
        ) from exc


async def _run_pipeline(query: str, history: list | None = None) -> GenerateResponse:
    # ── Node 0: Gatekeeper — classify query ──────────────────────
    logger.info("── Node 0: Classifying query…")
    classification = await asyncio.to_thread(classify_query, query)
    category = classification["category"]
    confidence = classification["confidence"]
    logger.info(
        "── Node 0: Category=%s (confidence=%.2f)", category, confidence,
    )

    # ── Route based on classification ─────────────────────────────
    if category == "CHITCHAT":
        return await _handle_chitchat(query, history)
    elif category == "REASONING":
        return await _handle_reasoning(query, history)
    else:
        return await _handle_factual(query, history)


@app.get("/cache/stats", tags=["meta"])
async def cache_stats() -> dict:
    return get_cache().stats()


@app.post("/summarize", response_model=SummarizeResponse, tags=["pipeline"])
async def summarize_history(payload: SummarizeRequest) -> SummarizeResponse:
    """Compress conversation history into a 2-3 sentence summary using the LLM."""
    turns = payload.history
    if not turns:
        return SummarizeResponse(summary="")

    transcript = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in turns
        if msg.get("role") in ("user", "assistant")
    )

    prompt = (
        "Summarize the following conversation in 2-3 concise sentences. "
        "Preserve key facts and conclusions. Return ONLY the summary, no preamble.\n\n"
        f"{transcript}"
    )

    try:
        summary = await asyncio.to_thread(generate_llm_output, prompt)
        logger.info("Summarized %d turns into %d chars.", len(turns), len(summary))
        return SummarizeResponse(summary=summary.strip())
    except Exception as exc:
        logger.error("Summarization failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn  # type: ignore[import-untyped, import-not-found]

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
