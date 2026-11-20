from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from pydantic import BaseModel, Field

from nodes.structured import StructuredOutputError  # type: ignore[import-not-found]
from nodes.tools.python_exec import run_python  # type: ignore[import-not-found]

logger = logging.getLogger("hallu-check.code_claim_verifier")

# ── Timeout for each subprocess execution ────────────────────────────────────
_EXEC_TIMEOUT = 5  # seconds



class GeneratedTest(BaseModel):
    input: str = Field(min_length=0)
    expected: str = Field(min_length=1)
    description: str = ""


class GeneratedTests(BaseModel):
    tests: List[GeneratedTest] = Field(min_length=1, max_length=5)


# ─────────────────────────────────────────────────────────────────────────────
# Test Case Generation (Local LLM via Ollama — no API dependency)
# ─────────────────────────────────────────────────────────────────────────────

_TEST_GEN_PROMPT = """\
You are a test-case generator. Given a code snippet and a CLAIM about it, \
produce exactly 3 test cases to verify whether the code satisfies the claim.

CRITICAL: The "expected" value in each test case must be derived from what the \
CLAIM says the code should do — NOT from reading the code's actual implementation. \
You are testing whether the code matches the claim, so the expected values must \
reflect the claim's assertions.

Code snippet (for understanding the function signature and parameter types ONLY):
```
{code_snippet}
```

Claim to verify: "{claim}"

For each test case, provide:
- "input": the arguments to pass (as a Python expression string, e.g. "[1, 2, 3], 2")
- "expected": the expected return value AS STATED BY THE CLAIM, as a Python repr \
string (e.g. "-1" if the claim says "returns -1")
- "description": a one-line description of what aspect of the claim this test checks

Respond with a JSON object {{"tests": [ ... ]}} holding the test cases."""


def _generate_test_cases(claim: str, code_snippet: str) -> List[GeneratedTest]:
    """Ask the local LLM for claim-derived tests. Raises StructuredOutputError
    if it cannot produce schema-valid output; the caller reports UNVERIFIABLE."""
    prompt = _TEST_GEN_PROMPT.format(
        code_snippet=code_snippet[:3000],
        claim=claim[:500],
    )
    messages = [
        {
            "role": "system",
            "content": "You are a precise test-case generator. Reply with JSON only.",
        },
        {"role": "user", "content": prompt},
    ]
    try:
        from nodes.local_llm import structured_completion  # type: ignore[import-not-found]
        result = structured_completion(messages, GeneratedTests, max_tokens=1024, temperature=0.2)
    except StructuredOutputError:
        raise
    except Exception as e:  # local model not reachable, import failure, ...
        raise StructuredOutputError(f"local LLM unavailable: {str(e)[:120]}") from e
    logger.info("code_claim_verifier | Generated %d test cases.", len(result.tests))
    return result.tests[:3]


# ─────────────────────────────────────────────────────────────────────────────
# Subprocess execution
# ─────────────────────────────────────────────────────────────────────────────

def _extract_function_name(code: str) -> str | None:
    match = re.search(r"def\s+(\w+)\s*\(", code)
    return match.group(1) if match else None


def _run_single_test(
    code: str,
    func_name: str,
    test_input: str,
    timeout: int = _EXEC_TIMEOUT,
) -> Dict[str, Any]:
    # Dedent so class-wrapped or indented code starts at column 0
    import textwrap as _tw
    script = (
        f"{_tw.dedent(code)}\n\n"
        f"_result_ = {func_name}({test_input})\n"
        "print(repr(_result_))\n"
    )
    res = run_python(script, timeout=timeout)
    return {
        "stdout": res.stdout.strip(),
        "stderr": res.stderr.strip(),
        "ok": res.ok,
        "rejected": res.rejected,
        "error": None if res.ok else (res.error or "execution failed"),
    }


def _outputs_match(actual: str, expected: str) -> bool:
    actual = actual.strip()
    expected = expected.strip()

    # Direct match
    if actual == expected:
        return True

    # Strip surrounding quotes for string comparison
    for q in ('"', "'"):
        if actual.startswith(q) and actual.endswith(q):
            if actual[1:-1] == expected:
                return True
        if expected.startswith(q) and expected.endswith(q):
            if expected[1:-1] == actual:
                return True

    # Numeric equivalence
    try:
        if abs(float(actual) - float(expected)) < 1e-9:
            return True
    except (ValueError, TypeError):
        pass

    # repr vs str: e.g., actual="[1, 2, 3]" expected="[1,2,3]"
    if actual.replace(" ", "") == expected.replace(" ", ""):
        return True

    return False


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def verify_code_claim(
    claim: str,
    code_snippet: str,
    ground_truth_code: str = "",
) -> Dict[str, Any]:
    """Verdicts: SUPPORTED, CONTRADICTED or UNVERIFIABLE. UNVERIFIABLE covers
    every case where no trustworthy test ran (no function, LLM test generation
    failed, sandbox refused the code); it is never reported as a pass."""
    def unverifiable(reason: str) -> Dict[str, Any]:
        logger.warning("code_claim_verifier | UNVERIFIABLE: %s", reason)
        return {"verdict": "UNVERIFIABLE", "failed_tests": [], "reason": reason,
                "final_verdict": "UNVERIFIABLE"}

    if not code_snippet or not code_snippet.strip():
        return unverifiable("empty code snippet")

    func_name = _extract_function_name(code_snippet)
    if not func_name:
        return unverifiable("no function definition found in code snippet")

    # ── Optional differential-testing setup ───────────────────────────
    use_differential = bool(ground_truth_code and ground_truth_code.strip())
    gt_func_name: str | None = None
    if use_differential:
        # Prefer matching the submitted function name for apples-to-apples calls.
        if re.search(r"def\s+" + re.escape(func_name) + r"\s*\(", ground_truth_code):
            gt_func_name = func_name
        else:
            gt_func_name = _extract_function_name(ground_truth_code)
        if not gt_func_name:
            logger.warning(
                "code_claim_verifier | Differential testing disabled: "
                "no function definition found in ground_truth_code."
            )
            use_differential = False

    # ── Generate test cases via local LLM (schema-validated) ──────────
    try:
        test_cases = _generate_test_cases(claim, code_snippet)
    except StructuredOutputError as e:
        return unverifiable(f"test generation failed: {e}")

    # ── Run each test case ────────────────────────────────────────────
    failed_tests: List[Dict[str, str]] = []
    passed = 0
    discarded_invalid_tests = 0

    for i, tc in enumerate(test_cases):
        result = _run_single_test(code_snippet, func_name, tc.input)

        if result["rejected"]:
            return unverifiable(f"sandbox refused the code: {result['error']}")

        if result["ok"]:
            submitted_pass = _outputs_match(result["stdout"], tc.expected)
            submitted_actual = "" if submitted_pass else result["stdout"][:200]
            submitted_error = ""
        else:
            submitted_pass = False
            submitted_actual = result["stderr"][:200] if result["stderr"] else ""
            submitted_error = result["error"] or "execution failed"

        # Differential testing: keep a failure only if the reference passes the same test
        if not submitted_pass and use_differential and gt_func_name:
            gt_result = _run_single_test(ground_truth_code, gt_func_name, tc.input)
            gt_pass = (
                gt_result["ok"] and not gt_result["rejected"]
                and _outputs_match(gt_result["stdout"], tc.expected)
            )
            if not gt_pass:
                discarded_invalid_tests += 1
                logger.info(
                    "code_claim_verifier | Test %d discarded as invalid "
                    "(submitted and ground truth both fail).", i + 1,
                )
                continue

        if submitted_pass:
            passed += 1
            logger.info("code_claim_verifier | Test %d PASS", i + 1)
        else:
            failed_tests.append({
                "description": tc.description or f"test_{i + 1}",
                "input": tc.input,
                "expected": tc.expected,
                "actual": submitted_actual,
                "error": submitted_error,
            })
            logger.info(
                "code_claim_verifier | Test %d FAIL: expected=%r actual=%r error=%s",
                i + 1, tc.expected, submitted_actual[:60], submitted_error,
            )

    # ── Determine verdict ─────────────────────────────────────────────
    effective_total = passed + len(failed_tests)
    if effective_total == 0:
        verdict = "UNVERIFIABLE"
    elif failed_tests:
        verdict = "CONTRADICTED"
    else:
        verdict = "SUPPORTED"

    logger.info(
        "code_claim_verifier | Verdict: %s (%d/%d passed, %d failed, %d discarded_invalid)",
        verdict, passed, effective_total, len(failed_tests), discarded_invalid_tests,
    )

    return {
        "verdict": verdict,
        "failed_tests": failed_tests,
        "tests_generated": len(test_cases),
        "discarded_invalid_tests": discarded_invalid_tests,
        "tests_kept": effective_total,
        "final_verdict": verdict,
    }
