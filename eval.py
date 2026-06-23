"""
eval.py

Lightweight evaluation harness for the diagnosis pipeline. Runs a fixed
set of test log snippets through `diagnose()` and checks:

1. Retrieval accuracy: did the top retrieved case match the expected KB
   entry id for that test snippet?
2. Answer quality (cheap proxy): does the LLM's root_cause mention the
   expected keyword(s)?

This isn't a rigorous eval suite -- it's intentionally simple, but it's
enough to demonstrate the "evaluation techniques" piece of the course
and to give you a regression check when you change prompts or the KB.

Usage:
    python eval.py
"""

import json
import datetime
from dataclasses import dataclass

from rag_chain import diagnose

@dataclass
class TestCase:
    user_log: str
    expected_kb_id: str
    expected_keyword: str


TEST_CASES: list[TestCase] = [
    TestCase(
        user_log="AttributeError: 'NoneType' object has no attribute 'strip'",
        expected_kb_id="py-001",
        expected_keyword="none",
    ),
    TestCase(
        user_log="KeyError: 'user_id'",
        expected_kb_id="py-002",
        expected_keyword="key",
    ),
    TestCase(
        user_log="RecursionError: maximum recursion depth exceeded while calling a Python object",
        expected_kb_id="py-003",
        expected_keyword="recursion",
    ),
    TestCase(
        user_log="ImportError: cannot import name 'User' from partially initialized module 'models'",
        expected_kb_id="py-004",
        expected_keyword="circular",
    ),
    TestCase(
        user_log="TypeError: Object of type datetime is not JSON serializable",
        expected_kb_id="py-005",
        expected_keyword="serial",
    ),
    TestCase(
        user_log="TypeError: Cannot read properties of undefined (reading 'name')",
        expected_kb_id="js-001",
        expected_keyword="undefined",
    ),
    TestCase(
        user_log="Warning: Maximum update depth exceeded. This can happen when a component calls setState inside useEffect",
        expected_kb_id="js-003",
        expected_keyword="loop",
    ),
    TestCase(
        user_log="ERROR: deadlock detected. Process 1234 waits for ShareLock on transaction 5678",
        expected_kb_id="sql-001",
        expected_keyword="lock",
    ),
    TestCase(
        user_log="connect ECONNREFUSED 127.0.0.1:5432",
        expected_kb_id="net-001",
        expected_keyword="listening",
    ),
    TestCase(
        user_log="401 Unauthorized: jwt expired",
        expected_kb_id="auth-001",
        expected_keyword="token",
    ),
]


def run_eval(output_file: str = "eval_results.json"):
    retrieval_hits = 0
    keyword_hits = 0
    total = len(TEST_CASES)
    case_results = []

    print(f"Running eval on {total} test cases...\n")

    for i, case in enumerate(TEST_CASES, start=1):
        result = diagnose(case.user_log, k=3)
        top_ids = [c.id for c in result.similar_cases]
        retrieval_ok = case.expected_kb_id in top_ids
        keyword_ok = case.expected_keyword.lower() in result.diagnosis.root_cause.lower()

        retrieval_hits += int(retrieval_ok)
        keyword_hits += int(keyword_ok)

        status_retrieval = "PASS" if retrieval_ok else "FAIL"
        status_keyword = "PASS" if keyword_ok else "FAIL"

        print(f"[{i}/{total}] {case.user_log[:60]!r}")
        print(f"    retrieval: {status_retrieval} (top ids: {top_ids})")
        print(f"    keyword:   {status_keyword} (root_cause: {result.diagnosis.root_cause[:80]!r})")
        print(f"    confidence: {result.diagnosis.confidence:.2f}\n")

        case_results.append({
            "index": i,
            "user_log": case.user_log,
            "expected_kb_id": case.expected_kb_id,
            "expected_keyword": case.expected_keyword,
            "retrieval_pass": retrieval_ok,
            "retrieval_top_ids": top_ids,
            "keyword_pass": keyword_ok,
            "root_cause": result.diagnosis.root_cause,
            "confidence": result.diagnosis.confidence,
        })

    summary = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "total": total,
        "retrieval_accuracy": f"{retrieval_hits}/{total}",
        "keyword_match_rate": f"{keyword_hits}/{total}",
        "cases": case_results,
    }

    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("=" * 50)
    print(f"Retrieval accuracy: {retrieval_hits}/{total} ({retrieval_hits/total:.0%})")
    print(f"Keyword match rate: {keyword_hits}/{total} ({keyword_hits/total:.0%})")
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    run_eval()
