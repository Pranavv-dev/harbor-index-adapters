"""Reward rules in the verifier (task-template/tests/grade.py), no judge calls."""

from __future__ import annotations

import importlib.util
import sys

from workspacebench import adapter as ad


def _grade():
    spec = importlib.util.spec_from_file_location("wsb_grade", ad.TEMPLATE_DIR / "tests" / "grade.py")
    mod = importlib.util.module_from_spec(spec)
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ inside the task template
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = before
    return mod


def _result(verdicts):
    return {"rubrics": [{"index": i, "passed": p, "evidence": "ok"} for i, p in verdicts],
            "summary": {"total": len(verdicts), "passed": sum(p for _, p in verdicts)}}


def test_reward_counts_one_verdict_per_rubric():
    assert _grade().count_passed(_result([(0, True), (1, False), (2, True)]), 3) == (2, None)


def test_a_skipped_rubric_is_a_judge_failure_not_a_pass():
    # en-202's counted oracle trial: 25 rubrics, the judge returned 24 verdicts (no index 1),
    # all passed; upstream scored 24/24 = 1.0.
    verdicts = [(i, True) for i in range(25) if i != 1]
    passed, error = _grade().count_passed(_result(verdicts), 25)
    assert error and "not one each" in error


def test_a_repeated_rubric_is_a_judge_failure():
    passed, error = _grade().count_passed(_result([(0, True), (0, True), (2, False)]), 3)
    assert error


def test_every_attempt_failed_is_a_judge_failure():
    result = {"rubrics": [{"index": i, "passed": False, "evidence": "ClaudeCode judge failed: timeout"} for i in range(3)]}
    passed, error = _grade().count_passed(result, 3)
    assert error and "every attempt" in error
