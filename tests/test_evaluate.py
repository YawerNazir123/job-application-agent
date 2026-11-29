from pathlib import Path

from job_application_agent.evaluate import (
    evaluate_case,
    fraction_mentioned,
    normalize,
    precision_recall_f1,
    requirements_match,
    run_evaluation,
)

ROOT = Path(__file__).resolve().parents[1]


def test_normalize():
    assert normalize("  FastAPI! ") == "fastapi"


def test_requirements_match_substring_rule():
    assert requirements_match("Python", "python")
    assert requirements_match("5+ years experience", "5+ years of experience")
    assert not requirements_match("Python", "Kubernetes")


def test_precision_recall_f1_perfect():
    assert precision_recall_f1(["Python", "Docker"], ["Python", "Docker"]) == (1.0, 1.0, 1.0)


def test_precision_recall_f1_partial():
    precision, recall, f1 = precision_recall_f1(["Python", "Kubernetes"], ["Python", "Docker"])
    assert precision == 0.5
    assert recall == 0.5
    assert f1 == 0.5


def test_precision_recall_f1_both_empty():
    assert precision_recall_f1([], []) == (1.0, 1.0, 1.0)


def test_fraction_mentioned():
    assert fraction_mentioned(["Python", "Docker"], "I use Python every day.") == 0.5
    assert fraction_mentioned([], "anything") == 1.0


def test_evaluate_case_runs_with_mock():
    import json

    cases = json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))
    case = next(c for c in cases if c["id"] == "close-match-ai-engineer")
    from job_application_agent.profile import load_profile

    row = evaluate_case(case, load_profile(ROOT / "data" / "profile.yaml"))
    assert row["grounding_pass"] is True
    assert row["word_count_ok"] is True
    assert row["f1"] > 0.7


def test_run_evaluation_writes_reports(tmp_path):
    report = run_evaluation(
        ROOT / "data" / "eval_cases.json",
        ROOT / "data" / "profile.yaml",
        tmp_path,
    )
    assert report["cases"] == 20
    assert 0.0 <= report["grounding"] <= 1.0
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.md").exists()
    assert "MockLLM" in (tmp_path / "report.md").read_text(encoding="utf-8")
