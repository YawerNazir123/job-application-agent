from pathlib import Path

from job_application_agent.matching import (
    gaps_from_matches,
    match_one_requirement,
    match_profile,
)
from job_application_agent.profile import load_profile

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "data" / "profile.yaml")


def test_python_is_matched_with_evidence():
    result = match_one_requirement("Python", PROFILE)
    assert result.status == "matched"
    assert "Python" in result.evidence


def test_fastapi_is_matched():
    assert match_one_requirement("FastAPI", PROFILE).status == "matched"


def test_django_matched_via_project():
    result = match_one_requirement("Django", PROFILE)
    assert result.status == "matched"
    assert "Kashmir Birds AI" in result.evidence


def test_rag_matched_via_projects():
    result = match_one_requirement("RAG", PROFILE)
    assert result.status == "matched"
    assert "document-qa-rag" in result.evidence


def test_kubernetes_not_covered():
    result = match_one_requirement("Kubernetes", PROFILE)
    assert result.status == "not covered"


def test_go_not_covered():
    assert match_one_requirement("Go", PROFILE).status == "not covered"


def test_five_years_not_covered_and_never_fabricated():
    result = match_one_requirement("5+ years experience", PROFILE)
    assert result.status == "not covered"
    assert "no years" in result.evidence.lower()


def test_bachelors_is_only_partial():
    result = match_one_requirement("Bachelor's degree", PROFILE)
    assert result.status == "partially matched"
    assert "in progress" in result.evidence


def test_salary_and_certification_not_covered():
    assert match_one_requirement("Expected salary", PROFILE).status == "not covered"
    assert match_one_requirement("Paid certification exam", PROFILE).status == "not covered"


def test_match_profile_preserves_order_and_gaps():
    matches = match_profile(["Python", "Kubernetes", "Go"], PROFILE)
    assert [m.status for m in matches] == ["matched", "not covered", "not covered"]
    gaps = gaps_from_matches(matches)
    assert len(gaps) == 2
    assert any("Kubernetes" in gap for gap in gaps)
