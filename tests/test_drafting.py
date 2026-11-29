from pathlib import Path

from job_application_agent.drafting import (
    check_draft_grounding,
    draft_note,
    word_count,
)
from job_application_agent.llm import MockLLM
from job_application_agent.matching import match_profile
from job_application_agent.posting import parse_posting_text
from job_application_agent.profile import load_profile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "data" / "profile.yaml")

CLOSE_POSTING = """AI Engineer at NovaTech

Requirements:
- Python
- FastAPI
- Docker
- SQL
- PyTorch
- Git
- Machine learning
"""


def _draft_for(text):
    posting = parse_posting_text(text)
    matches = match_profile(posting.requirements, PROFILE)
    return draft_note(posting, matches, PROFILE, llm=MockLLM()), posting, matches


def test_draft_word_count_in_range_close_match():
    result, _, _ = _draft_for(CLOSE_POSTING)
    assert 150 <= result["word_count"] <= 250
    assert 150 <= word_count(result["note"]) <= 250


def test_draft_word_count_in_range_no_matches():
    text = "Accountant at Sharma Finance\n\nRequirements:\n- Accounting\n- Excel\n- Tax\n"
    result, _, _ = _draft_for(text)
    assert 150 <= result["word_count"] <= 250
    assert "Kubernetes" not in result["note"]


def test_draft_cites_matched_facts_only():
    result, _, _ = _draft_for(CLOSE_POSTING)
    assert "Python" in result["note"]
    assert "Kashmir Birds AI" in result["note"] or "apple-scab" in result["note"]


def test_draft_gaps_flag_uncovered_requirements():
    text = "Backend Engineer at InfraWorks\n\nRequirements:\n- Go\n- Kubernetes\n- Docker\n"
    result, _, _ = _draft_for(text)
    assert any("Kubernetes" in gap for gap in result["gaps"])
    assert any("Go" in gap for gap in result["gaps"])
    assert "Kubernetes" not in result["note"]


def test_grounding_passes_for_mock_draft():
    result, _, _ = _draft_for(CLOSE_POSTING)
    verdict, issues = check_draft_grounding(result["note"], PROFILE)
    assert verdict == "pass"
    assert issues == []


def test_grounding_fails_on_invented_years_and_kubernetes():
    note = "I have 5 years of experience with Kubernetes and Go at Google."
    verdict, issues = check_draft_grounding(note, PROFILE)
    assert verdict == "fail"
    assert issues


def test_grounding_fails_on_forbidden_term_in_first_sentence():
    # Regression: the first sentence used to be skipped entirely, so
    # a forbidden term there passed grounding.
    note = (
        "I am a Kubernetes expert with Go experience applying for this role. "
        "I am a B.Sc student at IUST Pulwama."
    )
    verdict, issues = check_draft_grounding(note, PROFILE)
    assert verdict == "fail"
    assert any("kubernetes" in issue for issue in issues)
    assert any("'go'" in issue for issue in issues)


def test_grounding_passes_when_first_sentence_only_names_the_role():
    # Naming the role is not claiming the skill: the role title is
    # stripped before forbidden-term matching.
    note = (
        "I am applying for the Java Backend Developer role. "
        "I am a B.Sc student at IUST Pulwama."
    )
    verdict, issues = check_draft_grounding(
        note, PROFILE, role_title="Java Backend Developer"
    )
    assert verdict == "pass"
    assert issues == []


def test_grounding_still_fails_when_java_claimed_beyond_the_role_title():
    note = (
        "I am applying for the Java Backend Developer role. "
        "I have built many systems in Java."
    )
    verdict, issues = check_draft_grounding(
        note, PROFILE, role_title="Java Backend Developer"
    )
    assert verdict == "fail"
    assert any("java" in issue for issue in issues)


def test_grounding_number_report_has_no_trailing_period():
    note = "My model reached 97.5% accuracy in 2023."
    _, issues = check_draft_grounding(note, PROFILE)
    assert "Unverified number in draft: '2023'" in issues
    assert not any(issue.endswith("'2023.'") for issue in issues)


def test_grounding_fails_on_unverified_number():
    note = "My model reached 97.5% accuracy on my own dataset."
    verdict, issues = check_draft_grounding(note, PROFILE)
    assert verdict == "fail"


def test_grounding_passes_on_verified_numbers():
    note = "Kashmir Birds AI covers 745 species and apple-scab-detector reached 100% validation accuracy."
    verdict, _ = check_draft_grounding(note, PROFILE)
    assert verdict == "pass"


def test_draft_labels_mock_llm():
    result, _, _ = _draft_for(CLOSE_POSTING)
    assert "test double" in result["llm_used"]
