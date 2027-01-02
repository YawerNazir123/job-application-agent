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


def test_grounding_fails_on_cplusplus_claim():
    # Regression: the old pattern r"\bc\+\+\b" never matched "C++"
    # followed by a space or a full stop, because "+" is not a word
    # character, so there is no word boundary after it and the claim
    # passed grounding.
    for note in (
        "I have built production systems in C++ and Python.",
        "My main language is C++.",
    ):
        verdict, issues = check_draft_grounding(note, PROFILE)
        assert verdict == "fail", note
        assert any("c++" in issue for issue in issues), note


def test_grounding_fails_on_spelling_variants_of_forbidden_terms():
    # The same invented claim must fail however it is spelled: joined,
    # spaced or dotted forms of a forbidden skill or degree.
    notes = [
        "I build APIs with NodeJS.",
        "I build services with SpringBoot.",
        "I train models with Tensor Flow.",
        "I build front ends with ReactJS and VueJS.",
        "I hold a B Tech degree.",
        "I hold an M Sc degree.",
        "I hold a Ph D.",
        "I hold an M.B.A.",
        "I hold a master degree in computer science.",
    ]
    for note in notes:
        verdict, issues = check_draft_grounding(note, PROFILE)
        assert verdict == "fail", note
        assert issues, note


def test_grounding_still_passes_on_profile_terms_near_the_patterns():
    # Tightening the variants must not flag real profile facts:
    # JavaScript is not Java, and the in-progress B.Sc is not an M.Sc.
    note = (
        "I am a B.Sc Artificial Intelligence and Machine Learning student "
        "at IUST Pulwama, and I build with Python and JavaScript."
    )
    verdict, issues = check_draft_grounding(note, PROFILE)
    assert verdict == "pass"
    assert issues == []


def test_grounding_fails_on_hyphenated_forbidden_terms():
    # Regression: hyphenated spellings used to pass grounding,
    # because the patterns only allowed a space or nothing between
    # the parts of a forbidden skill or degree.
    notes = [
        "I build services with Spring-Boot.",
        "I train models with Tensor-Flow.",
        "I build APIs with Node-JS.",
        "I hold a B-Tech degree.",
        "I hold an M-Sc degree.",
        "I hold an M-B-A.",
        "I hold a master-degree.",
        "I build services with Spring_Boot.",
    ]
    for note in notes:
        verdict, issues = check_draft_grounding(note, PROFILE)
        assert verdict == "fail", note
        assert issues, note


def test_grounding_fails_on_dotted_degrees_and_curly_apostrophe():
    # Regression: a dot after every letter ("P.H.D.") and a curly
    # apostrophe in the master's degree phrase used to pass.
    notes = [
        "I hold a P.H.D.",
        "I hold an M.S.C.",
        "I hold a master’s degree.",
        "I hold a master’s-degree.",
    ]
    for note in notes:
        verdict, issues = check_draft_grounding(note, PROFILE)
        assert verdict == "fail", note
        assert issues, note


def test_grounding_still_passes_on_hyphenated_profile_terms():
    # Normalising hyphens must not flag real profile facts, and a
    # hyphenated role title is still stripped before matching:
    # JavaScript is not Java, and the in-progress B.Sc is not an
    # M.Sc.
    note = (
        "I am a B.Sc student at IUST Pulwama working on "
        "apple-scab-detector, a hands-on project built with Python "
        "and JavaScript, and I am looking for a full-time role."
    )
    verdict, issues = check_draft_grounding(note, PROFILE)
    assert verdict == "pass"
    assert issues == []
    role_note = (
        "I am applying for the Spring-Boot Developer role. "
        "I am a B.Sc student at IUST Pulwama."
    )
    verdict, issues = check_draft_grounding(
        role_note, PROFILE, role_title="Spring-Boot Developer"
    )
    assert verdict == "pass"
    assert issues == []


def test_draft_labels_mock_llm():
    result, _, _ = _draft_for(CLOSE_POSTING)
    assert "test double" in result["llm_used"]
