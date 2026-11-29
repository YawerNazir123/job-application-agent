from pathlib import Path

from job_application_agent.graph import build_graph, run_agent
from job_application_agent.llm import MockLLM
from job_application_agent.profile import load_profile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = load_profile(ROOT / "data" / "profile.yaml")

POSTING = """AI Engineer at NovaTech

Requirements:
- Python
- FastAPI
- Docker
- Kubernetes
"""


def test_graph_is_a_real_state_graph():
    app = build_graph(PROFILE, llm=MockLLM())
    nodes = set(app.nodes.keys())
    assert {"fetch_posting", "extract_requirements", "match_profile", "draft_note", "grounding_check"} <= nodes


def test_graph_end_to_end_mock():
    result = run_agent(posting_text=POSTING, profile=PROFILE, llm=MockLLM())
    assert result["posting"]["title"] == "AI Engineer"
    assert "Python" in result["requirements"]
    assert "Kubernetes" in result["requirements"]
    assert result["grounding_verdict"] == "pass"
    assert 150 <= result["draft_word_count"] <= 250
    assert any("Kubernetes" in gap for gap in result["gaps"])
    assert result["error"] is None


def test_graph_grounding_redraft_path():
    result = run_agent(
        posting_text=POSTING, profile=PROFILE, llm=MockLLM(), force_bad_draft=True
    )
    # The first draft was deliberately bad, grounding failed, and the
    # graph re-drafted once with the safe template.
    assert result["redraft_count"] == 1
    assert result["grounding_verdict"] == "pass"
    assert "Kubernetes" not in result["draft"]
    assert "5 years" not in result["draft"]


def test_graph_fetch_failure_reports_error():
    result = run_agent(posting_url="http://127.0.0.1:1/jobs", profile=PROFILE, llm=MockLLM())
    assert result.get("error")
    assert result.get("draft", "") == ""


def test_graph_vague_posting_still_drafts():
    result = run_agent(
        posting_text="Developer needed\n\nJoin our small team and build features.",
        profile=PROFILE,
        llm=MockLLM(),
    )
    assert result["requirements"] == []
    assert result["grounding_verdict"] == "pass"
    assert 150 <= result["draft_word_count"] <= 250
