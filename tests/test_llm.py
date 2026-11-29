from pathlib import Path

import pytest

from job_application_agent.llm import MockLLM, build_llm


def test_mock_llm_is_labelled_a_test_double():
    llm = MockLLM()
    assert llm.is_mock is True
    assert "test double" in llm.label
    assert "not real AI" in llm.label


def test_mock_llm_builds_note_only_from_prompt_facts():
    prompt = (
        "Write a note.\nROLE: AI Engineer\nCOMPANY: NovaTech\nFACTS:\n"
        "- Python: Skill listed in profile: Python\n"
        "- FastAPI: Skill listed in profile: FastAPI\n"
    )
    note = MockLLM().generate(prompt)
    assert "NovaTech" in note
    assert "Python" in note
    assert "Kubernetes" not in note


def test_build_llm_mock():
    assert build_llm("mock").is_mock is True


def test_build_llm_gemini_without_key_raises(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_llm("gemini")


def test_build_llm_unknown_kind_raises():
    with pytest.raises(ValueError, match="Unknown LLM kind"):
        build_llm("mystery")
