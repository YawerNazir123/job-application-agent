from pathlib import Path

import pytest

from job_application_agent.profile import load_profile

ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "data" / "profile.yaml"


def test_profile_loads():
    profile = load_profile(PROFILE_PATH)
    assert profile.name == "Yawar Nazir"
    assert "Python" in profile.skills
    assert len(profile.projects) == 5


def test_profile_education_is_in_progress():
    profile = load_profile(PROFILE_PATH)
    assert "Artificial Intelligence and Machine Learning" in profile.education["degree"]
    assert "Islamic University of Science and Technology" in profile.education["university"]
    assert profile.education["status"] == "in progress"


def test_profile_projects_have_verifiable_details():
    profile = load_profile(PROFILE_PATH)
    birds = profile.project_by_name("Kashmir Birds AI")
    assert birds is not None
    assert birds.details["species"] == 745
    scab = profile.project_by_name("apple-scab-detector")
    assert scab.details["validation_accuracy_percent"] == 100
    assert scab.details["photos"] == 1006
    sentiment = profile.project_by_name("sentiment-analysis-api")
    assert sentiment.details["holdout_accuracy_percent"] == 99.07


def test_profile_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_profile(ROOT / "data" / "no-such-profile.yaml")


def test_profile_missing_key_raises(tmp_path):
    bad = tmp_path / "profile.yaml"
    bad.write_text("name: Yawar Nazir\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(bad)


def test_profile_known_numbers_are_numeric_only():
    profile = load_profile(PROFILE_PATH)
    numbers = profile.known_numbers()
    assert "birdsofparadise.in" not in numbers
    assert {"745", "744", "1006", "100", "99.07", "0.933"} <= numbers


def test_profile_technologies_include_project_tech():
    profile = load_profile(PROFILE_PATH)
    techs = profile.all_technologies_lower()
    assert "django" in techs
    assert "onnx" in techs
    assert "pytorch" in techs
