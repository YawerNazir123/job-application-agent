from unittest.mock import Mock, patch

import pytest
import requests

from job_application_agent.posting import (
    PostingFetchError,
    extract_requirements,
    fetch_posting,
    parse_posting_text,
)

POSTING = """AI Engineer at NovaTech

Requirements:
- Strong Python skills
- FastAPI services
- Docker
- SQL
"""


def test_parse_title_and_company():
    posting = parse_posting_text(POSTING)
    assert posting.title == "AI Engineer"
    assert posting.company == "NovaTech"


def test_parse_title_and_company_labels():
    text = "Job Title: ML Engineer\nCompany: DataCorp\n\nRequirements:\n- Python\n"
    posting = parse_posting_text(text)
    assert posting.title == "ML Engineer"
    assert posting.company == "DataCorp"


def test_extract_requirements_from_text():
    reqs = extract_requirements(POSTING)
    assert "Python" in reqs
    assert "FastAPI" in reqs
    assert "Docker" in reqs
    assert "SQL" in reqs


def test_extract_no_requirements_for_vague_posting():
    reqs = extract_requirements("We are hiring a developer to join our team.")
    assert reqs == []


def test_extract_years_and_kubernetes():
    reqs = extract_requirements("Need 5+ years of experience and Kubernetes in production.")
    assert "5+ years experience" in reqs
    assert "Kubernetes" in reqs


def test_parse_empty_text_raises():
    with pytest.raises(ValueError):
        parse_posting_text("   ")


def test_fetch_posting_from_text():
    posting = fetch_posting(text=POSTING)
    assert posting.source == "text"
    assert "Python" in posting.requirements


def test_fetch_posting_from_url_mocked():
    response = Mock()
    response.status_code = 200
    response.headers = {"Content-Type": "text/html"}
    response.text = "<html><body><h1>AI Engineer at WebCo</h1><p>Python and Docker</p></body></html>"
    with patch("job_application_agent.posting.requests.get", return_value=response):
        posting = fetch_posting(url="https://example.com/jobs/1")
    assert posting.source == "url"
    assert posting.title == "AI Engineer"
    assert "Python" in posting.requirements


def test_fetch_posting_http_error_is_honest():
    response = Mock()
    response.status_code = 404
    response.headers = {}
    response.text = "Not found"
    with patch("job_application_agent.posting.requests.get", return_value=response):
        with pytest.raises(PostingFetchError, match="HTTP 404"):
            fetch_posting(url="https://example.com/jobs/missing")


def test_fetch_posting_connection_error_is_honest():
    with patch(
        "job_application_agent.posting.requests.get",
        side_effect=requests.ConnectionError("connection refused"),
    ):
        with pytest.raises(PostingFetchError, match="Could not fetch"):
            fetch_posting(url="https://example.com/jobs/1")


def test_fetch_posting_needs_url_or_text():
    with pytest.raises(ValueError):
        fetch_posting()
