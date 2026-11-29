"""Job posting input: pasted text or a fetched URL.

fetch_posting never fakes a fetch. A failed HTTP request raises
PostingFetchError with the real cause, and the CLI exits non-zero.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

import requests

# Each entry is (canonical requirement name, list of regexes, case-insensitive).
# Order matters: more specific patterns come before generic ones.
REQUIREMENT_PATTERNS: list[tuple[str, list[str]]] = [
    ("5+ years experience", [r"5\s*\+\s*years?", r"five\s*\+\s*years?", r"minimum of 5 years", r"at least 5 years"]),
    ("3+ years experience", [r"3\s*\+\s*years?", r"three\s*\+\s*years?", r"minimum of 3 years", r"at least 3 years"]),
    ("2+ years experience", [r"2\s*\+\s*years?", r"two\s*\+\s*years?", r"minimum of 2 years", r"at least 2 years"]),
    ("Paid certification exam", [r"paid certification", r"certification exam", r"\$\s*\d+[^.\n]{0,40}certif", r"certification[^.\n]{0,40}\$\s*\d+"]),
    ("Expected salary", [r"expected salary", r"salary expectation", r"salary requirement", r"current salary", r"share your salary"]),
    ("Bachelor's degree", [r"bachelor'?s degree", r"\bb\.sc\b", r"\bbsc\b", r"undergraduate degree", r"bachelor'?s\b"]),
    ("Machine learning", [r"machine learning", r"machine-learning"]),
    ("Deep learning", [r"deep learning", r"deep-learning", r"convnext", r"neural network"]),
    ("Computer vision", [r"computer vision"]),
    ("FastAPI", [r"fastapi", r"fast api"]),
    ("REST APIs", [r"rest apis?", r"restful apis?", r"restful services"]),
    ("PyTorch", [r"pytorch", r"\btorch\b"]),
    ("MongoDB", [r"mongodb", r"\bmongo\b"]),
    ("JavaScript", [r"javascript"]),
    ("Python", [r"python"]),
    ("Docker", [r"docker"]),
    ("Kubernetes", [r"kubernetes", r"\bk8s\b"]),
    ("Django", [r"django"]),
    ("ONNX", [r"onnx"]),
    ("RAG", [r"\brag\b", r"retrieval-augmented generation", r"retrieval augmented generation"]),
    ("LLM", [r"\bllm\b", r"large language models?", r"generative ai", r"\bgenai\b"]),
    ("TF-IDF", [r"tf-idf", r"\btfidf\b"]),
    ("Sentiment analysis", [r"sentiment analysis"]),
    ("SQL", [r"\bsql\b", r"postgres", r"\bmysql\b", r"relational databases?"]),
    ("Git", [r"\bgit\b", r"github"]),
    ("HTML", [r"\bhtml\b"]),
    ("CSS", [r"\bcss\b"]),
    ("Go", [r"\bgo\b", r"\bgolang\b"]),
    ("Java", [r"\bjava\b"]),
    ("Spring", [r"spring boot", r"\bspring\b"]),
    ("React", [r"\breact\b"]),
    ("AWS", [r"\baws\b", r"amazon web services"]),
    ("Accounting", [r"accounting", r"\baccountant\b"]),
    ("Financial reporting", [r"financial reporting", r"financial statements"]),
    ("Tax", [r"\btax\b", r"taxation"]),
    ("Excel", [r"\bexcel\b", r"spreadsheet"]),
    ("Manual testing", [r"manual testing", r"qa testing", r"quality assurance"]),
    ("Communication", [r"communication skills?", r"strong communication"]),
    ("Data analysis", [r"data analysis", r"\bpandas\b", r"\bnumpy\b"]),
]


class PostingFetchError(Exception):
    """Raised when a posting URL cannot be fetched. The cause is real."""


@dataclass
class Posting:
    raw_text: str
    title: str = "Not stated"
    company: str = "Not stated"
    requirements: list[str] = field(default_factory=list)
    source: str = "text"
    url: str | None = None


def _clean_requirement_line(line: str) -> str:
    line = re.sub(r"^[\-\*\u2022\u25cf\d\.\)\s]+", "", line).strip()
    line = line.rstrip(".;")
    return line


def extract_requirements(text: str) -> list[str]:
    """Extract canonical requirements from posting text.

    Rule: a canonical requirement is returned when one of its regexes
    matches the text (case-insensitive). In addition, a bullet line
    that mentions experience or knowledge but matches no pattern is
    kept verbatim as a requirement, so genuinely new requirements are
    not silently dropped. Duplicates are removed, order is kept.
    """
    found: list[str] = []
    lowered = text
    for canonical, patterns in REQUIREMENT_PATTERNS:
        for pattern in patterns:
            if re.search(pattern, lowered, flags=re.IGNORECASE):
                if canonical not in found:
                    found.append(canonical)
                break
    covered = {c.lower() for c in found}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith(("-", "*", "\u2022")):
            continue
        cleaned = _clean_requirement_line(line)
        if len(cleaned) < 12 or len(cleaned) > 140:
            continue
        low = cleaned.lower()
        if not any(word in low for word in ("experience", "knowledge", "familiar", "required", "must", "proficiency", "hands-on", "expertise")):
            continue
        if any(c in low for c in covered):
            continue
        # Skip lines that already triggered a requirement pattern, even
        # when the canonical name itself is not a substring of the line
        # (for example a "$50 certification exam" bullet).
        if any(
            re.search(pattern, cleaned, flags=re.IGNORECASE)
            for _, patterns in REQUIREMENT_PATTERNS
            for pattern in patterns
        ):
            continue
        if re.search(r"\b(python|fastapi|docker|sql|git|java|react|aws|kubernetes|go)\b", low):
            continue
        if cleaned not in found:
            found.append(cleaned)
    return found


def parse_posting_text(text: str, source: str = "text", url: str | None = None) -> Posting:
    """Parse title, company and requirements from raw posting text."""
    if not text or not text.strip():
        raise ValueError("Posting text is empty")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = "Not stated"
    company = "Not stated"
    for line in lines:
        low = line.lower()
        if low.startswith("job title:") or low.startswith("title:"):
            title = line.split(":", 1)[1].strip()
        elif low.startswith("company:"):
            company = line.split(":", 1)[1].strip()
    if title == "Not stated" and lines:
        first = lines[0]
        match = re.match(r"(.+?)\s+at\s+(.+)$", first, flags=re.IGNORECASE)
        if match:
            title, company = match.group(1).strip(), match.group(2).strip()
        else:
            title = first[:80]
    return Posting(
        raw_text=text,
        title=title,
        company=company,
        requirements=extract_requirements(text),
        source=source,
        url=url,
    )


def _html_to_text(html_text: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", "\n", text)
    text = html.unescape(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def fetch_posting(url: str | None = None, text: str | None = None, timeout: int = 10) -> Posting:
    """Return a Posting from a URL or from pasted text.

    URL fetch failures raise PostingFetchError and are never replaced
    with invented content.
    """
    if url:
        try:
            response = requests.get(url, timeout=timeout, headers={"User-Agent": "job-application-agent/0.1"})
        except requests.RequestException as exc:
            raise PostingFetchError(f"Could not fetch posting from {url}: {exc}") from exc
        if response.status_code != 200:
            raise PostingFetchError(
                f"Could not fetch posting from {url}: HTTP {response.status_code}"
            )
        content_type = response.headers.get("Content-Type", "")
        body = response.text
        if "html" in content_type.lower() or "<html" in body[:500].lower():
            body = _html_to_text(body)
        if not body.strip():
            raise PostingFetchError(f"Fetched posting from {url} but the page had no readable text")
        return parse_posting_text(body, source="url", url=url)
    if text is not None:
        return parse_posting_text(text, source="text")
    raise ValueError("fetch_posting needs either a url or text")
