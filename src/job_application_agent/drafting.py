"""Draft the application note and check it for invented claims.

The note is 150-250 words, cites only matched, profile-grounded
facts, and is always paired with a separate gaps section that flags
every requirement the profile does not cover.
"""

from __future__ import annotations

import re

from .llm import MockLLM
from .matching import MatchResult, gaps_from_matches, matched_from_matches
from .posting import Posting
from .profile import Profile

MIN_WORDS = 150
MAX_WORDS = 250

FILLER_SENTENCES = [
    "I learn by building, and each project started from a real problem and ended as a working system I could demo.",
    "I am looking for a role where I can keep building working AI systems and learn from experienced engineers.",
    "I enjoy turning an idea into a running demo, then improving it based on what the results show.",
]

# Claims that are never in the profile. If any appears in a draft, the
# draft fails grounding. Word boundaries keep JavaScript safe from the
# Java pattern, and "go" only matches the standalone word. Common
# spelling variants are covered too, so a claim cannot slip through by
# writing "NodeJS" instead of "Node.js", "B Tech" instead of "B.Tech",
# or "Tensor Flow" instead of "TensorFlow". Hyphenated and
# typographic variants are normalised before matching in
# check_draft_grounding, so "Spring-Boot", "B-Tech" and a curly
# apostrophe in the master's degree phrase cannot slip through
# either, and dotted degree abbreviations allow a dot after each
# letter ("P.H.D."). The C++ pattern has no trailing word boundary
# on purpose: "+" is not a word character, so r"\bc\+\+\b" never
# matches "C++" followed by a space or full stop.
FORBIDDEN_PATTERNS = [
    r"kubernetes",
    r"\bk8s\b",
    r"golang",
    r"\bgo\b",
    r"\bjava\b",
    r"\bspring\s?boot",
    r"\breact(?:\.?js)?\b",
    r"angular",
    r"\bvue(?:\.?js)?\b",
    r"\baws\b",
    r"azure",
    r"\bgcp\b",
    r"\brust\b",
    r"\btensor\s?flow",
    r"keras",
    r"\bc\+\+",
    r"scala",
    r"kotlin",
    r"typescript",
    r"\bnode\.?\s?js\b",
    r"flutter",
    r"\bb\.?\s?tech\b",
    r"\bm\.?\s?s\.?\s?c\.?\b",
    r"\bp\.?\s?h\.?\s?d\.?\b",
    r"\bm\.?\s?b\.?\s?a\.?\b",
    r"graduated",
    r"master(?:'s|s)?\s+degree",
    r"years of experience",
    r"\d+\+?\s*years",
    r"worked at",
    r"interned at",
    r"previously at",
    r"former .* engineer at",
]


def word_count(text: str) -> int:
    return len(text.split())


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _fit_word_count(text: str) -> str:
    """Pad with grounded filler or trim middle sentences to 150-250 words."""
    sentences = _split_sentences(text)
    filler_idx = 0
    while word_count(" ".join(sentences)) < MIN_WORDS and filler_idx < len(FILLER_SENTENCES):
        # Insert filler before the closing sentence.
        sentences.insert(len(sentences) - 1, FILLER_SENTENCES[filler_idx])
        filler_idx += 1
    while word_count(" ".join(sentences)) > MAX_WORDS and len(sentences) > 3:
        # Remove a middle sentence, keeping the opening and closing.
        del sentences[len(sentences) // 2]
    return " ".join(sentences)


def build_prompt(posting: Posting, matches: list[MatchResult]) -> str:
    matched = matched_from_matches(matches)
    lines = [
        "Write a 150-250 word application note for the job below.",
        "Use only the facts listed under FACTS. Do not invent skills,",
        "employers, degrees, years of experience, or numbers.",
        "Do not claim any requirement that is not in the facts.",
        f"ROLE: {posting.title}",
        f"COMPANY: {posting.company}",
        "FACTS:",
    ]
    if matched:
        for match in matched:
            lines.append(f"- {match.requirement}: {match.evidence}")
    else:
        lines.append("- No direct skill match in the profile. Be honest about that.")
        lines.append(
            "- Yawar Nazir is a B.Sc Artificial Intelligence and Machine Learning student "
            "at Islamic University of Science and Technology, Pulwama."
        )
    return "\n".join(lines)


def _normalise_for_grounding(text: str) -> str:
    """Lowercase and fold typographic variants for forbidden matching.

    Curly apostrophes become straight ones and hyphen, dash or
    underscore separators become spaces, so a curly apostrophe in
    the master's degree phrase and "Spring-Boot" match the same
    patterns as their plain spellings. Real hyphenated profile
    terms such as "apple-scab-detector" and "hands-on" contain no
    forbidden term either way, so they still pass.
    """
    folded = text.lower().translate(
        {0x2018: "'", 0x2019: "'", 0x02BC: "'", 0x2032: "'"}
    )
    folded = re.sub(r"[-_\u2010-\u2015]", " ", folded)
    return re.sub(r"\s+", " ", folded)


def check_draft_grounding(
    note: str, profile: Profile, role_title: str | None = None
) -> tuple[str, list[str]]:
    """Check a draft for invented claims. Returns (verdict, issues).

    Verdict is 'pass' or 'fail'. A claim fails when it uses a forbidden
    term (a skill, degree or employer never in the profile) or a number
    that is not one of the profile's verified numbers.

    Every sentence is scanned, including the first. Naming the role
    being applied for is not a claim to possess that skill, so the
    role title itself is removed from the checked text before
    forbidden-term matching (for example "Java Backend Developer"
    must not trip the Java pattern). Number checks still cover the
    whole note, unmodified.
    """
    issues: list[str] = []
    checked = _normalise_for_grounding(note)
    if role_title:
        role = _normalise_for_grounding(role_title).strip()
        if role and role != "not stated":
            checked = checked.replace(role, " ")
    for pattern in FORBIDDEN_PATTERNS:
        match = re.search(pattern, checked)
        if match:
            issues.append(f"Forbidden claim in draft: '{match.group(0)}'")
    allowed_numbers = {n.replace(",", "") for n in profile.known_numbers()}
    # "recall@5" is a metric name, not a standalone number claim.
    numbers_text = re.sub(r"recall@\d+", "recall", note)
    # A number must end in a digit, so a trailing period or comma is
    # not reported as part of the number ("2023." reports as "2023").
    for found in re.findall(r"\d(?:[\d,]*\d)?(?:\.\d+)?", numbers_text):
        if found.replace(",", "") not in allowed_numbers:
            issues.append(f"Unverified number in draft: '{found}'")
    return ("pass", issues) if not issues else ("fail", issues)


def draft_note(
    posting: Posting,
    matches: list[MatchResult],
    profile: Profile,
    llm=None,
    safe: bool = False,
    force_bad: bool = False,
) -> dict:
    """Draft the note. Returns note, gaps, llm_used and word count."""
    gaps = gaps_from_matches(matches)
    if force_bad:
        note = (
            f"Dear {posting.company} hiring team, I am applying for the {posting.title} role. "
            "I have 5 years of experience with Kubernetes and Go at Google, and I graduated "
            "with a B.Tech in 2023. I would welcome the chance to discuss this role. "
            "Thank you for your time and consideration. Yawar Nazir"
        )
        return {
            "note": note,
            "gaps": gaps,
            "llm_used": "mock (test double - not real AI output) [forced bad draft for testing]",
            "word_count": word_count(note),
        }
    active_llm = MockLLM() if safe else (llm or MockLLM())
    label = getattr(active_llm, "label", "mock (test double - not real AI output)")
    prompt = build_prompt(posting, matches)
    try:
        raw = active_llm.generate(prompt)
    except Exception as exc:  # Gemini failure must not invent a note silently.
        raw = MockLLM().generate(prompt)
        label = f"{label} (failed with {exc}, template fallback used)"
    note = _fit_word_count(raw.strip())
    return {
        "note": note,
        "gaps": gaps,
        "llm_used": label,
        "word_count": word_count(note),
    }
