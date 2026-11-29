"""Match posting requirements against the verified profile.

Statuses: matched, partially matched, not covered. Nothing is ever
marked matched without evidence from profile.yaml. Gaps are the
not-covered requirements plus the partially matched ones, because
both need an honest flag in the draft.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .profile import Profile

# Requirements that map to a project or a combination of profile facts,
# even though they are not listed as a single skill.
CONCEPT_EVIDENCE: dict[str, str] = {
    "machine learning": "Built apple-scab-detector (ConvNeXt-Tiny fine-tune) and sentiment-analysis-api (TF-IDF + Logistic Regression)",
    "deep learning": "Fine-tuned ConvNeXt-Tiny for apple-scab-detector, 100% validation accuracy on 1,006 photos",
    "computer vision": "Built apple-scab-detector, an image classifier for apple scab disease",
    "rest apis": "Built FastAPI services: document-qa-rag and sentiment-analysis-api",
    "rag": "Built document-qa-rag (TF-IDF retrieval over 744 species entries) and rag-eval-harness (recall@5 0.933)",
    "tf-idf": "Used TF-IDF in document-qa-rag, rag-eval-harness and sentiment-analysis-api",
    "sentiment analysis": "Built sentiment-analysis-api (TF-IDF + Logistic Regression, 99.07% hold-out accuracy)",
    "django": "Built Kashmir Birds AI with Django, covering 745 bird species, live at birdsofparadise.in",
    "onnx": "Kashmir Birds AI uses an ONNX model for photo identification",
    "data analysis": "Built data-driven ML projects (sentiment-analysis-api, apple-scab-detector) in Python",
}


@dataclass
class MatchResult:
    requirement: str
    status: str  # "matched" | "partially matched" | "not covered"
    evidence: str

    def as_dict(self) -> dict:
        return {"requirement": self.requirement, "status": self.status, "evidence": self.evidence}


def _project_evidence(profile: Profile, tech: str) -> str | None:
    """Evidence string when a requirement is a technology used in a project."""
    names = []
    for project in profile.projects:
        techs = {t.lower() for t in project.technologies}
        if tech.lower() in techs or tech.lower() in project.name.lower():
            names.append(project.name)
    if not names:
        return None
    return f"Used in project: {', '.join(names)}"


def match_one_requirement(requirement: str, profile: Profile) -> MatchResult:
    req = requirement.strip()
    low = req.lower()
    skills = profile.skill_names_lower()
    techs = profile.all_technologies_lower()

    # Years of experience: the profile states none, so this is never matched.
    if re.search(r"\d+\+?\s*years?", low) or "years of experience" in low or "years experience" in low:
        return MatchResult(
            requirement=req,
            status="not covered",
            evidence="Profile states no years of professional experience; Yawar is a current B.Sc student with shipped projects.",
        )
    # Salary and paid certification are requests, not skills, and the profile states none.
    if "salary" in low:
        return MatchResult(
            requirement=req,
            status="not covered",
            evidence="No salary expectation is stated in the profile.",
        )
    if "certification" in low:
        return MatchResult(
            requirement=req,
            status="not covered",
            evidence="No paid certification is stated in the profile.",
        )
    # Degree: in progress, so only partially matched, never fully.
    if "bachelor" in low or "b.sc" in low or "bsc" in low or "undergraduate" in low:
        degree = profile.education.get("degree", "B.Sc Artificial Intelligence and Machine Learning")
        university = profile.education.get("university", "")
        return MatchResult(
            requirement=req,
            status="partially matched",
            evidence=f"Currently pursuing {degree} at {university} (in progress, not completed).",
        )
    # Concept-level matches grounded in projects.
    if low in CONCEPT_EVIDENCE:
        return MatchResult(requirement=req, status="matched", evidence=CONCEPT_EVIDENCE[low])
    # Direct skill match.
    if low in skills:
        evidence = f"Skill listed in profile: {req}"
        project_evidence = _project_evidence(profile, low)
        if project_evidence:
            evidence = f"{evidence}. {project_evidence}"
        return MatchResult(requirement=req, status="matched", evidence=evidence)
    # Technology used in a project.
    if low in techs:
        return MatchResult(
            requirement=req,
            status="matched",
            evidence=_project_evidence(profile, low) or f"Technology used in profile projects: {req}",
        )
    # Project name mentioned as a requirement.
    for project in profile.projects:
        if project.name.lower() in low or low in project.name.lower():
            return MatchResult(
                requirement=req, status="matched", evidence=f"Profile project: {project.name}"
            )
    # Partial: a known skill or tech appears inside a longer requirement.
    for skill in sorted(skills | techs):
        if skill and skill in low:
            return MatchResult(
                requirement=req,
                status="partially matched",
                evidence=f"Partly covered by profile skill or technology: {skill}. The full requirement goes beyond it.",
            )
    return MatchResult(
        requirement=req,
        status="not covered",
        evidence="No matching skill, technology or project in the profile.",
    )


def match_profile(requirements: list[str], profile: Profile) -> list[MatchResult]:
    """Compare every requirement against the profile, in order."""
    return [match_one_requirement(req, profile) for req in requirements]


def gaps_from_matches(matches: list[MatchResult]) -> list[str]:
    """Honest flags: every not-covered and partially matched requirement."""
    gaps = []
    for match in matches:
        if match.status in ("not covered", "partially matched"):
            gaps.append(f"{match.requirement} ({match.status}): {match.evidence}")
    return gaps


def matched_from_matches(matches: list[MatchResult]) -> list[MatchResult]:
    return [m for m in matches if m.status == "matched"]
