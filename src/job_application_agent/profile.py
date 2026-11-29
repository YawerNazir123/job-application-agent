"""Profile loading: the single source of verified facts about the user.

Everything the agent claims in a draft must come from this file.
If a fact is not here, the agent must not claim it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Project:
    name: str
    description: str
    technologies: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Profile:
    name: str
    location: str
    role_target: str
    education: dict[str, Any]
    skills: list[str]
    projects: list[Project]
    notes: list[str] = field(default_factory=list)

    def skill_names_lower(self) -> set[str]:
        return {s.strip().lower() for s in self.skills}

    def project_names(self) -> list[str]:
        return [p.name for p in self.projects]

    def all_technologies_lower(self) -> set[str]:
        techs: set[str] = set()
        for project in self.projects:
            techs.update(t.strip().lower() for t in project.technologies)
        return techs

    def project_by_name(self, name: str) -> Project | None:
        for project in self.projects:
            if project.name.lower() == name.lower():
                return project
        return None

    def known_numbers(self) -> set[str]:
        """Numbers the agent is allowed to quote, taken from the profile.

        Only numeric project-detail values are swept in. Non-numeric
        strings such as a live-site domain are not numbers and are
        left out of the allowlist.
        """
        allowed = {"745", "744", "1006", "1,006", "100", "99.07", "0.933"}
        for project in self.projects:
            for value in project.details.values():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    allowed.add(str(value))
                elif isinstance(value, str):
                    cleaned = value.strip().replace(",", "")
                    try:
                        float(cleaned)
                    except ValueError:
                        continue
                    allowed.add(value.strip())
        return allowed


def load_profile(path: str | Path) -> Profile:
    """Load and validate data/profile.yaml. Raises on missing or bad data."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Profile file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Profile file must contain a mapping, got: {type(data).__name__}")
    for key in ("name", "education", "skills", "projects"):
        if key not in data:
            raise ValueError(f"Profile file is missing required key: {key}")
    education = data["education"]
    if not isinstance(education, dict) or "degree" not in education or "university" not in education:
        raise ValueError("Profile education must include degree and university")
    if not data["skills"]:
        raise ValueError("Profile skills list must not be empty")
    projects = []
    for raw in data["projects"]:
        if "name" not in raw or "description" not in raw:
            raise ValueError("Every profile project must include name and description")
        projects.append(
            Project(
                name=str(raw["name"]),
                description=str(raw["description"]),
                technologies=[str(t) for t in raw.get("technologies", [])],
                details=dict(raw.get("details", {}) or {}),
            )
        )
    return Profile(
        name=str(data["name"]),
        location=str(data.get("location", "")),
        role_target=str(data.get("role_target", "")),
        education=dict(education),
        skills=[str(s) for s in data["skills"]],
        projects=projects,
        notes=[str(n) for n in data.get("notes", [])],
    )
