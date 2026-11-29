"""LangGraph StateGraph for the job application agent.

Flow: fetch_posting -> extract_requirements -> match_profile ->
draft_note -> grounding_check, with a conditional edge from
grounding_check that re-drafts once (safe template) if grounding
fails, and otherwise finalises. State carries the posting,
requirements, matches, gaps, draft and grounding verdict.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .drafting import check_draft_grounding, draft_note
from .llm import LLMClient, MockLLM
from .matching import MatchResult, match_profile
from .posting import Posting, PostingFetchError, fetch_posting, parse_posting_text
from .profile import Profile, load_profile

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[2] / "data" / "profile.yaml"


class AgentState(TypedDict, total=False):
    posting_text: str
    posting_url: str | None
    posting: dict
    requirements: list[str]
    matches: list[dict]
    gaps: list[str]
    draft: str
    draft_word_count: int
    llm_used: str
    grounding_verdict: str
    grounding_issues: list[str]
    redraft_count: int
    force_bad_draft: bool
    error: str | None


def _posting_from_state(state: AgentState) -> Posting:
    data = state["posting"]
    return Posting(
        raw_text=data["raw_text"],
        title=data.get("title", "Not stated"),
        company=data.get("company", "Not stated"),
        requirements=list(data.get("requirements", [])),
        source=data.get("source", "text"),
        url=data.get("url"),
    )


def _matches_from_state(state: AgentState) -> list[MatchResult]:
    return [
        MatchResult(
            requirement=m["requirement"], status=m["status"], evidence=m["evidence"]
        )
        for m in state.get("matches", [])
    ]


def build_graph(profile: Profile, llm: LLMClient | None = None):
    """Build the StateGraph. Nodes close over the profile and LLM."""
    active_llm = llm or MockLLM()
    graph = StateGraph(AgentState)

    def fetch_posting_node(state: AgentState) -> dict:
        try:
            if state.get("posting_url"):
                posting = fetch_posting(url=state["posting_url"])
            else:
                posting = parse_posting_text(state.get("posting_text", ""))
        except (PostingFetchError, ValueError) as exc:
            return {"error": str(exc)}
        return {
            "posting": {
                "raw_text": posting.raw_text,
                "title": posting.title,
                "company": posting.company,
                "requirements": posting.requirements,
                "source": posting.source,
                "url": posting.url,
            },
            "error": None,
        }

    def extract_requirements_node(state: AgentState) -> dict:
        return {"requirements": list(state["posting"].get("requirements", []))}

    def match_profile_node(state: AgentState) -> dict:
        matches = match_profile(state.get("requirements", []), profile)
        return {"matches": [m.as_dict() for m in matches]}

    def draft_note_node(state: AgentState) -> dict:
        posting = _posting_from_state(state)
        matches = _matches_from_state(state)
        redrafts = int(state.get("redraft_count", 0))
        # A re-draft after a grounding failure always uses the safe template.
        safe = redrafts > 0
        result = draft_note(
            posting,
            matches,
            profile,
            llm=active_llm,
            safe=safe,
            force_bad=bool(state.get("force_bad_draft", False)) and redrafts == 0,
        )
        return {
            "draft": result["note"],
            "draft_word_count": result["word_count"],
            "llm_used": result["llm_used"],
            "gaps": result["gaps"],
            "redraft_count": redrafts,
        }

    def grounding_check_node(state: AgentState) -> dict:
        role_title = state.get("posting", {}).get("title")
        verdict, issues = check_draft_grounding(
            state.get("draft", ""), profile, role_title=role_title
        )
        return {"grounding_verdict": verdict, "grounding_issues": issues}

    def route_after_fetch(state: AgentState) -> str:
        return END if state.get("error") else "extract_requirements"

    def route_after_grounding(state: AgentState) -> str:
        if state.get("error"):
            return END
        if state.get("grounding_verdict") == "fail" and int(state.get("redraft_count", 0)) < 1:
            return "draft_note"
        return END

    def bump_redraft_count(state: AgentState) -> dict:
        return {"redraft_count": int(state.get("redraft_count", 0)) + 1}

    # The conditional edge needs a node on the re-draft branch that
    # increments the counter before draft_note runs again.
    graph.add_node("fetch_posting", fetch_posting_node)
    graph.add_node("extract_requirements", extract_requirements_node)
    graph.add_node("match_profile", match_profile_node)
    graph.add_node("draft_note", draft_note_node)
    graph.add_node("grounding_check", grounding_check_node)
    graph.add_node("bump_redraft", bump_redraft_count)

    graph.set_entry_point("fetch_posting")
    graph.add_conditional_edges(
        "fetch_posting",
        route_after_fetch,
        {"extract_requirements": "extract_requirements", END: END},
    )
    graph.add_edge("extract_requirements", "match_profile")
    graph.add_edge("match_profile", "draft_note")
    graph.add_edge("draft_note", "grounding_check")
    graph.add_conditional_edges(
        "grounding_check",
        route_after_grounding,
        {"draft_note": "bump_redraft", END: END},
    )
    graph.add_edge("bump_redraft", "draft_note")
    return graph.compile()


def run_agent(
    posting_text: str | None = None,
    posting_url: str | None = None,
    profile: Profile | None = None,
    llm: LLMClient | None = None,
    profile_path: str | Path | None = None,
    force_bad_draft: bool = False,
) -> dict:
    """Run the agent end to end and return the final state as a dict."""
    loaded_profile = profile or load_profile(profile_path or DEFAULT_PROFILE_PATH)
    app = build_graph(loaded_profile, llm=llm)
    initial: AgentState = {
        "posting_text": posting_text or "",
        "posting_url": posting_url,
        "redraft_count": 0,
        "force_bad_draft": force_bad_draft,
        "error": None,
    }
    return dict(app.invoke(initial))
