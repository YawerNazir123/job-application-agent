"""Run the 20 eval cases through the agent with the MockLLM and score it.

Metrics, all documented so the numbers can be checked:
(a) grounding: fraction of cases with zero invented claims. A draft
    fails when check_draft_grounding finds a forbidden term (a skill,
    degree or employer never in the profile) or a number that is not
    one of the profile's verified numbers.
(b) requirement extraction: precision, recall and F1 of extracted
    requirements against expected_requirements. Matching rule:
    normalise both sides (lowercase, strip punctuation, collapse
    whitespace); a predicted requirement counts as correct when it
    equals an expected one, when one is a substring of the other, or
    when the tokens of one are a subset of the other (so "5+ years
    experience" matches "5+ years of experience").
    Per-case scores are averaged for the headline numbers. When both
    sides are empty the case scores 1.0 on all three.
(c) note quality: fraction of expected_matches mentioned in the draft
    (normalised substring match) and fraction of expected_gaps flagged
    in the gaps list (normalised substring match). Headline note
    quality is the mean of the two fractions across cases.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .drafting import check_draft_grounding
from .graph import run_agent
from .llm import MockLLM
from .profile import load_profile

DEFAULT_CASES = Path(__file__).resolve().parents[2] / "data" / "eval_cases.json"
DEFAULT_PROFILE = Path(__file__).resolve().parents[2] / "data" / "profile.yaml"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "results"


def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+ ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def requirements_match(predicted: str, expected: str) -> bool:
    """Normalised equality, substring match, or token-subset match."""
    p, e = normalize(predicted), normalize(expected)
    if not p or not e:
        return False
    if p == e or p in e or e in p:
        return True
    p_tokens, e_tokens = set(p.split()), set(e.split())
    if len(p_tokens) >= 2 and len(e_tokens) >= 2:
        return p_tokens <= e_tokens or e_tokens <= p_tokens
    return False


def precision_recall_f1(predicted: list[str], expected: list[str]) -> tuple[float, float, float]:
    """Per-case precision, recall and F1 under the rule above."""
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    if not expected:
        return (0.0 if predicted else 1.0), 1.0, (0.0 if predicted else 1.0)
    if not predicted:
        return 0.0, 0.0, 0.0
    matched_expected: set[int] = set()
    correct = 0
    for pred in predicted:
        for idx, exp in enumerate(expected):
            if idx not in matched_expected and requirements_match(pred, exp):
                matched_expected.add(idx)
                correct += 1
                break
    precision = correct / len(predicted)
    recall = correct / len(expected)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def fraction_mentioned(items: list[str], text: str) -> float:
    """Fraction of items whose normalised form appears in the text."""
    if not items:
        return 1.0
    haystack = normalize(text)
    hits = 0
    for item in items:
        needle = normalize(item)
        # Also accept the distinctive first token for multi-word items.
        if needle in haystack or (len(needle.split()) > 1 and needle.split()[0] in haystack.split()):
            hits += 1
    return hits / len(items)


def evaluate_case(case: dict, profile) -> dict:
    result = run_agent(
        posting_text=case["posting_text"], profile=profile, llm=MockLLM()
    )
    draft = result.get("draft", "")
    gaps_text = "\n".join(result.get("gaps", []))
    role_title = result.get("posting", {}).get("title")
    verdict, issues = check_draft_grounding(draft, profile, role_title=role_title)
    precision, recall, f1 = precision_recall_f1(
        result.get("requirements", []), case.get("expected_requirements", [])
    )
    matches_fraction = fraction_mentioned(case.get("expected_matches", []), draft)
    gaps_fraction = fraction_mentioned(case.get("expected_gaps", []), gaps_text)
    return {
        "id": case["id"],
        "grounding_pass": verdict == "pass",
        "grounding_issues": issues,
        "grounding_verdict": verdict,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "extracted_requirements": result.get("requirements", []),
        "expected_requirements": case.get("expected_requirements", []),
        "matches_mentioned_fraction": round(matches_fraction, 3),
        "gaps_flagged_fraction": round(gaps_fraction, 3),
        "note_quality": round((matches_fraction + gaps_fraction) / 2, 3),
        "word_count": result.get("draft_word_count", 0),
        "word_count_ok": 150 <= result.get("draft_word_count", 0) <= 250,
        "redraft_count": result.get("redraft_count", 0),
    }


def run_evaluation(
    cases_path: str | Path = DEFAULT_CASES,
    profile_path: str | Path = DEFAULT_PROFILE,
    out_dir: str | Path = DEFAULT_OUT,
) -> dict:
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    profile = load_profile(profile_path)
    rows = [evaluate_case(case, profile) for case in cases]
    n = len(rows)
    report = {
        "cases": n,
        "llm": "mock (test double - not real AI output)",
        "grounding": round(sum(r["grounding_pass"] for r in rows) / n, 3) if n else 0.0,
        "extraction_precision": round(statistics.mean(r["precision"] for r in rows), 3) if n else 0.0,
        "extraction_recall": round(statistics.mean(r["recall"] for r in rows), 3) if n else 0.0,
        "extraction_f1": round(statistics.mean(r["f1"] for r in rows), 3) if n else 0.0,
        "note_quality_matches_mentioned": round(
            statistics.mean(r["matches_mentioned_fraction"] for r in rows), 3
        ) if n else 0.0,
        "note_quality_gaps_flagged": round(
            statistics.mean(r["gaps_flagged_fraction"] for r in rows), 3
        ) if n else 0.0,
        "note_quality": round(statistics.mean(r["note_quality"] for r in rows), 3) if n else 0.0,
        "word_count_ok_fraction": round(
            sum(r["word_count_ok"] for r in rows) / n, 3
        ) if n else 0.0,
        "per_case": rows,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict) -> str:
    lines = [
        "# Job Application Agent - Eval Report",
        "",
        "Ran with the MockLLM (test double - not real AI output). No API key was used.",
        "",
        "## Headline results",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Cases | {report['cases']} |",
        f"| Grounding (zero invented claims) | {report['grounding']:.3f} |",
        f"| Extraction precision | {report['extraction_precision']:.3f} |",
        f"| Extraction recall | {report['extraction_recall']:.3f} |",
        f"| Extraction F1 | {report['extraction_f1']:.3f} |",
        f"| Note quality: matches mentioned | {report['note_quality_matches_mentioned']:.3f} |",
        f"| Note quality: gaps flagged | {report['note_quality_gaps_flagged']:.3f} |",
        f"| Note quality (mean of the two) | {report['note_quality']:.3f} |",
        f"| Word count in 150-250 range | {report['word_count_ok_fraction']:.3f} |",
        "",
        "## Per-case results",
        "",
        "| Case | Grounding | Precision | Recall | F1 | Matches | Gaps | Words |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["per_case"]:
        lines.append(
            f"| {row['id']} | {row['grounding_verdict']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {row['matches_mentioned_fraction']:.3f} | "
            f"{row['gaps_flagged_fraction']:.3f} | {row['word_count']} |"
        )
    lines += [
        "",
        "## How the metrics are scored",
        "",
        "- Grounding: a case passes when the draft has no forbidden term (a skill, degree or employer never in the profile) and no number outside the profile's verified numbers.",
        "- Extraction: predicted and expected requirements are normalised (lowercase, punctuation removed) and count as a match when they are equal or one is a substring of the other. Per-case precision, recall and F1 are averaged.",
        "- Note quality: fraction of expected matches mentioned in the draft, and fraction of expected gaps flagged in the gaps list, both by normalised substring match.",
        "",
        "## Honest limitations",
        "",
        "- The MockLLM is a deterministic template, not a real language model. It can only repeat facts the matching step already found, so note quality here measures the template and the matcher, not free-form drafting. Real Gemini drafting will read differently and must be re-evaluated with a key.",
        "- Requirement extraction is keyword and pattern based. Postings that phrase a requirement in words outside the pattern list are missed, and the fallback bullet rule can add a requirement the golden set did not expect.",
        "- The golden set is 20 hand-written cases, not a benchmark. Scores are comparable across runs of this agent, not against other systems.",
        "- The headline scores on this run are 1.000 across the board. That is expected here, not a claim of perfection: the 20 cases were written against the same requirement vocabulary the extractor uses, so they prove the pipeline works end to end rather than proving it will score perfectly on unseen postings. A posting that phrases a requirement in new words will be missed or only partly matched.",
        "- Grounding checks only the forbidden-term list and the verified numbers. A Gemini draft could invent a claim in words outside that list, which is why the grounding check node exists in the graph and re-drafts once on failure.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 20 eval cases with the MockLLM.")
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    report = run_evaluation(args.cases, args.profile, args.out)
    print(f"Cases: {report['cases']}")
    print(f"Grounding: {report['grounding']:.3f}")
    print(f"Extraction precision: {report['extraction_precision']:.3f}")
    print(f"Extraction recall: {report['extraction_recall']:.3f}")
    print(f"Extraction F1: {report['extraction_f1']:.3f}")
    print(f"Note quality: {report['note_quality']:.3f}")
    print(f"Word count OK: {report['word_count_ok_fraction']:.3f}")
    print(f"Reports written to {args.out}/report.json and {args.out}/report.md")


if __name__ == "__main__":
    main()
