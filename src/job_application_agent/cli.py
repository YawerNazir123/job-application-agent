"""CLI: python -m job_application_agent.cli --posting file.txt [--url URL]
[--profile data/profile.yaml] [--llm mock|gemini] [--out out.json]

Prints the tailored note plus the honest gaps section. Exits non-zero
on a posting fetch failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from .graph import DEFAULT_PROFILE_PATH, run_agent
from .llm import build_llm
from .posting import PostingFetchError

load_dotenv()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-application-agent",
        description="Draft a tailored job application note using only verified profile facts.",
    )
    parser.add_argument("--posting", help="Path to a text file containing the job posting")
    parser.add_argument("--url", help="URL of the job posting to fetch")
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH), help="Path to profile.yaml")
    parser.add_argument("--llm", default="mock", choices=["mock", "gemini"], help="LLM to use")
    parser.add_argument("--out", help="Path to write the result as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.posting and not args.url:
        print("Error: provide --posting FILE or --url URL", file=sys.stderr)
        return 2
    posting_text = None
    if args.posting:
        path = Path(args.posting)
        if not path.exists():
            print(f"Error: posting file not found: {path}", file=sys.stderr)
            return 2
        posting_text = path.read_text(encoding="utf-8")
    try:
        llm = build_llm(args.llm)
    except (ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    try:
        result = run_agent(
            posting_text=posting_text,
            posting_url=args.url,
            llm=llm,
            profile_path=args.profile,
        )
    except PostingFetchError as exc:
        print(f"Error: could not fetch posting: {exc}", file=sys.stderr)
        return 1
    if result.get("error"):
        print(f"Error: could not fetch posting: {result['error']}", file=sys.stderr)
        return 1
    posting = result.get("posting", {})
    print(f"Role: {posting.get('title', 'Not stated')}")
    print(f"Company: {posting.get('company', 'Not stated')}")
    print(f"LLM: {result.get('llm_used', '')}")
    print(f"Grounding: {result.get('grounding_verdict', '')}")
    print()
    print("Application note:")
    print(result.get("draft", ""))
    print()
    print(f"Word count: {result.get('draft_word_count', 0)}")
    print()
    print("Gaps / honest flags:")
    gaps = result.get("gaps", [])
    if gaps:
        for gap in gaps:
            print(f"- {gap}")
    else:
        print("- None. Every extracted requirement is covered by the profile.")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print()
        print(f"Result written to {out_path}")
    return 0


def console_main() -> None:
    sys.exit(main())


if __name__ == "__main__":
    console_main()
