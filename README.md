# job-application-agent

A LangGraph agent that reads a job posting and drafts a tailored
application note using only the applicant's real, verified experience.
It never invents a skill, employer, degree, year of experience, or
number. When a requirement is not covered by the profile, the agent
says so plainly in a gaps section instead of faking a match.

The profile belongs to Yawar Nazir, a B.Sc Artificial Intelligence
and Machine Learning student at Islamic University of Science and
Technology, Pulwama, who is applying for AI/ML Engineer roles. The
profile lives in `data/profile.yaml` and is the only source of facts
the agent may claim.

## What it does

1. Reads a posting from pasted text, a text file, or a URL.
2. Extracts the posting's requirements (title, company, skills and
   conditions such as a salary request or a paid certification).
3. Matches each requirement against `data/profile.yaml`: matched,
   partially matched, or not covered, with evidence for each call.
4. Drafts a 150-250 word application note that cites only matched,
   profile-grounded facts, plus a separate gaps section that flags
   every requirement the profile does not cover.
5. Checks the draft for invented claims (a skill, degree, employer or
   number never in the profile). If grounding fails, the graph
   re-drafts once with a safe template, then finalises.

## Architecture

```mermaid
flowchart TD
    A[fetch_posting] --> B[extract_requirements]
    B --> C[match_profile]
    C --> D[draft_note]
    D --> E[grounding_check]
    E -->|pass| F[END]
    E -->|fail, first time| G[bump_redraft]
    G --> D
    E -->|fail, already re-drafted| F
    A -->|fetch error| F
```

State carried through the graph: posting, requirements, matches,
gaps, draft, grounding verdict, and redraft count.

```
src/job_application_agent/
  __init__.py    Public API: run_agent, load_profile
  profile.py     Loads and validates data/profile.yaml
  posting.py     fetch_posting tool: pasted text or URL, honest errors
  matching.py    match_profile tool: matched / partially matched / not covered
  drafting.py    draft_note tool plus the grounding check
  llm.py         Gemini (free tier) or the MockLLM test double
  graph.py       LangGraph StateGraph with the nodes and edges above
  cli.py         CLI: python -m job_application_agent.cli
  evaluate.py    Runs the 20 eval cases and writes results/report.json/.md
data/profile.yaml       Verified facts only
data/eval_cases.json    20 eval cases, including edge cases
tests/                  pytest, runs with no API key
examples/sample-posting.txt
```

## Quickstart

No API key needed. The default LLM is the MockLLM, a deterministic
test double that is labelled as such everywhere it appears. It builds
the note only from facts the matching step already grounded, so tests
and evals run offline.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
python -m pytest tests/ -q
```

Draft a note for the sample posting:

```bash
python -m job_application_agent.cli --posting examples/sample-posting.txt --llm mock
```

Draft from a URL, and save the full result as JSON:

```bash
python -m job_application_agent.cli --url https://example.com/jobs/123 --llm mock --out out.json
```

A failed fetch exits non-zero and prints the real cause. Nothing is
invented in place of a posting that could not be fetched.

### With a Gemini key

Set `GOOGLE_API_KEY` in the environment or in a `.env` file (Google
Gemini free tier), then run with `--llm gemini`:

```bash
export GOOGLE_API_KEY="your-key"
python -m job_application_agent.cli --posting examples/sample-posting.txt --llm gemini
```

Gemini drafts still go through the same matching step and the same
grounding check, and a grounding failure still triggers one safe
re-draft. If Gemini fails, the agent falls back to the labelled
template draft and says so in the output.

### Docker

```bash
docker compose run job-application-agent
```

The image uses `python:3.12-slim`, sets `PYTHONPATH=/app/src`, and
runs the CLI on the sample posting with the mock LLM.

## Eval results

Run on 2026-11-10 with the MockLLM (test double, no API key), 20
cases in `data/eval_cases.json`. Full reports: `results/report.json`
and `results/report.md`.

| Metric | Value |
| --- | --- |
| Cases | 20 |
| Grounding (zero invented claims) | 1.000 |
| Extraction precision | 1.000 |
| Extraction recall | 1.000 |
| Extraction F1 | 1.000 |
| Note quality: matches mentioned | 1.000 |
| Note quality: gaps flagged | 1.000 |
| Note quality (mean of the two) | 1.000 |
| Word count in 150-250 range | 1.000 |

How the metrics are scored: grounding is the fraction of cases with
no forbidden term and no unverified number in the draft. Extraction
precision, recall and F1 compare extracted requirements with the
expected list under a normalised equality, substring, or token-subset
rule, averaged per case. Note quality is the fraction of expected
matches mentioned in the draft and the fraction of expected gaps
flagged in the gaps list.

Read the 1.000s honestly: the 20 cases were written against the same
requirement vocabulary the extractor uses, so they prove the pipeline
works end to end rather than proving it will score perfectly on
unseen postings. A posting that phrases a requirement in new words
will be missed or only partly matched, and real Gemini drafting must
be re-evaluated with a key. The eval cases include the hard ones on
purpose: a posting asking for 5+ years of experience and Kubernetes,
a Go and AWS posting, a vague posting with almost no requirements, a
German posting, a posting asking for an expected salary and a $50
paid certification exam, a closely matching AI Engineer posting, and
an unrelated accountant posting.

Run the eval yourself (from a plain checkout, without the editable
install, prefix `PYTHONPATH=src`; after `pip install -e .` the
prefix is not needed):

```bash
PYTHONPATH=src python -m job_application_agent.evaluate --out results
```

## Honest scope and limitations

- Requirement extraction is keyword and pattern based. It is
  deterministic and testable, but it only recognises requirements
  phrased in words on its pattern list. New phrasings are missed,
  and the bullet fallback can add a requirement the golden set did
  not expect.
- The MockLLM is a template, not a real language model. Eval scores
  with it measure the matcher and the template, not free-form
  drafting. Gemini output will read differently and needs its own
  eval run.
- Grounding checks only the forbidden-term list and the verified
  numbers. A Gemini draft could invent a claim in words outside that
  list, which is why the grounding check node and the one safe
  re-draft exist, and why the gaps section is always shown next to
  the note.
- The agent drafts a short application note. It does not fill in
  application forms, answer screening questions, or submit anything.
  Anything that needs the applicant's own answers (salary, start
  date, eligibility) is flagged as a gap instead of answered.
- The profile is a snapshot. If a skill or project changes, update
  `data/profile.yaml` and the facts in every draft change with it,
  because no draft text is hard-coded anywhere else.

## What skill this demonstrates for AI/ML hiring

- LangGraph agents: a real StateGraph with typed state, named nodes,
  and a conditional edge that loops back for one safe re-draft.
- Grounding and evals: a profile-as-source-of-truth design, a
  grounding check node, and a 20-case golden set with precision,
  recall, F1, grounding rate, and note quality reported as real
  numbers.
- Production habits: typed code, pytest with mocked HTTP, a CLI with
  honest non-zero exits on fetch failure, Docker, and CI on Python
  3.12.

## License

MIT. See `LICENSE`.
