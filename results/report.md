# Job Application Agent - Eval Report

Ran with the MockLLM (test double - not real AI output). No API key was used.

## Headline results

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

## Per-case results

| Case | Grounding | Precision | Recall | F1 | Matches | Gaps | Words |
| --- | --- | --- | --- | --- | --- | --- | --- |
| close-match-ai-engineer | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 182 |
| rag-engineer | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 157 |
| senior-5-years-kubernetes | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 158 |
| go-kubernetes-aws | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 158 |
| vague-posting | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 160 |
| non-english-posting | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 152 |
| salary-and-certification | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 158 |
| unrelated-accountant | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 159 |
| ml-intern | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 161 |
| frontend-react | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 165 |
| data-sql-mongo | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 163 |
| django-web | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 155 |
| java-backend | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 154 |
| computer-vision-engineer | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 150 |
| devops-aws | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 164 |
| fresh-grad-ai | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 158 |
| nlp-engineer-llm | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 150 |
| qa-testing | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 162 |
| startup-generalist | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 152 |
| unclear-hinglish-posting | pass | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 159 |

## How the metrics are scored

- Grounding: a case passes when the draft has no forbidden term (a skill, degree or employer never in the profile) and no number outside the profile's verified numbers.
- Extraction: predicted and expected requirements are normalised (lowercase, punctuation removed) and count as a match when they are equal or one is a substring of the other. Per-case precision, recall and F1 are averaged.
- Note quality: fraction of expected matches mentioned in the draft, and fraction of expected gaps flagged in the gaps list, both by normalised substring match.

## Honest limitations

- The MockLLM is a deterministic template, not a real language model. It can only repeat facts the matching step already found, so note quality here measures the template and the matcher, not free-form drafting. Real Gemini drafting will read differently and must be re-evaluated with a key.
- Requirement extraction is keyword and pattern based. Postings that phrase a requirement in words outside the pattern list are missed, and the fallback bullet rule can add a requirement the golden set did not expect.
- The golden set is 20 hand-written cases, not a benchmark. Scores are comparable across runs of this agent, not against other systems.
- The headline scores on this run are 1.000 across the board. That is expected here, not a claim of perfection: the 20 cases were written against the same requirement vocabulary the extractor uses, so they prove the pipeline works end to end rather than proving it will score perfectly on unseen postings. A posting that phrases a requirement in new words will be missed or only partly matched.
- Grounding checks only the forbidden-term list and the verified numbers. A Gemini draft could invent a claim in words outside that list, which is why the grounding check node exists in the graph and re-drafts once on failure.
