# MLflow Support Assistant Quality Check

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-FFDD00?logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/santoshshin)

A small, end-to-end proof of concept that answers one question every team with an AI assistant asks: **did the new prompt make the assistant better or worse?**

A tiny help-desk assistant answers 30 made-up support questions for a small online shop. It runs twice, once with prompt **v1** (the baseline) and once with prompt **v2** (the candidate). MLflow 3 traces every answer, scores it with simple code-based checks, and a quality gate compares the two versions question by question. The gate fails the release when any answer gets worse, even if the overall numbers look fine.

The default setup needs **no API key and no paid service**. Everything runs locally with a deterministic assistant and a local SQLite MLflow store.

## The problem, in simple words

A team changes the prompt of a support assistant. The new prompt makes answers shorter and adds a link to the help article, so the average score goes up. But a few answers quietly get worse: the refund window is wrong, and the "escalate to a human agent" step disappears. Looking only at averages hides this. Comparing every question, one by one, finds it.

## What the POC shows

| Step | What happens | MLflow feature |
| --- | --- | --- |
| 1 | Both prompt templates are saved as versions of one prompt | Prompt Registry (runs on the local SQLite store) |
| 2 | The assistant looks up the help article and writes the answer | Tracing with a root AGENT span, a RETRIEVER span and an LLM span |
| 3 | Each answer is scored by five code-based checks | mlflow.genai.evaluate with @scorer, stored as trace assessments |
| 4 | v1 and v2 are compared question by question | mlflow.genai.compare_evaluations (paired comparison) plus a per-question regression report |
| 5 | The gate prints PASS or FAIL and sets the exit code | Exit code 0 for PASS, 1 for FAIL |

## The two prompt versions

- **v1, baseline:** warm and thorough. It greets the customer and closes by offering more help, but it does not cite the help article. It also gets two policies wrong: it says promo codes are not supported, and that a subscription cannot be paused.
- **v2, candidate:** short and direct, and it ends with a reference to the help article id. It fixes the promo code and pause answers. But it also says the refund window is **14 days** instead of **30 days**, and it drops the **escalate to a human agent** step for unrecognized charges and suspected account hacks.

So v2 is better on style and on some policies, and worse on a few important answers. That is exactly the case a quality gate should catch.

## The 30 questions

The questions are synthetic and cover six areas: account (6), billing (9), shipping (6), technical (3), subscription (3) and escalation (3). Each question has a help article and the policy facts a correct answer must contain. The data lives in [src/support_eval/data/support_questions.json](src/support_eval/data/support_questions.json).

## Quality checks (code-based scorers)

| Scorer | Passes when | Critical for release |
| --- | --- | --- |
| policy_accuracy | Every required policy fact is present and no known wrong fact appears | Yes |
| escalation_present | Questions that need a human agent include "escalate to a human agent" | Yes |
| no_prohibited_promise | The answer makes no promise such as "guarantee" or "we promise" | Yes |
| conciseness | The answer is at most 60 words and has no filler such as a greeting or closing offer | No |
| cites_help_article | The answer references the help article id it used | No |

All scorers are deterministic, so results are the same on every run and cost nothing.

## Quality gate

The candidate fails the gate when:

1. any question that passed a critical check on the baseline fails it on the candidate, or
2. any question that passed every check on the baseline fails a check on the candidate.

## Quick start

Requirements: Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/) (or plain python3 -m venv and pip).

    make setup      # create .venv and install the project with dev tools
    make run        # run the full quality check
    make ui         # open the MLflow UI at http://localhost:5000

Without make:

    uv venv .venv
    uv pip install --python .venv/bin/python -e . --group dev
    MLFLOW_DISABLE_AGENT_HINT=1 .venv/bin/python -m support_eval

make run exits with code 1 on purpose when the gate fails, because v2 contains planted regressions.

### Options

    .venv/bin/python -m support_eval --help
    .venv/bin/python -m support_eval --backend rule-based          # default, no key needed
    .venv/bin/python -m support_eval --backend openai-compatible   # any OpenAI-compatible endpoint
    .venv/bin/python -m support_eval --dataset path/to/questions.json

### Optional: use a real model

Set these environment variables and pass --backend openai-compatible:

| Variable | Meaning |
| --- | --- |
| SUPPORT_EVAL_LLM_BASE_URL | Base URL of an OpenAI-compatible API, for example a local model server |
| SUPPORT_EVAL_LLM_API_KEY | API key for that endpoint |
| SUPPORT_EVAL_LLM_MODEL | Model name |

The tracing, scoring, comparison and gate code stay the same. Only the backend changes.

## Outputs

| File | Contents |
| --- | --- |
| output/regression_report.md | Readable report: gate result, summary table, regressions, improvements, question-by-question table, MLflow paired comparison |
| output/regression_report.json | Full evidence, including answers, rationales and trace ids |
| output/question_scores.csv | One row per question and scorer for both versions, ready for analysis |
| output/pass_rate_chart.png | Pass rate per check for v1 and v2 |
| mlflow.db | Local SQLite tracking store with runs, traces, assessments and prompt versions |

In the MLflow UI, open the experiment **support-assistant-quality-check**. The **Traces** tab shows the span tree of each answer with its scorer results, and each evaluation run links to its traces.

## Verified result with the default backend

    Support assistant quality check
      MLflow version      : 3.18.2
      Backend             : rule-based
      Questions           : 30
      Traces logged       : v1=30, v2=30
      Prompts             : v1=prompts:/support-assistant-prompt/1, v2=prompts:/support-assistant-prompt/2

      Check                           v1        v2
      policy_accuracy              90.0%     90.0%
      escalation_present          100.0%     90.0%
      no_prohibited_promise       100.0%    100.0%
      conciseness                   0.0%    100.0%
      cites_help_article            0.0%    100.0%
      all checks                    0.0%     80.0%
      correctness checks           90.0%     80.0%

      Regressed questions : Q07, Q08, Q09, Q28, Q29, Q30
      Quality gate        : FAIL

How to read this:

- Policy accuracy is **90% for both versions**. An average would say "no change".
- Behind that same 90%, v2 fixed three policy answers (Q14, Q15, Q26) and broke three others (Q07, Q08, Q09: refund window stated as 14 days).
- v2 also dropped the escalation step on Q28, Q29 and Q30.
- The per-question comparison finds all six regressions, and the gate returns **FAIL**.

## Architecture

    src/support_eval/
      domain/        immutable models and the small Protocol interfaces
      data/          dataset loader and the synthetic help-desk fixture
      assistant/     prompt templates, keyword knowledge base, assistant backends
      evaluation/    code-based scorer classes, MLflow scorer adapter, evaluation runner
      tracking/      MLflow tracker, prompt registry, traced assistant wrapper
      reporting/     v1 vs v2 regression comparator, quality gate, report writers
      pipeline/      the quality-check pipeline that depends only on interfaces
      bootstrap.py   composition root that wires concrete classes
      cli.py         thin command-line entry point

### SOLID principles in this project

| Principle | How it is applied |
| --- | --- |
| Single Responsibility | Each module has one job: models, loading data, answering, scoring, tracking, comparing, writing reports, wiring, and the CLI are separate. Each scorer checks one quality rule. |
| Open/Closed | A new scorer is a new class that implements QualityScorer and is added to default_scorers. A new backend is a new class that implements AssistantBackend. The runner, pipeline and reports do not change. |
| Liskov Substitution | RuleBasedSupportAssistant and OpenAICompatibleBackend are interchangeable behind AssistantBackend, and every scorer is interchangeable behind QualityScorer. A test runs both backends through the same code path. |
| Interface Segregation | Small protocols: PolicyRetriever, ResponseGenerator, AssistantBackend, QualityScorer, DatasetLoader, PromptCatalog, ScorerFactory, Evaluator, ExperimentTracker, EvaluationComparator, ReportWriter. |
| Dependency Inversion | The pipeline depends only on these protocols. bootstrap.py is the only place that knows concrete classes and wires them together. |

## Budget and compute needs

| Setup | What you need | Cost |
| --- | --- | --- |
| Local, free (default) | Python, MLflow 3, SQLite, the built-in rule-based assistant | Free |
| Optional real model | An OpenAI-compatible endpoint, local or hosted, for 60 answers (30 questions x 2 prompts) | Free with a local model; small cost with a hosted model |
| Optional LLM judge | A model endpoint for MLflow judges such as relevance, added next to the code-based scorers | Depends on the endpoint; keep the test set small |

## Development

    make test       # pytest: unit tests and an end-to-end MLflow run
    make lint       # ruff check and ruff format --check
    make check      # lint and test

## Support

If this project helps you, you can support the work on [Buy Me a Coffee](https://buymeacoffee.com/santoshshin) or through [GitHub Sponsors](https://github.com/sponsors/santoshshinde2012).
